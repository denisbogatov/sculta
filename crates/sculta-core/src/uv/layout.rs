//! Analysis and storage of polygon-corner texture atlases.
//!
//! Uses Sculta's indexed connectivity, polygon areas and mesh measurements.
//! Coordinates are stored as f32, while placement and statistics use f64.

use crate::{PolyMesh, curves::poly_area_2d};
use std::collections::{HashMap, HashSet};
use std::ops::Range;

pub type Rect = ([f64; 2], [f64; 2]);

fn enclose(rect: &mut Rect, [x, y]: [f32; 2]) {
    for (axis, value) in [f64::from(x), f64::from(y)].into_iter().enumerate() {
        rect.0[axis] = value.min(rect.0[axis]);
        rect.1[axis] = value.max(rect.1[axis]);
    }
}

const EMPTY: Rect = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);

fn polygon_measure(ring: &[[f32; 2]], temp: &mut Vec<(f64, f64)>) -> f64 {
    let origin = ring[0].map(f64::from);
    temp.clear();
    temp.extend(
        ring.iter()
            .map(|&[x, y]| (f64::from(x) - origin[0], f64::from(y) - origin[1])),
    );
    poly_area_2d(temp)
}

/// Chart indices are local to this measurement. Face and corner indices
/// always follow the input mesh, including on either side of a cut.
pub struct Atlas {
    pub groups: Vec<Vec<usize>>,
    pub labels: Vec<usize>,
    pub boxes: Vec<Rect>,
    pub area: Vec<f64>,
    pub texels_per_unit: Vec<f64>,
    pub extent: Rect,
    pub average: f64,
    rings: Vec<Range<usize>>,
}

impl Atlas {
    pub fn analyze(
        mesh: &PolyMesh,
        data: &[[f32; 2]],
        seams: &[bool],
        resolution: u32,
    ) -> Result<Self, String> {
        let groups = super::indexed_islands(mesh, data, seams)?;
        if groups.is_empty() || resolution == 0 {
            return Err("atlas requires polygons and a positive resolution".into());
        }
        let mut labels = vec![0; mesh.faces.len()];
        for (index, group) in groups.iter().enumerate() {
            for &polygon in group {
                labels[polygon] = index;
            }
        }
        let mut boxes = vec![EMPTY; groups.len()];
        let mut area = vec![0.; groups.len()];
        let mut surface = area.clone();
        let mut rings = Vec::with_capacity(labels.len());
        let mut cursor = 0;
        let mut temp = Vec::new();
        let mut extent = EMPTY;
        for (polygon, &chart) in labels.iter().enumerate() {
            let begin = cursor;
            cursor += mesh.faces[polygon].verts.len();
            rings.push(begin..cursor);
            let ring = &data[begin..cursor];
            for &corner in ring {
                enclose(&mut boxes[chart], corner);
                enclose(&mut extent, corner);
            }
            area[chart] += polygon_measure(ring, &mut temp).abs();
            surface[chart] += mesh.face_area(polygon);
        }
        if surface.iter().any(|a| !a.is_finite()) {
            return Err("invalid surface measure".into());
        }
        let texels_per_unit: Vec<_> = labels
            .iter()
            .map(|&c| {
                if surface[c] > 0. {
                    (area[c] / surface[c]).sqrt() * f64::from(resolution)
                } else {
                    0.
                }
            })
            .collect();
        let average = texels_per_unit.iter().sum::<f64>() / labels.len() as f64;
        if !average.is_finite() {
            return Err("invalid atlas density".into());
        }
        Ok(Self {
            groups,
            labels,
            boxes,
            area,
            texels_per_unit,
            extent,
            average,
            rings,
        })
    }

    pub fn in_unit_square(&self) -> bool {
        self.extent.0.iter().all(|&x| x >= 0.) && self.extent.1.iter().all(|&x| x <= 1.)
    }

    pub fn corner_charts(&self) -> Vec<usize> {
        self.rings
            .iter()
            .enumerate()
            .flat_map(|(i, r)| r.clone().map(move |_| self.labels[i]))
            .collect()
    }

    /// Check the final stored rectangles, including the tile boundary.
    pub fn clear(&self, charts: &[usize], inset: f64, spacing: f64) -> bool {
        if !inset.is_finite() || !spacing.is_finite() || inset < 0. || spacing < 0. {
            return false;
        }
        let mut pending = charts;
        while let Some((&c, rest)) = pending.split_first() {
            let Some(&(min, max)) = self.boxes.get(c) else {
                return false;
            };
            for d in 0..2 {
                if min[d] < inset || max[d] > 1. - inset {
                    return false;
                }
            }
            for &other in rest {
                let Some(&(left, right)) = self.boxes.get(other) else {
                    return false;
                };
                let distance = (min[0] - right[0])
                    .max(left[0] - max[0])
                    .max(min[1] - right[1])
                    .max(left[1] - max[1]);
                if distance < spacing {
                    return false;
                }
            }
            pending = rest;
        }
        true
    }

    /// Apply MaxRects origins and optional quarter turns. Quantizing the two
    /// ends of a very short axis independently can cost a full ULP of width.
    /// If this fails the area contract, try a representable chart origin.
    /// This translates the entire chart without changing its scale.
    pub fn place(
        &self,
        source: &[[f32; 2]],
        poses: &[Option<(f64, f64, bool)>],
        inset: f64,
        factor: f64,
    ) -> Result<Vec<[f64; 2]>, String> {
        if self.rings.last().map(|r| r.end) != Some(source.len())
            || poses.len() != self.groups.len()
            || !factor.is_finite()
            || factor <= 0.
            || !inset.is_finite()
            || inset < 0.
        {
            return Err("invalid chart transform".into());
        }
        let mut result: Vec<_> = source.iter().map(|p| p.map(f64::from)).collect();
        let mut scratch = Vec::new();
        let mut rounded = Vec::new();
        for (c, pose) in poses.iter().enumerate() {
            let Some((x, y, turn)) = *pose else {
                continue;
            };
            let origin = [x + inset, y + inset];
            let (min, max) = self.boxes[c];
            let goal = self.area[c] * factor * factor;
            if !goal.is_finite() || goal <= 0. {
                return Err(format!("invalid area for chart {c}"));
            }
            let mut error = f64::INFINITY;
            for [s, t] in [origin, origin.map(|a| f64::from(a as f32))] {
                let mut stored = 0.;
                for &face in &self.groups[c] {
                    rounded.clear();
                    for k in self.rings[face].clone() {
                        let [u, v] = source[k].map(f64::from);
                        let delta = if turn {
                            [max[1] - v, u - min[0]]
                        } else {
                            [u - min[0], v - min[1]]
                        };
                        result[k] = [s + factor * delta[0], t + factor * delta[1]];
                        rounded.push(result[k].map(|a| a as f32));
                    }
                    stored += polygon_measure(&rounded, &mut scratch).abs();
                }
                error = (stored - goal).abs();
                if error <= goal * 1e-5 {
                    break;
                }
            }
            if !error.is_finite() || error > goal * 1e-5 {
                return Err(format!("chart {c} area error {error} at target {goal}"));
            }
        }
        Ok(result)
    }
}

/// Local measurements keyed by caller-provided immutable component IDs.
/// Each edge starts at the corresponding vertex and follows polygon winding.
pub struct Facet {
    pub polygon: u64,
    pub vertices: Vec<u64>,
    pub neighbors: Vec<Option<u64>>,
    pub cuts: Vec<bool>,
    pub signed_area: f64,
    pub degenerate: bool,
    pub folded: bool,
    pub stretch: Option<f64>,
    pub bounds: Rect,
}

impl Atlas {
    /// Resolve polygon-side addresses without introducing draw diagonals.
    pub fn inspect(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        polygons: &[u64],
        vertices_by_face: &[Vec<u64>],
        chosen: &[usize],
        corner_limit: usize,
    ) -> Result<Vec<Facet>, String> {
        let n = mesh.faces.len();
        if polygons.len() != n
            || vertices_by_face.len() != n
            || self.rings.len() != n
            || polygons.iter().collect::<HashSet<_>>().len() != n
            || self.rings.last().map(|r| r.end) != Some(uv.len())
            || seams.len() != uv.len()
            || chosen.iter().any(|&i| i >= n)
            || chosen.iter().map(|&i| self.rings[i].len()).sum::<usize>() > corner_limit
        {
            return Err("invalid atlas selection or component keys".into());
        }
        let mut ids = vec![None; mesh.verts.len()];
        let mut vertices = HashMap::new();

        let lookup = directed_sides(polygons, vertices_by_face, uv.len())?;

        for (i, face) in mesh.faces.iter().enumerate() {
            let ring = &face.verts;
            if vertices_by_face[i].len() != ring.len()
                || ring.len() != self.rings[i].len()
                || ring.iter().any(|&v| v >= ids.len())
            {
                return Err("Incomplete directed UV identity".into());
            }
            for (j, &v) in ring.iter().enumerate() {
                let id = vertices_by_face[i][j];
                if ids[v].replace(id).is_some_and(|p| p != id)
                    || vertices.insert(id, v).is_some_and(|p| p != v)
                {
                    return Err("Ambiguous directed UV identity".into());
                }
            }
        }
        let mut result = Vec::with_capacity(chosen.len());
        for &i in chosen {
            let ring = &mesh.faces[i].verts;
            let start = self.rings[i].start;
            let mut opposite_face_ids = Vec::new();
            let mut cuts = Vec::new();
            let mut bounds = EMPTY;
            let mut coords = Vec::new();
            let mut polygon = Vec::new();
            for j in 0..ring.len() {
                let key = (
                    vertices_by_face[i][j],
                    vertices_by_face[i][(j + 1) % ring.len()],
                );
                let mate = lookup.get(&(key.1, key.0));
                opposite_face_ids.push(mate.map(|m| m.owner));
                cuts.push(lookup[&key].cut(mate, uv, seams));
                enclose(&mut bounds, uv[start + j]);
                coords.push(uv[start + j].map(f64::from));
            }
            let tris = mesh.triangulate_face_corners(i);
            let mut positive = false;
            let mut negative = false;
            let mut degenerate = tris.len() != ring.len() - 2;
            for &[a, b, c] in &tris {
                let [p, q, r] = [a, b, c].map(|j| coords[j]);
                let cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
                positive |= cross > 0.;
                negative |= cross < 0.;
                let [x, y, z] = [a, b, c].map(|j| mesh.verts[ring[j]]);
                degenerate |= cross.abs() <= 2e-12 || (y - x).cross(z - x).len() <= 2e-12;
            }
            let folded = positive && negative;
            let mean_stretch = (!degenerate && !folded)
                .then(|| super::chart_uv_distortion(mesh, ring, &tris, &coords).0);
            result.push(Facet {
                polygon: polygons[i],
                vertices: vertices_by_face[i].clone(),
                neighbors: opposite_face_ids,
                cuts,
                signed_area: polygon_measure(&uv[self.rings[i].clone()], &mut polygon),
                degenerate,
                folded,
                stretch: mean_stretch,
                bounds,
            });
        }
        Ok(result)
    }
}

/// Whole-atlas diagnostics. Occupancy is undefined for incomplete,
/// folded, overlapping or out-of-tile layouts. A declared mirror pair
/// contributes one footprint and must coincide with opposite winding.
pub struct Coverage {
    pub occupied: Option<f64>,
    pub first_conflict: Option<[u64; 2]>,
    pub gutter_pixels: Option<f64>,
    pub border_pixels: f64,
    pub shared: usize,
    pub first_touch: Option<[u64; 2]>,
    pub insufficient: Option<[u64; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Contact {
    Overlap,
    Touch,
    Gap(f64),
}

/// Exact boundary contact is distinct from positive-area overlap. Gap is
/// measured in UV space. A caller must still check its pixel footprint.
pub fn triangle_contact(a: [[f64; 2]; 3], b: [[f64; 2]; 3]) -> Result<Contact, String> {
    use crate::curves::{cross2d, seg_dist2_2d};
    let xy = |p: [[f64; 2]; 3]| p.map(|[x, y]| (x, y));
    let (a, b) = (xy(a), xy(b));
    // Adapt the separating-edge test in boolean::coplanar_tris_overlap_area.
    // Keep strict and weak separation distinct. Inferring contact from the
    // area of a clipped sliver can lose it to cancellation near a tile edge.
    let mut separation = f64::INFINITY;
    for (p, q) in [(a, b), (b, a)] {
        let signed = cross2d(p[0], p[1], p[2]);
        if !signed.is_finite() || signed == 0. {
            return Err("invalid UV triangle".into());
        }
        for j in 0..3 {
            let mut furthest = f64::NEG_INFINITY;
            for v in q {
                let side = cross2d(p[j], p[(j + 1) % 3], v) * signed.signum();
                if !side.is_finite() {
                    return Err("invalid UV extent".into());
                }
                furthest = furthest.max(side);
            }
            separation = separation.min(furthest);
        }
    }
    if separation > 0. {
        return Ok(Contact::Overlap);
    }
    if separation == 0. {
        return Ok(Contact::Touch);
    }
    let mut min = f64::INFINITY;
    for (p, q) in [(a, b), (b, a)] {
        for v in p {
            for j in 0..3 {
                min = min.min(seg_dist2_2d(v, q[j], q[(j + 1) % 3]));
            }
        }
    }
    if !min.is_finite() || min <= 0. {
        return Err("unrepresentable UV distance".into());
    }
    Ok(Contact::Gap(min.sqrt()))
}

struct Piece {
    polygon: usize,
    tri: [[f64; 2]; 3],
    bbox: Rect,
}

impl Atlas {
    pub fn coverage(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        keys: &[u64],
        mirrors: &[[u64; 2]],
        pixels: u32,
        required: f64,
    ) -> Result<Coverage, String> {
        use crate::math::Vec3;
        let index: HashMap<_, _> = keys
            .iter()
            .copied()
            .enumerate()
            .map(|(i, k)| (k, i))
            .collect();
        if !required.is_finite()
            || required < 0.
            || pixels == 0
            || keys.len() != self.rings.len()
            || index.len() != keys.len()
            || mesh.faces.len() != keys.len()
            || self.rings.last().map(|r| r.end) != Some(uv.len())
        {
            return Err("inconsistent coverage inputs".into());
        }
        let mut peers = vec![None; keys.len()];
        for [a, b] in mirrors {
            let (Some(&i), Some(&j)) = (index.get(a), index.get(b)) else {
                return Err("unknown mirror polygon".into());
            };
            let p = &uv[self.rings[i].clone()];
            let q = &uv[self.rings[j].clone()];
            let n = p.len();
            if peers[i].is_some()
                || peers[j].is_some()
                || self.labels[i] == self.labels[j]
                || n != q.len()
                || !(0..n).any(|s| (0..n).all(|k| p[k] == q[(s + n - k) % n]))
            {
                return Err(format!("invalid mirror correspondence {a}/{b}"));
            }
            peers[i] = Some(j);
            peers[j] = Some(i);
        }

        let mut pieces = Vec::new();
        let mut area = 0.;
        let mut valid = self.in_unit_square();
        for (i, range) in self.rings.iter().enumerate() {
            if mesh.faces[i].verts.len() != range.len()
                || mesh.faces[i].verts.iter().any(|&v| v >= mesh.verts.len())
            {
                return Err("coverage mesh changed".into());
            }
            let ring = &uv[range.clone()];
            let tris = mesh.triangulate_face_corners(i);
            let mut winding = 0.;
            let mut bad = tris.len() != ring.len() - 2;
            for local in tris {
                let mut bbox = EMPTY;
                let tri = local.map(|v| {
                    enclose(&mut bbox, ring[v]);
                    ring[v].map(f64::from)
                });
                let [a, b, c] = tri.map(|[x, y]| Vec3::new(x, y, 0.));
                let cross = (b - a).cross(c - a).z;
                bad |= cross == 0. || cross * winding < 0.;
                winding = cross;
                if peers[i].is_none_or(|j| j > i) {
                    area += 0.5 * cross.abs();
                }
                if cross != 0. {
                    pieces.push(Piece {
                        polygon: i,
                        tri,
                        bbox,
                    });
                }
            }
            if bad && peers[i].is_some() {
                return Err(format!("invalid mirror footprint {}", keys[i]));
            }
            valid &= !bad;
        }

        pieces.sort_by(|a, b| a.bbox.0[0].total_cmp(&b.bbox.0[0]));
        let mut nearest = f64::INFINITY;
        let mut conflict = None;
        let mut first_touch = None;
        let mut nearest_pair = None;
        let mut comparisons = 0;
        'sweep: for (k, a) in pieces.iter().enumerate() {
            let i = a.polygon;
            for b in &pieces[k + 1..] {
                let j = b.polygon;
                let dx = (b.bbox.0[0] - a.bbox.1[0]).max(0.);
                if dx * dx > nearest {
                    break;
                }
                comparisons += 1;
                if comparisons > 2_000_000 {
                    return Err("coverage exceeds pair budget".into());
                }
                if peers[i] == Some(j) {
                    continue;
                }
                let dy = (a.bbox.0[1] - b.bbox.1[1])
                    .max(b.bbox.0[1] - a.bbox.1[1])
                    .max(0.);
                if dx * dx + dy * dy > nearest {
                    continue;
                }
                let different = self.labels[i] != self.labels[j];
                if !different && (dx > 0. || dy > 0.) {
                    continue;
                }
                let pair = [keys[i], keys[j]];
                match triangle_contact(a.tri, b.tri)? {
                    Contact::Overlap => {
                        conflict.get_or_insert(pair);
                        if different {
                            nearest = 0.;
                            break 'sweep;
                        }
                    }
                    Contact::Touch if different => {
                        first_touch.get_or_insert(pair);
                        nearest = 0.;
                    }
                    Contact::Gap(d) if different => {
                        if d * d < nearest {
                            nearest = d * d;
                            nearest_pair = Some(pair);
                        }
                    }
                    _ => {}
                }
            }
        }
        let ([x, y], [u, v]) = self.extent;
        let size = f64::from(pixels);
        let insufficient =
            nearest_pair.filter(|_| nearest > 0. && nearest.sqrt() * size < required);
        if conflict.is_some() {
            first_touch = None;
        }
        Ok(Coverage {
            occupied: (valid && conflict.is_none()).then_some(area),
            first_conflict: conflict,
            first_touch,
            insufficient,
            gutter_pixels: nearest.is_finite().then(|| size * nearest.sqrt()),
            border_pixels: size * x.min(y).min(1. - u.max(v)),
            shared: mirrors.len(),
        })
    }
}

/// Similarity transform about the combined bounds of complete islands.
/// Translation and clearance are in pixels of the final square texture.
pub struct ChartTransform<'a> {
    pub targets: &'a [u64],
    pub translate: [f64; 2],
    pub degrees: f64,
    pub scale: f64,
    pub clearance: f64,
}

impl Atlas {
    pub fn transformed(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        pixels: u32,
        edit: ChartTransform<'_>,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        use crate::math::Vec3;
        let targets: HashSet<_> = edit.targets.iter().copied().collect();
        if targets.is_empty()
            || targets.len() != edit.targets.len()
            || keys.len() != self.labels.len()
            || keys.iter().copied().collect::<HashSet<_>>().len() != keys.len()
            || !edit.scale.is_finite()
            || edit.scale <= 0.
            || !edit.degrees.is_finite()
            || !edit.translate.iter().all(|v| v.is_finite())
            || pixels == 0
            || self.rings.last().map(|r| r.end) != Some(uv.len())
        {
            return Err("invalid chart transform or target".into());
        }
        let mut active = Vec::new();
        let mut used = 0;
        let mut bounds = EMPTY;
        for (c, group) in self.groups.iter().enumerate() {
            let count = group
                .iter()
                .filter(|&&f| targets.contains(&keys[f]))
                .count();
            if count == 0 {
                continue;
            }
            if count != group.len() {
                return Err(format!("partial chart at polygon {}", keys[group[0]]));
            }
            used += count;
            active.push(c);
            for axis in 0..2 {
                bounds.0[axis] = bounds.0[axis].min(self.boxes[c].0[axis]);
                bounds.1[axis] = bounds.1[axis].max(self.boxes[c].1[axis]);
            }
        }
        if used != targets.len() {
            return Err("unknown chart target".into());
        }
        let center = Vec3::new(
            (bounds.0[0] + bounds.1[0]) * 0.5,
            (bounds.0[1] + bounds.1[1]) * 0.5,
            0.,
        );
        let offset = Vec3::new(edit.translate[0], edit.translate[1], 0.) / f64::from(pixels);
        let mut out = uv.to_vec();
        let angle = (edit.degrees % 360.).to_radians();
        for &c in &active {
            for &i in &self.groups[c] {
                for p in &mut out[self.rings[i].clone()] {
                    let [u, v] = p.map(f64::from);
                    let local = Vec3::new(u, v, 0.) - center;
                    let moved = center + local.rotate_z(angle) * edit.scale + offset;
                    *p = [moved.x as f32, moved.y as f32];
                }
            }
        }
        let after = Self::analyze(mesh, &out, seams, pixels)?;
        if after.labels != self.labels {
            return Err("chart connectivity changed".into());
        }
        for c in active {
            let expected = self.area[c] * edit.scale * edit.scale;
            if !expected.is_finite()
                || expected <= 0.
                || (after.area[c] - expected).abs() > 1e-5 * expected
            {
                return Err(format!(
                    "unrepresentable chart scale at polygon {}",
                    keys[self.groups[c][0]]
                ));
            }
        }
        after.validate_edit(mesh, &out, keys, pixels, edit.clearance)?;
        Ok((out, after))
    }

    fn validate_edit(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        keys: &[u64],
        pixels: u32,
        clearance: f64,
    ) -> Result<(), String> {
        let check = self.coverage(mesh, uv, keys, &[], pixels, clearance)?;
        if let Some(pair) = check.first_conflict {
            return Err(format!("UV overlap at polygons {pair:?}"));
        }
        if check.border_pixels < clearance {
            return Err(format!("tile clearance {} px", check.border_pixels));
        }
        if check.gutter_pixels.is_some_and(|g| g < clearance) {
            return Err(format!(
                "insufficient chart clearance at {:?}",
                check.insufficient.or(check.first_touch)
            ));
        }
        if check.occupied.is_none() {
            return Err("invalid transformed footprint".into());
        }
        Ok(())
    }
}

struct Side {
    owner: u64,
    from: usize,
    to: usize,
}

impl Side {
    fn cut(&self, opposite: Option<&Self>, uv: &[[f32; 2]], seams: &[bool]) -> bool {
        opposite.is_none_or(|other| {
            seams[self.from]
                || seams[other.from]
                || uv[self.from] != uv[other.to]
                || uv[self.to] != uv[other.from]
        })
    }
}

fn directed_sides(
    polygons: &[u64],
    rings: &[Vec<u64>],
    count: usize,
) -> Result<HashMap<(u64, u64), Side>, String> {
    if polygons.is_empty()
        || polygons.len() != rings.len()
        || polygons.iter().collect::<HashSet<_>>().len() != rings.len()
        || rings.iter().map(Vec::len).sum::<usize>() != count
    {
        return Err("invalid directed polygon keys".into());
    }
    let mut directed = HashMap::with_capacity(count);
    let mut offset = 0;
    for (&owner, ring) in polygons.iter().zip(rings) {
        if ring.len() < 3 || ring.iter().collect::<HashSet<_>>().len() != ring.len() {
            return Err(format!("invalid boundary of polygon {owner}"));
        }
        let start = offset;
        for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            if directed
                .insert(
                    (a, b),
                    Side {
                        owner,
                        from: offset,
                        to: start + (offset - start + 1) % ring.len(),
                    },
                )
                .is_some()
            {
                return Err(format!("ambiguous edge {a} to {b}"));
            }
            offset += 1;
        }
    }
    Ok(directed)
}

/// Canonical directed boundaries and splits, independent of atlas placement.
/// Compare only after verifying identical component ancestry and winding.
/// This records effective cuts, not an authorization to transfer attributes.
pub fn cut_signature(
    uv: &[[f32; 2]],
    seams: &[bool],
    polygons: &[u64],
    rings: &[Vec<u64>],
) -> Result<Vec<[u64; 3]>, String> {
    if seams.len() != uv.len() || uv.iter().flatten().any(|x| !x.is_finite()) {
        return Err("invalid corner stream".into());
    }
    let sides = directed_sides(polygons, rings, uv.len())?;
    let mut signature = Vec::new();
    for (&(a, b), side) in &sides {
        if side.cut(sides.get(&(b, a)), uv, seams) {
            signature.push([side.owner, a, b]);
        }
    }
    signature.sort_unstable();
    Ok(signature)
}

/// Mark or clear both half-edges of a polygon boundary. Each address is
/// [polygon key, starting vertex key, ending vertex key] in winding order.
/// Clearing a mark never welds discontinuous texture coordinates.
pub fn edit_seams(
    polygons: &[u64],
    rings: &[Vec<u64>],
    current: &[bool],
    addresses: &[[u64; 3]],
    marked: bool,
) -> Result<Vec<bool>, String> {
    if addresses.is_empty() {
        return Err("select at least one seam".into());
    }
    let directed = directed_sides(polygons, rings, current.len())?;
    let mut updated = current.to_vec();
    let mut touched = HashSet::new();
    for &[face, a, b] in addresses {
        let Some(side) = directed.get(&(a, b)) else {
            return Err(format!(
                "missing directed side {a} to {b} on polygon {face}"
            ));
        };
        if side.owner != face || !touched.insert((a.min(b), a.max(b))) {
            return Err(format!("wrong or repeated side on polygon {face}"));
        }
        let Some(other) = directed.get(&(b, a)) else {
            return Err(format!("open boundary {a} to {b} has no opposite side"));
        };
        updated[side.from] = marked;
        updated[other.from] = marked;
    }
    if updated == current {
        return Err("seams already have the requested state".into());
    }
    Ok(updated)
}

/// Join one boundary to its reversed mate. Only the complete moving chart
/// can change. Marked edges must be explicitly released before sewing.
pub struct Join<'a> {
    pub fixed: [u64; 3],
    pub moving: &'a [u64],
    pub clearance: f64,
}

impl Atlas {
    pub fn sewn(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        ids: &[Vec<u64>],
        pixels: u32,
        join: Join<'_>,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        use crate::math::Vec3;
        let [owner, a, b] = join.fixed;
        let fi = keys
            .iter()
            .position(|&id| id == owner)
            .ok_or("missing fixed polygon")?;
        let facet = self
            .inspect(mesh, uv, seams, keys, ids, &[fi], usize::MAX)?
            .remove(0);
        let side = |ring: &[u64], x: u64, y: u64| {
            ring.iter()
                .zip(ring.iter().cycle().skip(1))
                .position(|(&s, &t)| s == x && t == y)
                .ok_or("missing directed boundary")
        };
        let j = side(&facet.vertices, a, b)?;
        let other = facet.neighbors[j].ok_or("open side has no mate")?;
        let mi = keys
            .iter()
            .position(|&id| id == other)
            .ok_or("missing moving polygon")?;
        let k = side(&ids[mi], b, a)?;
        let fixed = self.labels[fi];
        let moving = self.labels[mi];
        let allowed: HashSet<_> = join.moving.iter().copied().collect();
        if fixed == moving
            || allowed.len() != join.moving.len()
            || allowed.len() != self.groups[moving].len()
            || self.groups[moving]
                .iter()
                .any(|&i| !allowed.contains(&keys[i]))
        {
            return Err(format!("select only the complete chart of polygon {other}"));
        }
        let edge = |i: usize, v: usize| {
            let r = &self.rings[i];
            (r.start + v, r.start + (v + 1) % r.len())
        };
        let (to_a, to_b) = edge(fi, j);
        let (from_b, from_a) = edge(mi, k);
        if seams[to_a] || seams[from_b] {
            return Err("clear the explicit seam first".into());
        }
        let at = |i: usize| Vec3::new(uv[i][0] as f64, uv[i][1] as f64, 0.);
        let src = at(from_b) - at(from_a);
        let dst = at(to_b) - at(to_a);
        if src.len() == 0. || dst.len() == 0. || (src.len() - dst.len()).abs() > 1e-5 * dst.len() {
            return Err(format!("incompatible UV lengths at edge {a} to {b}"));
        }
        let angle = src.cross(dst).z.atan2(src.dot(dst));
        let mut out = uv.to_vec();
        let mut temp = Vec::new();
        for &i in &self.groups[moving] {
            for n in self.rings[i].clone() {
                let p = at(to_a) + (at(n) - at(from_a)).rotate_z(angle);
                out[n] = if uv[n] == uv[from_a] {
                    uv[to_a]
                } else if uv[n] == uv[from_b] {
                    uv[to_b]
                } else {
                    [p.x as f32, p.y as f32]
                };
            }
            let old = polygon_measure(&uv[self.rings[i].clone()], &mut temp);
            let area = polygon_measure(&out[self.rings[i].clone()], &mut temp);
            if old == 0. || (area - old).abs() > 1e-5 * old.abs() {
                return Err(format!("sewing distorts polygon {}", keys[i]));
            }
        }
        let after = Self::analyze(mesh, &out, seams, pixels)?;
        if after.groups.len() + 1 != self.groups.len()
            || after.labels[fi] != after.labels[mi]
            || self.groups.iter().any(|group| {
                group
                    .iter()
                    .any(|&f| after.labels[f] != after.labels[group[0]])
            })
        {
            return Err("sewing changed unrelated connectivity".into());
        }
        let mut expected = cut_signature(uv, seams, keys, ids)?;
        expected.retain(|&edge| edge != join.fixed && edge != [other, b, a]);
        if cut_signature(&out, seams, keys, ids)? != expected {
            return Err("sewing altered another directed boundary".into());
        }
        after.validate_edit(mesh, &out, keys, pixels, join.clearance)?;
        Ok((out, after))
    }
}
