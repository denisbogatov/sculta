//! Analysis and storage of polygon-corner texture atlases.
//!
//! Uses Sculta's indexed connectivity, polygon areas and mesh measurements.
//! Coordinates are stored as f32, while placement and statistics use f64.

use crate::{PolyMesh, curves::poly_area_2d};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;

pub type Rect = ([f64; 2], [f64; 2]);

/// Copy a complete corner UV layer onto the original mesh. Vertex numbering
/// may differ, but each directed face must still start at the same corner.
/// The donor must carry only UVs and the optional import tag.
pub fn with_corner_uv(source: &PolyMesh, donor: PolyMesh) -> Result<PolyMesh, String> {
    let order = crate::spatial::ordered_sources(source, &donor)
        .ok_or("UV donor does not match the ordered face loops")?;
    for (point, index) in donor.verts.iter().zip(order) {
        if *point != source.verts[index] {
            return Err("UV donor moved a source vertex".into());
        }
    }
    if !donor.materials.is_empty()
        || donor.placement_count != 1
        || donor.pivot.is_some()
        || donor.render_meta.is_some()
        || !donor.surfaces.is_empty()
    {
        return Err("Unexpected mesh attributes on UV donor".into());
    }
    for face in &donor.faces {
        if face.mat_id != 0
            || !face.colors.is_empty()
            || face.surface.is_some()
            || !(face.tags.is_empty() || face.tags.len() == 1 && face.has_tag("imported"))
        {
            return Err("Unexpected face attributes on UV donor".into());
        }
        if face.uvs.len() != face.verts.len() || !face.uvs.iter().flatten().all(|v| v.is_finite()) {
            return Err("UV donor needs a finite sample at every corner".into());
        }
    }
    let mut result = source.clone();
    for (dst, src) in result.faces.iter_mut().zip(donor.faces) {
        dst.uvs = src.uvs;
    }
    Ok(result)
}

/// Tile distances remain fixed as charts shrink. Relative padding uses
/// tenths of the sum of geometric mean side lengths on each side.
pub enum Padding {
    Tile(f64),
    Region {
        origin: [f64; 2],
        side: f64,
        gap: f64,
    },
    Relative {
        fraction: f64,
        rectangular: bool,
    },
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub enum ChartFilter {
    FaceIds(Vec<u64>),
    Role(String),
    Domain { role: String, slot: u32 },
}

#[derive(Clone, Copy, Default)]
pub struct MirrorStack<'a> {
    pub pairs: &'a [[u64; 2]],
    pub domains: Option<&'a [(String, u32)]>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum PackingScale {
    Fit,
    TranslateOnly,
    /// Translate without resizing. PixelPlacement.gap is the inter-chart
    /// spacing only. The explicit margin applies to the tile and region.
    TranslateWithMargin {
        margin_pixels: f64,
    },
}

pub struct PixelPlacement<'a> {
    pub rotate: bool,
    pub gap: f64,
    pub region: Option<[u32; 3]>,
    pub filter: Option<ChartFilter>,
    pub domains: Option<&'a [(String, u32)]>,
    pub mirrors: &'a [[u64; 2]],
}

pub struct Fit {
    pub coordinates: Vec<[f32; 2]>,
    pub measurement: Atlas,
    pub normalized_density: f64,
}

/// Recover a physical density after a common-scale placement. Outline and
/// panel charts need the caller's mesh validity checks in both coordinate sets.
#[derive(Clone, Copy)]
pub enum Restoration {
    SeparateQuads(f64),
    Outlines(f64),
    Panels(f64),
}

pub struct ChartPacking<'a> {
    pub faces: &'a [usize],
    pub relative: bool,
    pub quarter_turns: bool,
    pub margin: f64,
    pub restore: Option<Restoration>,
}

/// A point footprint can occur in a palette atlas, including off-tile.
/// A line has distinct coordinates even though it also has zero area.
pub enum SampleAddress {
    Extended,
    Point,
    Center([u32; 2]),
}

/// Geometry for the caller's existing convexity and intersection checks.
/// A panel may be concave as a whole; validate its individual faces.
pub enum CapGeometry {
    Outline(PolyMesh),
    Panel(PolyMesh, Vec<crate::math::Vec3>),
}

impl Atlas {
    /// Build a small planar patch with one UV sample per mesh point. The
    /// cap loop runs opposite to the patch and must contain every vertex.
    pub fn cap_geometry(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        chart: usize,
        panels: bool,
    ) -> Result<CapGeometry, String> {
        use crate::math::Vec3;
        use smallvec::SmallVec;
        let group = self.groups.get(chart).ok_or("unknown UV cap")?;
        if group.len() > 3
            || seams.len() != uv.len()
            || self.rings.last().map(|r| r.end) != Some(uv.len())
        {
            return Err("expected a UV cap of up to three faces".into());
        }
        let mut patch = PolyMesh::new();
        let mut indices = HashMap::new();
        let mut normals = Vec::new();
        let mut marked = Vec::new();
        for &face in group {
            let ring = &mesh.faces.get(face).ok_or("unknown cap face")?.verts;
            let range = self.rings[face].clone();
            if ring.len() != range.len() {
                return Err("invalid cap ring".into());
            }
            let mut ids = SmallVec::<[usize; 4]>::new();
            for (&point, k) in ring.iter().zip(range.clone()) {
                let p = Vec3::new(f64::from(uv[k][0]), f64::from(uv[k][1]), 0.);
                let local = *indices.entry(point).or_insert_with(|| patch.add_vert(p));
                if patch.verts[local] != p {
                    return Err(format!("UV slit at cap point {point}"));
                }
                ids.push(local);
            }
            for (j, k) in range.enumerate() {
                if seams[k] {
                    marked.push(crate::mesh::edge_key(ids[j], ids[(j + 1) % ids.len()]))
                }
            }
            let local = patch.add_face(ids, 0, None);
            let normal = patch.face_normal(local);
            if normal.z <= 0. {
                return Err(format!("inverted UV cap polygon {face}"));
            }
            normals.push(normal);
        }
        let adj = patch.build_adjacency();
        if marked.iter().any(|e| adj.edge_faces[e].len() > 1) {
            return Err("internal seam in UV cap".into());
        }
        let mut loops = adj.cap_loops()?;
        if loops.len() != 1
            || loops[0].vertices.len() != indices.len()
            || indices.len() + group.len() != adj.edge_faces.len() + 1
        {
            return Err(format!(
                "expected a disk without interior vertices at chart {chart}"
            ));
        }
        let mut perimeter = loops.remove(0).vertices;
        perimeter[1..].reverse();
        let mut outline = PolyMesh::new();
        for i in perimeter {
            outline.add_vert(patch.verts[i]);
        }
        outline.add_face(
            (0..indices.len()).collect::<SmallVec<[usize; 4]>>(),
            0,
            None,
        );
        let area = self.area[chart];
        if outline.face_normal(0).z <= 0. || (outline.face_area(0) - area).abs() > area * 1e-5 {
            return Err(format!(
                "UV patch does not tile the boundary of chart {chart}"
            ));
        }
        if panels && group.len() > 1 {
            Ok(CapGeometry::Panel(patch, normals))
        } else {
            Ok(CapGeometry::Outline(outline))
        }
    }
}

/// Density in pixels per model unit. Whole-atlas rescaling preserves
/// placement relative to the origin instead of re-centering each chart.
pub enum DensityGoal<'a> {
    ConserveArea,
    Charts {
        faces: &'a [usize],
        complete: bool,
        rate: f64,
    },
    UniformScale(f64),
}

pub struct DensityEdit {
    pub coordinates: Vec<[f32; 2]>,
    pub measurement: Atlas,
    pub margin_preserved: Option<bool>,
}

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
    resolution: u32,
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
    /// Partition an unparameterized mesh using only marked edges. Coincident
    /// endpoints are temporary and do not assign UVs to the mesh.
    pub fn from_seams(mesh: &PolyMesh, seams: &[bool]) -> Result<Self, String> {
        Self::analyze(mesh, &vec![[0.; 2]; seams.len()], seams, 1)
    }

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
            resolution,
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

    fn selection_mask(&self, faces: &[usize], complete: bool) -> Result<Vec<bool>, String> {
        let mut enabled = vec![false; self.groups.len()];
        let mut counts = vec![0; enabled.len()];
        let mut seen = vec![false; self.labels.len()];
        for &face in faces {
            if face >= seen.len() || std::mem::replace(&mut seen[face], true) {
                return Err(format!("invalid or repeated polygon {face}"));
            }
            counts[self.labels[face]] += 1;
        }
        for (index, count) in counts.into_iter().enumerate() {
            enabled[index] = count != 0;
            if complete && enabled[index] && count != self.groups[index].len() {
                return Err(format!("incomplete UV island {index}"));
            }
        }
        Ok(enabled)
    }

    /// Whole charts in canonical order, independent of face selection order.
    pub fn selected_charts(&self, faces: &[usize]) -> Result<Vec<usize>, String> {
        let mask = self.selection_mask(faces, true)?;
        Ok(mask
            .into_iter()
            .enumerate()
            .filter_map(|(c, selected)| selected.then_some(c))
            .collect())
    }

    pub fn normalize_density(
        mesh: &PolyMesh,
        data: &[[f32; 2]],
        seams: &[bool],
        pixels: u32,
        goal: DensityGoal<'_>,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        let edit = Self::normalize_with_margin(mesh, data, seams, pixels, goal, None)?;
        Ok((edit.coordinates, edit.measurement))
    }

    /// Certify a previous packing only for the full selection in mesh order.
    pub fn normalize_with_margin(
        mesh: &PolyMesh,
        data: &[[f32; 2]],
        seams: &[bool],
        pixels: u32,
        goal: DensityGoal<'_>,
        margin: Option<f64>,
    ) -> Result<DensityEdit, String> {
        if let Some(value) = margin {
            if !(0.0..=0.1).contains(&value)
                || !matches!(goal, DensityGoal::Charts { faces, .. }
                    if faces.iter().copied().eq(0..mesh.faces.len()))
            {
                return Err("check the packed margin on every face in order".into());
            }
        }
        let (coordinates, measurement, input) =
            Self::scaled_coordinates(mesh, data, seams, pixels, goal)?;
        verify_indexed_borders(mesh, data, &coordinates)?;
        Ok(DensityEdit {
            margin_preserved: margin.map(|value| input.preserves_margin(&measurement, value)),
            coordinates,
            measurement,
        })
    }

    fn scaled_coordinates(
        mesh: &PolyMesh,
        data: &[[f32; 2]],
        seams: &[bool],
        pixels: u32,
        goal: DensityGoal<'_>,
    ) -> Result<(Vec<[f32; 2]>, Self, Self), String> {
        use DensityGoal::*;
        let input = Self::analyze(mesh, data, seams, pixels)?;
        let enabled = match goal {
            Charts {
                faces, complete, ..
            } => input.selection_mask(faces, complete)?,
            _ => vec![true; input.groups.len()],
        };
        // Even a single requested face may scale its entire chart. Keep
        // unselected charts out of both the input and stored density checks.
        let selected: Vec<_> = (0..input.labels.len())
            .filter(|&i| enabled[input.labels[i]])
            .collect();
        let keys: Vec<_> = (0..mesh.faces.len() as u64).collect();
        let rings = indexed_rings(mesh);
        input.require_mapping(mesh, data, seams, &keys, &rings, &selected)?;
        let original_area = input.area.iter().sum::<f64>();
        let desired = match goal {
            UniformScale(value) => value,
            ConserveArea => {
                let area: f64 = mesh
                    .faces
                    .iter()
                    .enumerate()
                    .map(|(index, _)| mesh.face_area(index))
                    .sum();
                f64::from(pixels) * (original_area / area).sqrt()
            }
            Charts { rate, .. } => rate,
        };
        if !(desired.is_finite() && desired > 0.) {
            return Err("density must be positive and finite".into());
        }
        let mut result = data.to_owned();
        for (c, group) in input.groups.iter().enumerate().filter(|(c, _)| enabled[*c]) {
            let rate = input.texels_per_unit[group[0]];
            if rate <= 0. {
                return Err(format!("island {c} has no usable area"));
            }
            let (min, max) = input.boxes[c];
            let (factor, origin) = match goal {
                UniformScale(_) => (desired / input.average, [0.; 2]),
                _ => (
                    desired / rate,
                    [(min[0] + max[0]) / 2., (min[1] + max[1]) / 2.],
                ),
            };
            for &polygon in group {
                for pair in &mut result[input.rings[polygon].clone()] {
                    for (coordinate, center) in pair.iter_mut().zip(origin) {
                        *coordinate = ((f64::from(*coordinate) - center) * factor + center) as f32;
                    }
                }
            }
        }
        let measured = Self::analyze(mesh, &result, seams, pixels)?;
        if input.labels != measured.labels {
            return Err("density edit changed chart boundaries".into());
        }
        measured.require_mapping(mesh, &result, seams, &keys, &rings, &selected)?;
        for (chart, group) in measured.groups.iter().enumerate() {
            let error = (measured.texels_per_unit[group[0]] - desired).abs();
            if enabled[chart] && error > desired * 1e-5 {
                return Err(format!("density error {error} on island {chart}"));
            }
        }
        if matches!(goal, ConserveArea)
            && (original_area - measured.area.iter().sum::<f64>()).abs() > original_area * 1e-5
        {
            return Err("UV area was not conserved".into());
        }
        Ok((result, measured, input))
    }

    pub fn sample_address(
        &self,
        coordinates: &[[f32; 2]],
        polygon: usize,
        size: u32,
    ) -> Result<SampleAddress, String> {
        let ring = self
            .rings
            .get(polygon)
            .and_then(|r| coordinates.get(r.clone()))
            .ok_or("missing polygon coordinates")?;
        if size == 0 || ring.is_empty() || !ring.iter().flatten().all(|v| v.is_finite()) {
            return Err("invalid sample address".into());
        }
        let point = ring[0];
        if ring.iter().any(|&uv| uv != point) {
            return Ok(SampleAddress::Extended);
        }
        let mut texel = [0; 2];
        let span = f64::from(size);
        for (i, value) in point.into_iter().enumerate() {
            let scaled = f64::from(value) * span;
            if !(0.0..span).contains(&scaled) {
                return Ok(SampleAddress::Point);
            }
            let index = scaled.floor();
            if ((index + 0.5) / span) as f32 != value {
                return Ok(SampleAddress::Point);
            }
            texel[i] = index as u32;
        }
        Ok(SampleAddress::Center(texel))
    }

    pub fn corner_charts(&self) -> Vec<usize> {
        self.rings
            .iter()
            .enumerate()
            .flat_map(|(i, r)| r.clone().map(move |_| self.labels[i]))
            .collect()
    }

    fn check_convex_chart(
        &self,
        mesh: &PolyMesh,
        data: &[[f32; 2]],
        c: usize,
        rectangular: bool,
    ) -> Result<(), String> {
        let (min, max) = self.boxes[c];
        let mut interior = HashSet::new();
        let mut samples = HashMap::new();
        for &face in &self.groups[c] {
            let ring = data
                .get(self.rings[face].clone())
                .ok_or("missing chart coordinates")?;
            let vertices = &mesh.faces.get(face).ok_or("missing polygon")?.verts;
            if vertices.len() != ring.len() {
                return Err("polygon does not match atlas".into());
            }
            let point = |k: usize| ring[k % ring.len()].map(f64::from);
            for i in 0..ring.len() {
                let p = point(i);
                let q = point(i + 1);
                let r = point(i + 2);
                if crate::curves::cross2d(p.into(), q.into(), r.into()) <= 0. {
                    return Err(format!("expected positive convex UV polygon {face}"));
                }
                if rectangular {
                    if samples
                        .insert(vertices[i], ring[i])
                        .is_some_and(|p| p != ring[i])
                    {
                        return Err(format!(
                            "scaled packing cannot bridge a UV slit at polygon {face}, point {}",
                            vertices[i]
                        ));
                    }
                    let boundary = (0..2).any(|axis| {
                        let tolerance = (max[axis] - min[axis]) * 1e-6;
                        [min[axis], max[axis]].iter().any(|side| {
                            (p[axis] - side).abs().max((q[axis] - side).abs()) <= tolerance
                        })
                    });
                    if !boundary {
                        let key =
                            crate::mesh::edge_key(vertices[i], vertices[(i + 1) % vertices.len()]);
                        if !interior.remove(&key) {
                            interior.insert(key);
                        }
                    }
                }
            }
        }
        let discrepancy = ((max[0] - min[0]) * (max[1] - min[1]) - self.area[c]).abs();
        if rectangular && (!interior.is_empty() || discrepancy > self.area[c] * 1e-5) {
            return Err(format!("chart {c} does not tile its bounding rectangle"));
        }
        Ok(())
    }

    /// Validate the requested subset and the proof required for its chart shape.
    pub fn pack_selection(
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        request: ChartPacking<'_>,
        validate: impl Fn(CapGeometry) -> Result<(), String>,
    ) -> Result<Fit, String> {
        use Restoration::*;
        let ChartPacking {
            faces,
            relative,
            quarter_turns,
            margin,
            restore,
        } = request;
        if faces.is_empty() || !(0.0..=0.1).contains(&margin) {
            return Err("select whole islands with a margin between 0 and 0.1".into());
        }
        let input = Self::analyze(mesh, uv, seams, 1)?;
        let selected = input.selected_charts(faces)?;
        let separate = matches!(restore, Some(SeparateQuads(_)));
        let budget = if separate { 256 } else { 128 };
        if selected.len() > budget || selected.iter().any(|&i| input.area[i] <= 0.) {
            return Err(format!("expected at most {budget} nonempty charts"));
        }
        let density = match restore {
            None => None,
            Some(SeparateQuads(rate) | Outlines(rate) | Panels(rate)) => {
                if quarter_turns
                    || !relative
                    || faces.len() != mesh.faces.len()
                    || !(1e-6..=100.).contains(&rate)
                {
                    return Err("density recovery requires a complete fixed relative packing and a valid target".into());
                }
                let min = if matches!(restore, Some(Panels(_))) {
                    3
                } else {
                    4
                };
                if faces.len() > budget
                    || mesh
                        .faces
                        .iter()
                        .any(|f| !(min..=4).contains(&f.verts.len()))
                {
                    return Err(format!(
                        "expected up to {budget} polygons with {min} to 4 sides"
                    ));
                }
                if separate && (selected.len() != faces.len() || seams.contains(&false)) {
                    return Err("each quad must be an individually marked island".into());
                }
                Some(rate)
            }
        };
        let keys: Vec<_> = (0..mesh.faces.len() as u64).collect();
        let rings = indexed_rings(mesh);
        let check = |atlas: &Self, data: &[[f32; 2]]| -> Result<(), String> {
            // A nonempty island can still contain a collapsed triangle.
            // Existing mirrored faces are valid if their winding is preserved.
            atlas.require_mapping(mesh, data, seams, &keys, &rings, faces)?;
            if let Some(Outlines(_) | Panels(_)) = restore {
                let panels = matches!(restore, Some(Panels(_)));
                for &id in &selected {
                    validate(atlas.cap_geometry(mesh, data, seams, id, panels)?)?;
                }
            }
            Ok(())
        };
        check(&input, uv)?;
        let padding = if relative {
            Padding::Relative {
                fraction: margin,
                rectangular: restore.is_none(),
            }
        } else {
            Padding::Tile(margin)
        };
        let result = input.fit(mesh, uv, seams, &selected, padding, quarter_turns, density)?;
        check(&result.measurement, &result.coordinates)?;
        verify_placement(mesh, uv, &result.coordinates, &keys, &rings, None)?;
        Ok(result)
    }

    /// Find a common scale for complete islands, optionally allowing quarter turns.
    pub fn fit(
        &self,
        mesh: &PolyMesh,
        coordinates: &[[f32; 2]],
        seams: &[bool],
        charts: &[usize],
        padding: Padding,
        rotate: bool,
        restore: Option<f64>,
    ) -> Result<Fit, String> {
        self.fit_by_face(
            mesh,
            coordinates,
            seams,
            charts,
            padding,
            rotate,
            None,
            restore,
            None,
        )
    }

    fn fit_by_face(
        &self,
        mesh: &PolyMesh,
        coordinates: &[[f32; 2]],
        seams: &[bool],
        charts: &[usize],
        padding: Padding,
        rotate: bool,
        fixed_margin: Option<f64>,
        restore: Option<f64>,
        keys: Option<&[u64]>,
    ) -> Result<Fit, String> {
        // A projected patch can renumber charts. Identify a member in the source mesh.
        let chart = |c: usize| match self.groups[c].first().and_then(|&face| keys?.get(face)) {
            Some(id) => format!("chart containing polygon {id}"),
            None => format!("chart {c}"),
        };
        let mut slots = vec![None; self.groups.len()];
        let mut dimensions = Vec::with_capacity(charts.len());
        let mut largest = 0_f64;
        if charts.is_empty() || (restore.is_some() && charts.len() != slots.len()) {
            return Err("select charts, or the full atlas for density restoration".into());
        }
        for &c in charts {
            if c >= slots.len() || slots[c].replace((0., 0., false)).is_some() {
                return Err(format!("invalid chart {c} in packing selection"));
            }
            if self.area[c] <= 0. {
                if keys.is_some() {
                    return Err(format!("{} has no UV area", chart(c)));
                }
                return Err(format!("invalid chart {c} in packing selection"));
            }
            let (lo, hi) = self.boxes[c];
            let extent = (hi[0] - lo[0], hi[1] - lo[1]);
            largest = largest.max(extent.0).max(extent.1);
            dimensions.push(extent);
        }
        let guard = f64::from(f32::EPSILON) * 2.;
        let mut origin = [0.; 2];
        let mut size = 1.;
        let (constant, proportional, translation) = match padding {
            Padding::Tile(gap) if (0.0..0.5).contains(&gap) => (gap, 0., (gap + guard) / 2.),
            Padding::Region {
                origin: start,
                side,
                gap,
            } if restore.is_none()
                && side > 0.
                && gap >= 0.
                && start
                    .iter()
                    .all(|&x| x >= 0. && x + side <= 1. + f64::EPSILON) =>
            {
                if fixed_margin.unwrap_or(gap) * 2. >= side {
                    return Err("packing gutter must be less than half the region side".into());
                }
                origin = start;
                size = side;
                (gap, 0., (gap + guard) / 2.)
            }
            Padding::Relative {
                fraction,
                rectangular,
            } if fraction.is_finite() && fraction >= 0. => {
                for &c in charts {
                    self.check_convex_chart(mesh, coordinates, c, rectangular)?;
                }
                let sum: f64 = dimensions
                    .iter()
                    .map(|&(x, y)| f64::from(((x as f32) * (y as f32)).sqrt()))
                    .sum();
                let half_gap = (f64::from(fraction as f32) * sum * f64::from(0.1_f32)) as f32;
                if !half_gap.is_finite() || (fraction != 0. && half_gap == 0.) {
                    return Err("relative padding cannot be represented".into());
                }
                (0., 2. * f64::from(half_gap), 0.)
            }
            _ => return Err("invalid padding".into()),
        };
        // MaxRects includes half a pad on each side of every box. Adjust
        // both sides of the bin and its origin, leaving pair spacing intact.
        // The offset can be negative even though the final inset cannot.
        let shift = fixed_margin.map_or(0., |margin| margin - constant);
        let (poses, scale) = if fixed_margin.is_some() {
            let side = size - 2. * (translation + shift);
            let poses = super::try_pack_unrotated(&dimensions, side, constant + guard)
                .ok_or("no placement at original scale with requested spacing")?;
            (poses, 1.)
        } else {
            let mut range = 0.0..size * largest.recip();
            let mut scaled = dimensions.clone();
            let mut solution = None;
            // Keep the last successful solution even if the heuristic fails
            // to find another one at a neighboring scale.
            for _ in 0..18 {
                let factor = (range.start + range.end) / 2.;
                for (dst, &(x, y)) in scaled.iter_mut().zip(&dimensions) {
                    *dst = (x * factor, y * factor);
                }
                let distance = constant + factor * proportional + guard;
                let side = size - 2. * translation;
                let poses = if rotate {
                    super::try_pack_maxrects(&scaled, side, distance, &super::UV_POLICY_ARMS[0])
                } else {
                    super::try_pack_unrotated(&scaled, side, distance)
                };
                if let Some(poses) = poses {
                    solution = Some(poses);
                    range.start = factor;
                } else {
                    range.end = factor;
                }
            }
            let poses = solution.ok_or("no placement with requested spacing")?;
            (poses, range.start)
        };
        if poses.len() != charts.len() || (!rotate && poses.iter().any(|pose| pose.2)) {
            return Err("placement does not satisfy the orientation policy".into());
        }
        for (pose, &c) in poses.into_iter().zip(charts) {
            slots[c] = Some((
                pose.0 + origin[0] + shift,
                pose.1 + origin[1] + shift,
                pose.2,
            ));
        }
        let raw = self.place(coordinates, &slots, translation, scale)?;
        let gap = constant + proportional * scale;
        let inset = fixed_margin.unwrap_or((constant + gap) / 2.);
        let store = |ratio: f64| -> Result<_, String> {
            let data: Vec<_> = raw
                .iter()
                .map(|pair| pair.map(|x| (x * ratio) as f32))
                .collect();
            let measured = Self::analyze(mesh, &data, seams, 1)?;
            if measured.labels != self.labels {
                return Err("packed chart membership changed".into());
            }
            if !measured.clear(charts, inset * ratio, gap * ratio) {
                return Err("stored chart bounds violate packing clearance".into());
            }
            Ok((data, measured))
        };
        let (mut coordinates, mut measurement) = store(1.)?;
        for &c in charts {
            let (lo, hi) = measurement.boxes[c];
            if (0..2).any(|axis| {
                lo[axis] < origin[axis] + inset || hi[axis] > origin[axis] + size - inset
            }) {
                return Err(format!("{} exceeds its packing region", chart(c)));
            }
            let goal = self.area[c] * scale * scale;
            if (measurement.area[c] - goal).abs() > goal * 1e-5 {
                return Err(format!("{} lost area during packing", chart(c)));
            }
        }
        let normalized_density = measurement.average;
        if let Some(rate) = restore {
            if !rate.is_finite() || rate <= 0. || normalized_density <= 0. {
                return Err("invalid restoration density".into());
            }
            (coordinates, measurement) = store(rate / normalized_density)?;
            for &c in charts {
                if (measurement.texels_per_unit[self.groups[c][0]] - rate).abs() > rate * 1e-5 {
                    return Err(format!("chart {c} density could not be restored"));
                }
            }
        }
        Ok(Fit {
            coordinates,
            measurement,
            normalized_density,
        })
    }

    /// Validate existing correspondences before any movement. A reflected
    /// pair can be fixed or selected together, never partially selected.
    fn selected_mirrors(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        keys: &[u64],
        charts: &[usize],
        stack: MirrorStack<'_>,
        pixels: u32,
        gap: f64,
    ) -> Result<Vec<(usize, usize)>, String> {
        let mut selected = Vec::new();
        if stack.pairs.is_empty() {
            return Ok(selected);
        }
        let input =
            self.domain_coverage(mesh, uv, keys, stack.pairs, stack.domains, pixels, gap)?;
        if let Some(pair) = input.first_conflict {
            return Err(format!("undeclared sharing at {pair:?}"));
        }
        for &[a, b] in stack.pairs {
            let locate = |key| {
                keys.iter()
                    .position(|&id| id == key)
                    .ok_or("unknown mirror polygon")
            };
            let (i, j) = (locate(a)?, locate(b)?);
            let left = charts.contains(&self.labels[i]);
            if left != charts.contains(&self.labels[j]) {
                return Err(format!("incomplete mirror selection {a}/{b}"));
            }
            if left {
                selected.push((i, j));
            }
        }
        Ok(selected)
    }

    /// Repack complete charts at the requested square resolution. Discontinuities
    /// must survive conversion to f32, even when the gutter is zero.
    pub fn pack_pixels(
        &self,
        mesh: &PolyMesh,
        coordinates: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        corners: &[Vec<u64>],
        pixels: u32,
        placement: PixelPlacement<'_>,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        self.pack_pixels_with_scale(
            mesh,
            coordinates,
            seams,
            keys,
            corners,
            pixels,
            placement,
            PackingScale::Fit,
        )
    }

    /// TranslateOnly preserves chart orientation and size, including on partial selections.
    pub fn pack_pixels_with_scale(
        &self,
        mesh: &PolyMesh,
        coordinates: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        corners: &[Vec<u64>],
        pixels: u32,
        placement: PixelPlacement<'_>,
        sizing: PackingScale,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        let packed = self.place_pixels(
            mesh,
            coordinates,
            seams,
            keys,
            corners,
            pixels,
            placement,
            sizing,
        )?;
        verify_placement(mesh, coordinates, &packed.0, keys, corners, None)?;
        Ok(packed)
    }

    fn place_pixels(
        &self,
        mesh: &PolyMesh,
        coordinates: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        corners: &[Vec<u64>],
        pixels: u32,
        placement: PixelPlacement<'_>,
        sizing: PackingScale,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        if sizing != PackingScale::Fit && (placement.rotate || !placement.mirrors.is_empty()) {
            return Err("translation-only packing excludes rotation and mirror stacks".into());
        }
        if pixels == 0 || self.groups.len() > 128 {
            return Err("pixel packing requires a positive size and at most 128 charts".into());
        }
        let PixelPlacement {
            gap,
            rotate,
            region,
            filter,
            domains,
            mirrors,
        } = placement;
        let by_role = |name: String, slot: Option<u32>| -> Result<Vec<usize>, String> {
            let labels = domains
                .filter(|r| r.len() == keys.len() && !name.is_empty())
                .ok_or("missing polygon roles")?;
            let ids: Vec<_> = keys
                .iter()
                .zip(labels)
                .filter_map(|(&k, (r, s))| {
                    (*r == name && slot.is_none_or(|id| id == *s)).then_some(k)
                })
                .collect();
            if ids.is_empty() {
                return Err("no faces in requested packing domain".into());
            }
            Ok(self.chart_selection(keys, &ids)?.0)
        };
        let mut charts = match filter {
            None => (0..self.groups.len()).collect(),
            Some(ChartFilter::FaceIds(ids)) => self.chart_selection(keys, &ids)?.0,
            Some(ChartFilter::Role(name)) => by_role(name, None)?,
            Some(ChartFilter::Domain { role, slot }) => by_role(role, Some(slot))?,
        };
        // A declared stack keeps its existing corner correspondence. Never
        // infer sharing from equal bounding boxes or material labels.
        let mut copies = Vec::new();
        let stack = MirrorStack {
            pairs: mirrors,
            domains,
        };
        for (i, j) in self.selected_mirrors(mesh, coordinates, keys, &charts, stack, pixels, gap)? {
            let p = self.rings[i].clone();
            let q = self.rings[j].clone();
            let offset = reflection(&coordinates[p.clone()], &coordinates[q.clone()])
                .ok_or("missing reflected corners")?;
            copies.push((p, q, offset));
            charts.retain(|&c| c != self.labels[j]);
        }
        let resolution = f64::from(pixels);
        let [x, y, side] = region.unwrap_or([0, 0, pixels]);
        if side == 0 || side > pixels || x > pixels - side || y > pixels - side {
            return Err("packing region outside the texture".into());
        }
        let margin = match sizing {
            PackingScale::Fit => None,
            PackingScale::TranslateOnly => Some(gap),
            PackingScale::TranslateWithMargin { margin_pixels } => {
                if self.resolution != pixels
                    || !margin_pixels.is_finite()
                    || margin_pixels < 0.
                    || !gap.is_finite()
                    || gap < 0.
                {
                    return Err("invalid packing resolution, margin or spacing".into());
                }
                Some(margin_pixels)
            }
        };
        let result = self.fit_by_face(
            mesh,
            coordinates,
            seams,
            &charts,
            Padding::Region {
                origin: [f64::from(x) / resolution, f64::from(y) / resolution],
                side: f64::from(side) / resolution,
                gap: gap / resolution,
            },
            rotate,
            margin.map(|value| value / resolution),
            None,
            Some(keys),
        )?;
        let mut stored = result.coordinates;
        for (src, dst, offset) in copies {
            let n = dst.len();
            for (k, i) in src.enumerate() {
                stored[dst.start + (offset + n - k) % n] = stored[i];
            }
        }
        if cut_signature(coordinates, seams, keys, corners)?
            != cut_signature(&stored, seams, keys, corners)?
        {
            return Err("packing changed UV cuts".into());
        }
        let measured = Self::analyze(mesh, &stored, seams, pixels)?;
        measured.validate_spacing(
            mesh,
            &stored,
            keys,
            pixels,
            margin.unwrap_or(gap),
            gap,
            mirrors,
            domains,
        )?;
        Ok((stored, measured))
    }

    /// A clearance claim concerns the same islands on both sides of an edit.
    /// Passing a smaller local gutter does not imply the old padding survived.
    pub fn preserves_margin(&self, updated: &Self, margin: f64) -> bool {
        if self.labels != updated.labels || self.groups.len() != updated.groups.len() {
            return false;
        }
        let charts: Vec<_> = (0..self.groups.len()).collect();
        self.clear(&charts, margin, margin) && updated.clear(&charts, margin, margin)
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

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Proximity {
    uv: [f64; 2],
    radius_pixels: f64,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BoundaryQuery {
    Corner([u64; 2]),
    Edge([u64; 3]),
    NearestCorner(Proximity),
    NearestEdge(Proximity),
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ShellQuery {
    ShellOf(u64),
    FaceAt([f64; 2]),
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
pub enum SurfaceQuery {
    Boundary(BoundaryQuery),
    Shell(ShellQuery),
}

#[derive(serde::Serialize)]
#[serde(untagged)]
pub enum SurfaceHit {
    Boundary(BoundaryHit),
    Shell(ShellHit),
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShellHit {
    pub face_id: u64,
    pub point_ids: Vec<u64>,
    /// Ephemeral face and loop offsets for this exact mesh only.
    pub local_corners: Vec<[usize; 2]>,
    pub coordinates: Vec<[f64; 2]>,
    pub shell_face_ids: Vec<u64>,
    /// Full shell on the current mesh, in shell_face_ids order.
    pub local_shell_faces: Vec<usize>,
    pub shell_bounds: Rect,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BoundaryHit {
    pub face_id: u64,
    pub point_ids: Vec<u64>,
    /// In point_ids order, including a closing edge's wrap to loop zero.
    pub local_corners: Vec<[usize; 2]>,
    pub coordinates: Vec<[f64; 2]>,
    pub shell_face_ids: Vec<u64>,
    /// Includes members outside the scoped pick page.
    pub local_shell_faces: Vec<usize>,
    pub distance_pixels: f64,
    pub outgoing_edge: [u64; 3],
    pub outgoing_cut: bool,
    pub marked_seam: bool,
    pub opposite_marked_seam: Option<bool>,
    pub physical_cut: bool,
    pub opposite_face_id: Option<u64>,
    pub opposite_edge: Option<[u64; 3]>,
    pub opposite_coordinates: Option<[[f64; 2]; 2]>,
    /// Only corner picks have a second incident side in the selected polygon.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incoming_side: Option<BoundarySide>,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BoundarySide {
    pub edge: [u64; 3],
    pub cut: bool,
    pub marked_seam: bool,
    pub opposite_marked_seam: Option<bool>,
    pub physical_cut: bool,
    pub opposite_edge: Option<[u64; 3]>,
    pub opposite_coordinates: Option<[[f64; 2]; 2]>,
}

impl Atlas {
    /// Face selection uses authoring loops. An internal render diagonal is
    /// part of the face interior, while a shared edge needs a directed pick.
    pub fn pick_surface(
        &self,
        uv: &[[f32; 2]],
        keys: &[u64],
        chosen: &[usize],
        facets: &[Facet],
        query: SurfaceQuery,
    ) -> Result<SurfaceHit, String> {
        let query = match query {
            SurfaceQuery::Boundary(target) => {
                return self
                    .pick_boundary(uv, keys, chosen, facets, self.resolution, target)
                    .map(SurfaceHit::Boundary);
            }
            SurfaceQuery::Shell(target) => target,
        };
        if self.rings.last().map(|r| r.end) != Some(uv.len())
            || self.labels.len() != keys.len()
            || chosen.len() != facets.len()
        {
            return Err("invalid UV face selection".into());
        }
        let mut hit = None;
        for (&i, face) in chosen.iter().zip(facets) {
            if keys.get(i) != Some(&face.polygon) || self.rings[i].len() != face.vertices.len() {
                return Err("stale UV face selection".into());
            }
            let ring = &uv[self.rings[i].clone()];
            match query {
                ShellQuery::ShellOf(id) if id != face.polygon => continue,
                ShellQuery::ShellOf(_) => {}
                ShellQuery::FaceAt([u, v]) => {
                    if !u.is_finite() || !v.is_finite() {
                        return Err("invalid UV position".into());
                    }
                    let outline: Vec<_> = ring
                        .iter()
                        .map(|&[x, y]| (f64::from(x), f64::from(y)))
                        .collect();
                    let tolerance = 1e-8 / f64::from(self.resolution);
                    if outline
                        .iter()
                        .zip(outline.iter().cycle().skip(1))
                        .any(|(&a, &b)| {
                            crate::curves::seg_dist2_2d((u, v), a, b) <= tolerance * tolerance
                        })
                    {
                        return Err(format!(
                            "pick a directed edge or corner on face {}",
                            face.polygon
                        ));
                    }
                    if !crate::sketch2d::point_in_loop_2d((u, v), &outline) {
                        continue;
                    }
                    if face.folded || face.degenerate {
                        return Err(format!("invalid UV interior on face {}", face.polygon));
                    }
                }
            }
            if hit.replace((i, face, ring)).is_some() {
                return Err(
                    "ambiguous UV face, restrict the selection or specify a face ID".into(),
                );
            }
        }
        let (i, face, ring) = hit.ok_or("no UV face in selection")?;
        let chart = self.labels[i];
        Ok(SurfaceHit::Shell(ShellHit {
            face_id: face.polygon,
            point_ids: face.vertices.clone(),
            local_corners: (0..ring.len()).map(|j| [i, j]).collect(),
            coordinates: ring.iter().map(|p| p.map(f64::from)).collect(),
            shell_face_ids: self.groups[chart].iter().map(|&j| keys[j]).collect(),
            local_shell_faces: self.groups[chart].clone(),
            shell_bounds: self.boxes[chart],
        }))
    }

    /// Resolve within a complete, explicitly scoped face selection. Coincident
    /// UVs never select an arbitrary side by traversal order.
    pub fn pick_boundary(
        &self,
        uv: &[[f32; 2]],
        keys: &[u64],
        chosen: &[usize],
        facets: &[Facet],
        pixels: u32,
        query: BoundaryQuery,
    ) -> Result<BoundaryHit, String> {
        use crate::curves::seg_dist2_2d;
        use BoundaryQuery::*;
        if pixels == 0
            || self.rings.last().map(|r| r.end) != Some(uv.len())
            || self.labels.len() != keys.len()
            || chosen.len() != facets.len()
        {
            return Err("invalid UV pick domain".into());
        }
        let edge = matches!(query, Edge(_) | NearestEdge(_));
        let scale = f64::from(pixels);
        let sample = match &query {
            NearestCorner(q) | NearestEdge(q) => {
                if !q.uv.iter().all(|v| v.is_finite())
                    || !q.radius_pixels.is_finite()
                    || q.radius_pixels < 0.
                {
                    return Err("invalid UV pick radius or position".into());
                }
                Some(q)
            }
            _ => None,
        };
        let mut hits = Vec::new();
        for (&i, f) in chosen.iter().zip(facets) {
            let n = f.vertices.len();
            if keys.get(i) != Some(&f.polygon)
                || n != self.rings[i].len()
                || n != f.neighbors.len()
                || n != f.cuts.len()
                || n != f.physical_cuts.len()
                || n != f.sides.len()
            {
                return Err("stale UV pick selection".into());
            }
            let ring = &uv[self.rings[i].clone()];
            for j in 0..n {
                let next = (j + 1) % n;
                let id = f.vertices[j];
                match query {
                    Corner(key) if key != [f.polygon, id] => continue,
                    Edge(key) if key != [f.polygon, id, f.vertices[next]] => continue,
                    _ => {}
                }
                let a = ring[j].map(f64::from);
                let b = ring[next].map(f64::from);
                let distance = if let Some(q) = sample {
                    let p = (q.uv[0], q.uv[1]);
                    let v = (a[0], a[1]);
                    let d = seg_dist2_2d(p, v, if edge { (b[0], b[1]) } else { v }).sqrt() * scale;
                    if !d.is_finite() || d > q.radius_pixels {
                        continue;
                    }
                    d
                } else {
                    0.
                };
                hits.push((distance, i, f, j, next, a, b));
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let &(distance_pixels, i, f, j, next, a, b) =
            hits.first().ok_or("no directed UV target in selection")?;
        if hits
            .get(1)
            .is_some_and(|other| other.0 - distance_pixels <= 1e-8)
        {
            return Err("ambiguous UV pick, restrict to one face or give directed IDs".into());
        }
        let group = &self.groups[self.labels[i]];
        let side = |start: usize, end: usize| {
            let (from, to) = (f.vertices[start], f.vertices[end]);
            BoundarySide {
                edge: [f.polygon, from, to],
                cut: f.cuts[start],
                physical_cut: f.physical_cuts[start],
                opposite_edge: f.neighbors[start].map(|id| [id, to, from]),
                marked_seam: f.sides[start].marked,
                opposite_marked_seam: f.sides[start].opposite_marked,
                opposite_coordinates: f.sides[start]
                    .opposite_coordinates
                    .map(|pair| pair.map(|p| p.map(f64::from))),
            }
        };
        let outgoing = side(j, next);
        Ok(BoundaryHit {
            face_id: f.polygon,
            point_ids: if edge {
                vec![f.vertices[j], f.vertices[next]]
            } else {
                vec![f.vertices[j]]
            },
            coordinates: if edge { vec![a, b] } else { vec![a] },
            local_corners: if edge {
                vec![[i, j], [i, next]]
            } else {
                vec![[i, j]]
            },
            shell_face_ids: group.iter().map(|&id| keys[id]).collect(),
            local_shell_faces: group.clone(),
            distance_pixels,
            outgoing_edge: outgoing.edge,
            outgoing_cut: outgoing.cut,
            marked_seam: outgoing.marked_seam,
            opposite_marked_seam: outgoing.opposite_marked_seam,
            physical_cut: outgoing.physical_cut,
            opposite_face_id: f.neighbors[j],
            opposite_edge: outgoing.opposite_edge,
            opposite_coordinates: outgoing.opposite_coordinates,
            incoming_side: (!edge).then(|| side((j + f.vertices.len() - 1) % f.vertices.len(), j)),
        })
    }
}

/// Only page faces contribute to bounds and density. Check ownership
/// against the full island so a narrow page cannot hide another domain.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DomainSummary {
    role: String,
    slot: u32,
    page_face_ids: Vec<u64>,
    total_faces: usize,
    islands: BTreeSet<usize>,
    shared_islands: BTreeSet<usize>,
    bounds: Rect,
    texels_per_unit: Option<[f64; 2]>,
    /// Stable polygon IDs for the minimum and maximum, in that order.
    texel_face_ids: Option<[u64; 2]>,
    max_anisotropy: Option<f64>,
    max_anisotropy_face_id: Option<u64>,
    invalid_face_ids: Vec<u64>,
}

impl Atlas {
    pub fn domain_summary(
        &self,
        domains: &[(String, u32)],
        keys: &[u64],
        chosen: &[usize],
        facets: &[Facet],
    ) -> Result<Vec<DomainSummary>, String> {
        if domains.len() != self.labels.len()
            || keys.len() != domains.len()
            || chosen.len() != facets.len()
        {
            return Err("missing UV domain assignments".into());
        }
        let mut pages = BTreeMap::new();
        for (&i, face) in chosen.iter().zip(facets) {
            if keys.get(i) != Some(&face.polygon) || domains[i].0.is_empty() {
                return Err("invalid UV domain address".into());
            }
            let key = &domains[i];
            let row = pages.entry(key).or_insert_with(|| DomainSummary {
                role: key.0.clone(),
                slot: key.1,
                page_face_ids: Vec::new(),
                total_faces: 0,
                islands: BTreeSet::new(),
                shared_islands: BTreeSet::new(),
                bounds: EMPTY,
                texels_per_unit: None,
                texel_face_ids: None,
                max_anisotropy: None,
                max_anisotropy_face_id: None,
                invalid_face_ids: Vec::new(),
            });
            row.page_face_ids.push(face.polygon);
            let c = self.labels[i];
            if row.islands.insert(c) && self.groups[c].iter().any(|&p| domains[p] != *key) {
                row.shared_islands.insert(c);
            }
            for axis in 0..2 {
                row.bounds.0[axis] = row.bounds.0[axis].min(face.bounds.0[axis]);
                row.bounds.1[axis] = row.bounds.1[axis].max(face.bounds.1[axis]);
            }
            // Strict comparisons keep the first witness on this page.
            if let Some(ratio) = face.max_anisotropy {
                if row.max_anisotropy.is_none_or(|peak| ratio > peak) {
                    row.max_anisotropy = Some(ratio);
                    row.max_anisotropy_face_id = Some(face.polygon);
                }
            }
            if let Some(rate) = face.local_texels_per_unit {
                let span = row.texels_per_unit.get_or_insert([rate; 2]);
                let ids = row.texel_face_ids.get_or_insert([face.polygon; 2]);
                if rate < span[0] {
                    span[0] = rate;
                    ids[0] = face.polygon;
                }
                if rate > span[1] {
                    span[1] = rate;
                    ids[1] = face.polygon;
                }
            } else {
                row.invalid_face_ids.push(face.polygon);
            }
        }
        for key in domains {
            if let Some(row) = pages.get_mut(key) {
                row.total_faces += 1;
            }
        }
        Ok(pages.into_values().collect())
    }
}

/// Both surface inspection and atlas coverage need a usable mapping in
/// each direction. The inputs are twice the triangle areas.
fn measurable_triangle(uv_cross: f64, surface_area2: f64) -> bool {
    uv_cross.is_finite()
        && surface_area2.is_finite()
        && uv_cross.abs() > 2e-12
        && surface_area2 > 2e-12
}

/// Directed point IDs in the triangulation used for measurement. A diagonal
/// between these points need not be an editable edge of the source polygon.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum TriangleWitness {
    MaxAnisotropy([u64; 3]),
    Degenerate([u64; 3]),
    OppositeWindings([[u64; 3]; 2]),
}

/// One render triangle of an indexed polygon, in mesh traversal order.
/// Vertex IDs refer to the caller's directed ring. Render diagonals are
/// not polygon edges. Folded polygons can have valid samples of both signs.
#[derive(Clone, Copy, Debug)]
pub struct TriangleSample {
    pub polygon: u64,
    pub vertices: [u64; 3],
    pub signed_uv_area: f64,
    pub surface_area: f64,
    /// Absent for an unusable mapping in either direction.
    pub texels_per_unit: Option<f64>,
    /// Ratio of principal stretches, one for a similarity transform.
    pub anisotropy: Option<f64>,
}

struct FacetSide {
    marked: bool,
    opposite_marked: Option<bool>,
    opposite_coordinates: Option<[[f32; 2]; 2]>,
}

/// Local measurements keyed by caller-provided immutable component IDs.
/// Each edge starts at the corresponding vertex and follows polygon winding.
pub struct Facet {
    pub polygon: u64,
    pub vertices: Vec<u64>,
    pub neighbors: Vec<Option<u64>>,
    sides: Vec<FacetSide>,
    pub cuts: Vec<bool>,
    pub physical_cuts: Vec<bool>,
    pub signed_area: f64,
    pub degenerate: bool,
    pub folded: bool,
    pub stretch: Option<f64>,
    /// Worst ratio of principal stretches over the polygon's render triangles.
    pub max_anisotropy: Option<f64>,
    pub triangle_witness: Option<TriangleWitness>,
    pub local_texels_per_unit: Option<f64>,
    pub bounds: Rect,
}

impl Facet {
    fn mapping_error(&self) -> Option<&'static str> {
        if self.degenerate {
            Some("degenerate triangle")
        } else if self.folded {
            Some("folded triangles")
        } else {
            None
        }
    }
}

impl Atlas {
    fn require_mapping(
        &self,
        mesh: &PolyMesh,
        data: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        rings: &[Vec<u64>],
        faces: &[usize],
    ) -> Result<(), String> {
        for face in self.inspect(mesh, data, seams, keys, rings, faces, usize::MAX)? {
            if let Some(reason) = face.mapping_error() {
                return Err(format!(
                    "invalid UV mapping at polygon {}: {reason}",
                    face.polygon
                ));
            }
        }
        Ok(())
    }

    fn validated_sides(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        polygons: &[u64],
        vertices_by_face: &[Vec<u64>],
        chosen: &[usize],
        corner_limit: usize,
    ) -> Result<HashMap<(u64, u64), Side>, String> {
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
        Ok(lookup)
    }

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
        self.inspect_with_samples(mesh, uv, seams, polygons, vertices_by_face, chosen, corner_limit, |_| {})
    }

    /// Inspect the same facets and stream their triangle measurements without
    /// building a second triangulation. Use the facet flags to distinguish
    /// folded or incomplete polygons from valid single-triangle projections.
    ///
    /// ```
    /// use sculta_core::{math::Vec3, uv::layout::Atlas, PolyMesh};
    /// let mut mesh = PolyMesh::new();
    /// for (x, y) in [(0., 0.), (1., 0.), (1., 1.), (0., 1.)] {
    ///     mesh.add_vert(Vec3::new(x, y, 0.));
    /// }
    /// mesh.add_face(vec![0, 1, 2, 3], 0, None);
    /// let uv = [[0., 0.], [1., 0.], [1., 1.], [0., 0.25]];
    /// let atlas = Atlas::analyze(&mesh, &uv, &[false; 4], 512)?;
    /// let mut rates = Vec::new();
    /// let faces = atlas.inspect_with_samples(
    ///     &mesh, &uv, &[false; 4], &[42], &[vec![11, 12, 13, 14]], &[0], 4,
    ///     |sample| {
    ///         assert_eq!(sample.polygon, 42);
    ///         assert!(sample.vertices.iter().all(|v| (11..=14).contains(v)));
    ///         rates.push(sample.texels_per_unit.unwrap());
    ///     },
    /// )?;
    /// rates.sort_by(f64::total_cmp);
    /// assert_eq!(rates, [256., 512.]);
    /// assert_eq!(faces.len(), 1);
    /// # Ok::<(), String>(())
    /// ```
    pub fn inspect_with_samples(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        polygons: &[u64],
        vertices_by_face: &[Vec<u64>],
        chosen: &[usize],
        corner_limit: usize,
        mut emit: impl FnMut(TriangleSample),
    ) -> Result<Vec<Facet>, String> {
        let lookup = self.validated_sides(
            mesh,
            uv,
            seams,
            polygons,
            vertices_by_face,
            chosen,
            corner_limit,
        )?;
        let mut result = Vec::with_capacity(chosen.len());
        for &i in chosen {
            let ring = &mesh.faces[i].verts;
            let start = self.rings[i].start;
            let mut opposite_face_ids = Vec::new();
            let mut sides = Vec::new();
            let mut cuts = Vec::new();
            let mut physical_cuts = Vec::new();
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
                sides.push(FacetSide {
                    marked: seams[start + j],
                    opposite_marked: mate.map(|m| seams[m.from]),
                    opposite_coordinates: mate.map(|m| [uv[m.from], uv[m.to]]),
                });
                cuts.push(lookup[&key].cut(mate, uv, seams));
                physical_cuts.push(lookup[&key].separated(mate, uv));
                enclose(&mut bounds, uv[start + j]);
                coords.push(uv[start + j].map(f64::from));
            }
            let tris = mesh.triangulate_face_corners(i);
            let mut positive = None;
            let mut negative = None;
            let mut collapsed = None;
            let mut worst_triangle = None;
            let mut degenerate = tris.len() != ring.len() - 2;
            let mut surface_area = 0.;
            let mut worst = 1.0_f64;
            for &[a, b, c] in &tris {
                let [p, q, r] = [a, b, c].map(|j| coords[j]);
                let cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
                let triangle = [a, b, c].map(|j| vertices_by_face[i][j]);
                if cross > 0. {
                    positive.get_or_insert(triangle);
                } else if cross < 0. {
                    negative.get_or_insert(triangle);
                }
                let [x, y, z] = [a, b, c].map(|j| mesh.verts[ring[j]]);
                let (e, f) = (y - x, z - x);
                let area2 = e.cross(f).len();
                let sample = TriangleSample {
                    polygon: polygons[i],
                    vertices: triangle,
                    signed_uv_area: cross * 0.5,
                    surface_area: area2 * 0.5,
                    texels_per_unit: None,
                    anisotropy: None,
                };
                if !measurable_triangle(cross, area2) {
                    emit(sample);
                    degenerate = true;
                    collapsed.get_or_insert(triangle);
                    continue;
                }
                // A bent polygon's area vector measures its projection. Use
                // the same surface triangles as the stretch diagnostics.
                surface_area += 0.5 * area2;
                // Gradients rotated in the tangent plane and scaled by twice
                // the triangle area. Divide the largest Gram eigenvalue by
                // the product of singular values to avoid subtractive loss.
                let [u, v] = [0, 1].map(|k| f * (q[k] - p[k]) - e * (r[k] - p[k]));
                let (uu, vv) = (u.len_sq(), v.len_sq());
                let major = 0.5 * (uu + vv + (uu - vv).hypot(2. * u.dot(v)));
                let ratio = major / (cross.abs() * area2);
                let rate = (cross.abs() / area2).sqrt() * f64::from(self.resolution);
                emit(TriangleSample {
                    texels_per_unit: (rate.is_finite() && rate > 0.).then_some(rate),
                    anisotropy: ratio.is_finite().then_some(ratio.max(1.)),
                    ..sample
                });
                // Equal maxima retain the first triangle in mesh traversal order.
                if worst_triangle.is_none() || ratio > worst {
                    worst_triangle = Some(triangle);
                }
                worst = worst.max(ratio);
            }
            let opposed = positive.zip(negative);
            let folded = opposed.is_some();
            let triangle_witness = if degenerate {
                collapsed.map(TriangleWitness::Degenerate)
            } else if let Some((a, b)) = opposed {
                Some(TriangleWitness::OppositeWindings([a, b]))
            } else if worst.is_finite() {
                worst_triangle.map(TriangleWitness::MaxAnisotropy)
            } else {
                None
            };
            let mean_stretch = (!degenerate && !folded)
                .then(|| super::chart_uv_distortion(mesh, ring, &tris, &coords).0);
            let signed_area = polygon_measure(&uv[self.rings[i].clone()], &mut polygon);
            let local_texels_per_unit = mean_stretch
                .map(|_| (signed_area.abs() / surface_area).sqrt() * f64::from(self.resolution))
                .filter(|rate| rate.is_finite() && *rate > 0.);
            result.push(Facet {
                polygon: polygons[i],
                vertices: vertices_by_face[i].clone(),
                neighbors: opposite_face_ids,
                sides,
                cuts,
                physical_cuts,
                signed_area,
                degenerate,
                folded,
                stretch: mean_stretch,
                max_anisotropy: mean_stretch.and(worst.is_finite().then_some(worst)),
                triangle_witness,
                local_texels_per_unit,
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
    /// Two faces on distinct islands, including zero-distance contacts.
    pub gutter_pair: Option<[u64; 2]>,
    pub border_pixels: f64,
    pub border_face_id: u64,
    pub invalid_face_id: Option<u64>,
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

fn reflection(p: &[[f32; 2]], q: &[[f32; 2]]) -> Option<usize> {
    let n = p.len();
    if q.len() != n {
        return None;
    }
    (0..n).find(|&s| (0..n).all(|k| p[k] == q[(s + n - k) % n]))
}

impl Atlas {
    /// Resolve a whole-tile packing margin at this atlas's measured resolution.
    /// This sets the threshold for one inspection, not a preservation claim.
    pub fn coverage_threshold(
        &self,
        pixels: Option<f64>,
        tile_margin: Option<f64>,
    ) -> Result<Option<f64>, String> {
        match (pixels, tile_margin) {
            (None, None) => Ok(None),
            (Some(value), None) if value.is_finite() && value >= 0. => Ok(Some(value)),
            (None, Some(value)) if (0.0..=0.1).contains(&value) => {
                Ok(Some(value * f64::from(self.resolution)))
            }
            _ => Err("specify one valid pixel clearance or tile margin".into()),
        }
    }

    /// Honor reflected pairs only for independent whole faces of the same
    /// nonempty material domain. This does not grant permission to paint.
    pub fn domain_coverage(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        keys: &[u64],
        mirrors: &[[u64; 2]],
        domains: Option<&[(String, u32)]>,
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
            let domains = domains
                .filter(|d| d.len() == keys.len())
                .ok_or("missing polygon domains")?;
            if domains[i] != domains[j]
                || domains[i].0.is_empty()
                || self.groups[self.labels[i]].len() != 1
                || self.groups[self.labels[j]].len() != 1
            {
                return Err(format!("incompatible mirror domains {a}/{b}"));
            }
            let p = &uv[self.rings[i].clone()];
            let q = &uv[self.rings[j].clone()];
            if peers[i].is_some()
                || peers[j].is_some()
                || self.labels[i] == self.labels[j]
                || reflection(p, q).is_none()
            {
                return Err(format!("invalid mirror correspondence {a}/{b}"));
            }
            peers[i] = Some(j);
            peers[j] = Some(i);
        }

        let mut pieces = Vec::new();
        let mut area = 0.;
        let mut invalid_face_id = None;
        let mut border = f64::INFINITY;
        let mut border_face_id = None;
        for (i, range) in self.rings.iter().enumerate() {
            if mesh.faces[i].verts.len() != range.len()
                || mesh.faces[i].verts.iter().any(|&v| v >= mesh.verts.len())
            {
                return Err("coverage mesh changed".into());
            }
            let ring = &uv[range.clone()];
            for &[u, v] in ring {
                let (x, y) = (f64::from(u), f64::from(v));
                let inset = x.min(y).min(1. - x.max(y));
                if inset < border {
                    border = inset;
                    border_face_id = Some(keys[i]);
                }
            }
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
                let [x, y, z] = local.map(|j| mesh.verts[mesh.faces[i].verts[j]]);
                bad |=
                    !measurable_triangle(cross, (y - x).cross(z - x).len()) || cross * winding < 0.;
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
            if bad {
                invalid_face_id.get_or_insert(keys[i]);
            }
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
                            nearest_pair = Some(pair);
                            break 'sweep;
                        }
                    }
                    Contact::Touch if different => {
                        nearest_pair = Some(*first_touch.get_or_insert(pair));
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
        let size = f64::from(pixels);
        let insufficient =
            nearest_pair.filter(|_| nearest > 0. && nearest.sqrt() * size < required);
        if conflict.is_some() {
            first_touch = None;
        }
        Ok(Coverage {
            occupied: (self.in_unit_square() && invalid_face_id.is_none() && conflict.is_none())
                .then_some(area),
            first_conflict: conflict,
            first_touch,
            insufficient,
            gutter_pixels: nearest.is_finite().then(|| size * nearest.sqrt()),
            gutter_pair: nearest_pair,
            border_pixels: size * border,
            border_face_id: border_face_id.ok_or("missing UV border")?,
            invalid_face_id,
            shared: mirrors.len(),
        })
    }
}

#[derive(serde::Deserialize)]
pub enum Axis {
    U,
    V,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Arrangement {
    AlignMin(Axis),
    AlignCenter(Axis),
    AlignMax(Axis),
    Distribute(Axis),
    MatchDensity(u64),
    Straighten,
}

/// Similarity transform about the combined bounds of complete islands.
/// Translation and clearance are in pixels of the final square texture.
pub struct ChartTransform<'a> {
    pub targets: &'a [u64],
    pub point_ids: &'a [Vec<u64>],
    pub arrangement: Option<Arrangement>,
    pub translate: [f64; 2],
    pub degrees: f64,
    pub scale: f64,
    pub clearance: f64,
}

impl Atlas {
    fn chart_selection(&self, keys: &[u64], faces: &[u64]) -> Result<(Vec<usize>, Rect), String> {
        let targets: HashSet<_> = faces.iter().copied().collect();
        if targets.is_empty()
            || targets.len() != faces.len()
            || keys.len() != self.labels.len()
            || keys.iter().copied().collect::<HashSet<_>>().len() != keys.len()
        {
            return Err("invalid chart target set".into());
        }
        let mut active = Vec::new();
        let mut used = 0;
        let mut bounds = EMPTY;
        for (c, group) in self.groups.iter().enumerate() {
            let Some(&inside) = group.iter().find(|&&f| targets.contains(&keys[f])) else {
                continue;
            };
            if let Some(&outside) = group.iter().find(|&&f| !targets.contains(&keys[f])) {
                return Err(format!(
                    "partial chart at polygon {}: polygon {} is outside the selection",
                    keys[inside], keys[outside]
                ));
            }
            used += group.len();
            active.push(c);
            for axis in 0..2 {
                bounds.0[axis] = bounds.0[axis].min(self.boxes[c].0[axis]);
                bounds.1[axis] = bounds.1[axis].max(self.boxes[c].1[axis]);
            }
        }
        if used != targets.len() {
            return Err("unknown chart target".into());
        }
        Ok((active, bounds))
    }

    /// Develop an indexed sheet with a locked first column. Use a single
    /// accumulated distance per station so adjacent free corners stay welded.
    pub fn develop_columns(
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        rows: usize,
        locked: &[bool],
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        let initial = Self::analyze(mesh, uv, seams, 1)?;
        let n = initial.rings.len();
        if rows == 0
            || rows > n / 2
            || n % rows != 0
            || locked.len() != uv.len()
            || seams.contains(&true)
            || initial.groups.len() != 1
            || initial.rings.iter().any(|r| r.len() != 4)
        {
            return Err("select one connected uncut sheet of quads".into());
        }
        let columns = n / rows;
        let stride = rows + 1;
        if mesh.verts.len() != stride * (columns + 1) {
            return Err("unexpected grid point count".into());
        }
        let up = mesh.verts[1] - mesh.verts[0];
        let rise = up.len();
        let height = rise * rows as f64;
        if !height.is_finite() || height <= 0. {
            return Err("invalid sheet height".into());
        }
        let mut stations = vec![0., 1. / columns as f64];
        let mut out = uv.to_vec();
        for (x, faces) in mesh.faces.chunks_exact(rows).enumerate() {
            let base = stride * x;
            let step = mesh.verts[base + stride] - mesh.verts[base];
            let length = step.len();
            if !length.is_finite() || length <= 0. || up.dot(step).abs() > 1e-6 * rise * length {
                return Err(format!("invalid transverse edge in column {x}"));
            }
            if x != 0 {
                stations.push(stations[x] + length / height)
            }
            for (y, face) in faces.iter().enumerate() {
                let id = x * rows + y;
                let first = base + y;
                if face.verts.as_slice() != [first, first + stride, first + stride + 1, first + 1] {
                    return Err(format!("unexpected sheet order at polygon {id}"));
                }
                let span = initial.rings[id].clone();
                for (&v, k) in face.verts.iter().zip(span.clone()) {
                    let column = v / stride;
                    let row = v % stride;
                    let delta = mesh.verts[v] - mesh.verts[v - row] - up * row as f64;
                    let unit = [column as f64 / columns as f64, row as f64 / rows as f64];
                    if delta.len() > height.min(length) * 1e-6
                        || locked[k] != (column < 2)
                        || uv[k]
                            .iter()
                            .zip(unit)
                            .any(|(&a, b)| (f64::from(a) - b).abs() > 1e-7)
                    {
                        return Err(format!(
                            "expected unit sheet and locked first band at corner {k}"
                        ));
                    }
                    if !locked[k] {
                        out[k][0] = stations[column] as f32
                    }
                }
                if x != 0 {
                    let p = &out[span];
                    let ratio = |i: usize, k: usize, scale: f64| {
                        ((f64::from(p[i][k]) - f64::from(p[0][k])) * scale - 1.).abs()
                    };
                    if ratio(1, 0, height / length) > 1e-5 || ratio(3, 1, rows as f64) > 1e-5 {
                        return Err(format!(
                            "stored width or height lost precision at polygon {id}"
                        ));
                    }
                }
            }
        }
        let after = Self::analyze(mesh, &out, seams, 1)?;
        if after.labels != initial.labels {
            return Err("sheet continuity changed".into());
        }
        Ok((out, after))
    }

    /// A complete grid has exactly one counterclockwise face at every cell.
    /// Check the stored corners against a lattice in units of the first quad.
    fn rectangular_cells(
        &self,
        uv: &[[f32; 2]],
        chart: usize,
        face_id: &dyn Fn(usize) -> u64,
    ) -> Result<(), String> {
        let faces = &self.groups[chart];
        let first = &uv[self.rings[faces[0]].clone()];
        let origin = self.boxes[chart].0;
        let spacing = [0, 1].map(|k| {
            first
                .iter()
                .map(|p| (f64::from(p[k]) - f64::from(first[0][k])).abs())
                .fold(0., f64::max)
        });
        let mut occupied = HashSet::new();
        let mut extent = [0usize; 2];
        for &face in faces {
            let error = || {
                format!(
                    "expected a uniform positive grid at polygon {}",
                    face_id(face)
                )
            };
            let mut corners = [[0usize; 2]; 4];
            for (p, cell) in uv[self.rings[face].clone()].iter().zip(&mut corners) {
                for k in 0..2 {
                    let value = (f64::from(p[k]) - origin[k]) / spacing[k];
                    if !value.is_finite()
                        || (value - value.round()).abs() > 1e-4
                        || value.round() > faces.len() as f64
                    {
                        return Err(error());
                    }
                    cell[k] = value.round() as usize;
                    extent[k] = extent[k].max(cell[k]);
                }
            }
            let start = (0..4).min_by_key(|&j| corners[j]).unwrap();
            corners.rotate_left(start);
            let [x, y] = corners[0];
            if corners != [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]]
                || !occupied.insert((x, y))
            {
                return Err(error());
            }
        }
        if extent[0].checked_mul(extent[1]) != Some(faces.len()) {
            return Err(format!(
                "incomplete rectangular grid at polygon {}",
                face_id(faces[0])
            ));
        }
        Ok(())
    }

    /// Rotate each touched grid around its own center, keeping the nearest
    /// cardinal orientation. Diagonal ties require an explicit rotation.
    pub fn straighten(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        pixels: u32,
        selection: &[usize],
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        self.straighten_by_face(mesh, uv, seams, pixels, selection, &|i| i as u64)
    }

    fn straighten_by_face(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        pixels: u32,
        selection: &[usize],
        face_id: &dyn Fn(usize) -> u64,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        use crate::math::Vec3;
        if selection.is_empty() || self.rings.last().map(|r| r.end) != Some(uv.len()) {
            return Err("select a rectangular UV grid".into());
        }
        let active = self.selection_mask(selection, false)?;
        let mut out = uv.to_vec();
        for (c, group) in self.groups.iter().enumerate().filter(|(i, _)| active[*i]) {
            if let Some(face) = group.iter().find(|&&i| self.rings[i].len() != 4) {
                return Err(format!("expected a quad at polygon {}", face_id(*face)));
            }
            let point = |p: [f32; 2]| Vec3::new(f64::from(p[0]), f64::from(p[1]), 0.);
            let first = self.rings[group[0]].start;
            let edge = point(uv[first + 1]) - point(uv[first]);
            if (edge.x.abs() - edge.y.abs()).abs() <= 1e-5 * edge.len() {
                return Err(format!(
                    "ambiguous grid direction at polygon {}",
                    face_id(group[0])
                ));
            }
            let quarter = std::f64::consts::FRAC_PI_2;
            let angle = edge.y.atan2(edge.x);
            let turn = quarter * (angle / quarter).round() - angle;
            let (lo, hi) = self.boxes[c];
            let pivot = Vec3::new(lo[0] + hi[0], lo[1] + hi[1], 0.) * 0.5;
            if turn != 0. {
                for &face in group {
                    for p in &mut out[self.rings[face].clone()] {
                        let aligned = pivot + (point(*p) - pivot).rotate_z(turn);
                        *p = [aligned.x as f32, aligned.y as f32];
                    }
                }
            }
        }
        let after = Self::analyze(mesh, &out, seams, pixels)?;
        if after.labels != self.labels {
            return Err("grid connectivity changed".into());
        }
        for (c, enabled) in active.into_iter().enumerate() {
            if enabled {
                after.rectangular_cells(&out, c, face_id)?;
                if (self.area[c] - after.area[c]).abs() > self.area[c] * 1e-5 {
                    return Err(format!(
                        "grid area changed at polygon {}",
                        self.groups[c][0]
                    ));
                }
            }
        }
        Ok((out, after))
    }

    pub fn transformed(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        pixels: u32,
        edit: ChartTransform<'_>,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        self.transform_stack(mesh, uv, seams, keys, pixels, edit, MirrorStack::default())
    }

    pub fn transform_stack(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        pixels: u32,
        edit: ChartTransform<'_>,
        stack: MirrorStack<'_>,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        let ids = edit.point_ids;
        let (out, after) = self.move_charts(mesh, uv, seams, keys, pixels, edit, stack)?;
        verify_placement(mesh, uv, &out, keys, ids, None)?;
        Ok((out, after))
    }

    fn move_charts(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        pixels: u32,
        edit: ChartTransform<'_>,
        stack: MirrorStack<'_>,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        use crate::math::Vec3;
        if !edit.scale.is_finite()
            || edit.scale <= 0.
            || !edit.degrees.is_finite()
            || !edit.translate.iter().all(|v| v.is_finite())
            || pixels == 0
            || self.rings.last().map(|r| r.end) != Some(uv.len())
        {
            return Err("invalid chart transform or target".into());
        }
        let (mut active, bounds) = self.chart_selection(keys, edit.targets)?;
        if !stack.pairs.is_empty() {
            if edit.arrangement.is_some() {
                return Err("mirrored charts require one common transform".into());
            }
            self.selected_mirrors(mesh, uv, keys, &active, stack, pixels, edit.clearance)?;
        }
        let center = Vec3::new(
            (bounds.0[0] + bounds.1[0]) * 0.5,
            (bounds.0[1] + bounds.1[1]) * 0.5,
            0.,
        );
        let offset = Vec3::new(edit.translate[0], edit.translate[1], 0.) / f64::from(pixels);
        let mut moves = vec![(center, offset, edit.scale); self.groups.len()];
        if let Some(mode) = edit.arrangement {
            if edit.translate != [0., 0.] || edit.degrees != 0. || edit.scale != 1. {
                return Err("arrangement requires an identity transform".into());
            }
            use Arrangement::*;
            match mode {
                Straighten => {
                    let faces: Vec<_> = active
                        .iter()
                        .flat_map(|&c| self.groups[c].iter().copied())
                        .collect();
                    let (out, after) =
                        self.straighten_by_face(mesh, uv, seams, pixels, &faces, &|i| keys[i])?;
                    if cut_signature(uv, seams, keys, edit.point_ids)?
                        != cut_signature(&out, seams, keys, edit.point_ids)?
                    {
                        return Err("straightening changed a cut".into());
                    }
                    after.validate_edit(mesh, &out, keys, pixels, edit.clearance, &[], None)?;
                    return Ok((out, after));
                }
                MatchDensity(key) => {
                    let reference = keys
                        .iter()
                        .position(|&id| id == key)
                        .ok_or("missing reference polygon")?;
                    let density = self.texels_per_unit[reference];
                    for &c in &active {
                        let scale = density / self.texels_per_unit[self.groups[c][0]];
                        if !scale.is_finite() || scale <= 0. {
                            return Err("invalid density ratio".into());
                        }
                        let (lo, hi) = self.boxes[c];
                        moves[c].0 = Vec3::new((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, 0.);
                        moves[c].2 = scale;
                    }
                }
                AlignMin(ref a) | AlignCenter(ref a) | AlignMax(ref a) | Distribute(ref a) => {
                    let axis = usize::from(matches!(a, Axis::V));
                    let distribute = matches!(mode, Distribute(_));
                    if active.len() < if distribute { 3 } else { 2 } {
                        return Err("too few islands for arrangement".into());
                    }
                    let width = |c: usize| self.boxes[c].1[axis] - self.boxes[c].0[axis];
                    let span = bounds.1[axis] - bounds.0[axis];
                    let mut cursor = bounds.0[axis];
                    let mut gap = 0.;
                    if distribute {
                        active.sort_by(|&i, &j| {
                            self.boxes[i].0[axis].total_cmp(&self.boxes[j].0[axis])
                        });
                        gap = (span - active.iter().map(|&c| width(c)).sum::<f64>())
                            / (active.len() - 1) as f64;
                        if gap < 0. {
                            return Err("not enough span for non-overlapping islands".into());
                        }
                    }
                    for &c in &active {
                        let target = match mode {
                            AlignCenter(_) => cursor + (span - width(c)) * 0.5,
                            AlignMax(_) => bounds.1[axis] - width(c),
                            _ => cursor,
                        };
                        let d = target - self.boxes[c].0[axis];
                        if axis == 0 {
                            moves[c].1.x = d;
                        } else {
                            moves[c].1.y = d;
                        }
                        if distribute {
                            cursor += width(c) + gap;
                        }
                    }
                }
            }
        }
        let mut out = uv.to_vec();
        let angle = (edit.degrees % 360.).to_radians();
        for &c in &active {
            let (center, offset, scale) = moves[c];
            if angle == 0. && scale == 1. && offset.x == 0. && offset.y == 0. {
                continue;
            }
            for &i in &self.groups[c] {
                for p in &mut out[self.rings[i].clone()] {
                    let [u, v] = p.map(f64::from);
                    let local = Vec3::new(u, v, 0.) - center;
                    let moved = center + local.rotate_z(angle) * scale + offset;
                    *p = [moved.x as f32, moved.y as f32];
                }
            }
        }
        let after = Self::analyze(mesh, &out, seams, pixels)?;
        if after.labels != self.labels
            || cut_signature(uv, seams, keys, edit.point_ids)?
                != cut_signature(&out, seams, keys, edit.point_ids)?
        {
            return Err("chart connectivity changed".into());
        }
        for c in active {
            let expected = self.area[c] * moves[c].2.powi(2);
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
        after.validate_edit(
            mesh,
            &out,
            keys,
            pixels,
            edit.clearance,
            stack.pairs,
            stack.domains,
        )?;
        Ok((out, after))
    }

    fn validate_edit(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        keys: &[u64],
        pixels: u32,
        clearance: f64,
        mirrors: &[[u64; 2]],
        domains: Option<&[(String, u32)]>,
    ) -> Result<Coverage, String> {
        self.validate_spacing(
            mesh, uv, keys, pixels, clearance, clearance, mirrors, domains,
        )
    }

    fn validate_spacing(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        keys: &[u64],
        pixels: u32,
        margin: f64,
        clearance: f64,
        mirrors: &[[u64; 2]],
        domains: Option<&[(String, u32)]>,
    ) -> Result<Coverage, String> {
        let check = self.domain_coverage(mesh, uv, keys, mirrors, domains, pixels, clearance)?;
        if let Some(pair) = check.first_conflict {
            return Err(format!("UV overlap at polygons {pair:?}"));
        }
        if check.border_pixels < margin {
            return Err(format!(
                "tile clearance {} px at polygon {}, required {margin} px",
                check.border_pixels, check.border_face_id
            ));
        }
        if let Some(gap) = check.gutter_pixels {
            if gap < clearance {
                let pair = check.gutter_pair.ok_or("missing chart clearance witness")?;
                return Err(format!(
                    "insufficient chart clearance at {pair:?}: {gap} px, required {clearance} px"
                ));
            }
        }
        if let Some(id) = check.invalid_face_id {
            return Err(format!("invalid transformed footprint at polygon {id}"));
        }
        if check.occupied.is_none() {
            return Err("invalid transformed footprint".into());
        }
        Ok(check)
    }
}

struct Side {
    owner: u64,
    from: usize,
    to: usize,
}

impl Side {
    fn separated(&self, opposite: Option<&Self>, uv: &[[f32; 2]]) -> bool {
        opposite.is_none_or(|other| uv[self.from] != uv[other.to] || uv[self.to] != uv[other.from])
    }

    fn cut(&self, opposite: Option<&Self>, uv: &[[f32; 2]], seams: &[bool]) -> bool {
        seams[self.from]
            || opposite.is_some_and(|other| seams[other.from])
            || self.separated(opposite, uv)
    }
}

/// Temporary connectivity for indexed operands, never a saved corner address.
fn indexed_rings(mesh: &PolyMesh) -> Vec<Vec<u64>> {
    mesh.faces
        .iter()
        .map(|face| face.verts.iter().map(|&v| v as u64).collect())
        .collect()
}

/// Indexed operands use ordered mesh indices as the local address space.
fn verify_indexed_borders(
    mesh: &PolyMesh,
    before: &[[f32; 2]],
    after: &[[f32; 2]],
) -> Result<(), String> {
    let keys: Vec<_> = (0..mesh.faces.len() as u64).collect();
    let rings = indexed_rings(mesh);
    verify_placement(mesh, before, after, &keys, &rings, None)
}

/// Absolute island area can survive a reversal when a thin triangle is
/// translated into a coarser f32 interval. Compare each stored triangle
/// against its own winding, including intentionally mirrored charts.
fn verify_placement(
    mesh: &PolyMesh,
    before: &[[f32; 2]],
    after: &[[f32; 2]],
    keys: &[u64],
    ids: &[Vec<u64>],
    change: Option<([u64; 3], bool)>,
) -> Result<(), String> {
    verify_physical_change(before, after, keys, ids, change)?;
    if ids.len() != mesh.faces.len()
        || ids
            .iter()
            .zip(&mesh.faces)
            .any(|(r, f)| r.len() != f.verts.len())
    {
        return Err("UV winding requires matching corner loops".into());
    }
    let mut start = 0;
    for (i, ring) in ids.iter().enumerate() {
        let end = start + ring.len();
        if before[start..end] != after[start..end] {
            for tri in mesh.triangulate_face_corners(i) {
                let winding = |uv: &[[f32; 2]]| {
                    let [a, b, c] = tri.map(|j| {
                        let [u, v] = uv[start + j];
                        (f64::from(u), f64::from(v))
                    });
                    crate::curves::cross2d(a, b, c)
                };
                let old = winding(before);
                let new = winding(after);
                // Rounding can also give a collapsed source triangle a sign.
                // Moving a chart must not implicitly repair its mapping.
                let [x, y, z] = tri.map(|j| mesh.verts[mesh.faces[i].verts[j]]);
                let area2 = (y - x).cross(z - x).len();
                if !measurable_triangle(old, area2) || !measurable_triangle(new, area2) {
                    return Err(format!(
                        "degenerate UV placement at polygon {} points {:?}",
                        keys[i],
                        tri.map(|j| ring[j])
                    ));
                }
                if old * new <= 0. {
                    return Err(format!(
                        "UV winding lost at polygon {} points {:?}",
                        keys[i],
                        tri.map(|j| ring[j])
                    ));
                }
            }
        }
        start = end;
    }
    Ok(())
}

/// A marked but coincident border is already a chart boundary. Only an
/// explicit border operation may change its physical continuity.
fn verify_physical_change(
    before: &[[f32; 2]],
    after: &[[f32; 2]],
    keys: &[u64],
    ids: &[Vec<u64>],
    change: Option<([u64; 3], bool)>,
) -> Result<(), String> {
    if before.len() != after.len() {
        return Err("corner stream length changed".into());
    }
    let sides = directed_sides(keys, ids, before.len())?;
    let mut changed = 0;
    let mut unexpected = None;
    for (&(a, b), side) in &sides {
        let mate = sides.get(&(b, a));
        let old = side.separated(mate, before);
        let new = side.separated(mate, after);
        if old == new {
            continue;
        }
        let address = [side.owner, a, b];
        if change.is_some_and(|(key, separate)| {
            separate == new && (address == key || mate.is_some_and(|m| [m.owner, b, a] == key))
        }) {
            changed += 1;
        } else {
            unexpected = Some(address.min(unexpected.unwrap_or(address)));
        }
    }
    if let Some(address) = unexpected {
        return Err(format!(
            "unexpected physical UV split or weld at {address:?}"
        ));
    }
    if change.is_some() && changed != 2 {
        return Err("expected exactly one physical border change".into());
    }
    Ok(())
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

/// Add crease cuts to both incident corners. Angles compare strictly at
/// storage precision. A boundary edge has no dihedral and retains its flag.
pub fn mark_dihedral(
    mesh: &PolyMesh,
    existing: &[bool],
    radians: f64,
) -> Result<Vec<bool>, String> {
    use crate::mesh::edge_key;
    if !(0.0..=std::f64::consts::PI).contains(&radians) {
        return Err("seam threshold must be between zero and pi radians".into());
    }
    let count: usize = mesh.faces.iter().map(|f| f.verts.len()).sum();
    if count != existing.len()
        || mesh
            .faces
            .iter()
            .any(|f| f.verts.len() < 3 || f.verts.iter().any(|&v| v >= mesh.verts.len()))
    {
        return Err("invalid dihedral corner domain".into());
    }
    let mut selected = HashSet::new();
    for (edge, uses) in mesh.build_adjacency().edge_faces {
        if let &[left, right] = uses.as_slice() {
            let angle = mesh.dihedral_angle(left, right) as f32;
            if !angle.is_finite() {
                return Err(format!("invalid dihedral at edge {edge:?}"));
            }
            if angle > radians as f32 {
                selected.insert(edge);
            }
        }
    }
    let edges = mesh.faces.iter().flat_map(|f| {
        f.verts
            .iter()
            .zip(f.verts.iter().cycle().skip(1))
            .map(|(&a, &b)| edge_key(a, b))
    });
    Ok(edges
        .zip(existing)
        .map(|(edge, &old)| old || selected.contains(&edge))
        .collect())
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

pub enum BorderAction {
    Sew,
    Separate([f64; 2]),
}

/// Edit a boundary and its reversed mate. Only the complete moving chart
/// can change. Marked edges must be explicitly released before sewing.
pub struct BorderEdit<'a> {
    pub action: BorderAction,
    pub fixed: [u64; 3],
    pub moving: &'a [u64],
    pub clearance: f64,
}

impl Atlas {
    pub fn edit_border(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        ids: &[Vec<u64>],
        pixels: u32,
        join: BorderEdit<'_>,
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
        if allowed.len() != join.moving.len()
            || allowed.len() != self.groups[moving].len()
            || self.groups[moving]
                .iter()
                .any(|&i| !allowed.contains(&keys[i]))
        {
            return Err("select only the complete moving UV island".into());
        }
        if fixed == moving {
            return Err(format!(
                "fixed edge {:?} and moving edge {:?} belong to the same UV island",
                join.fixed,
                [other, b, a]
            ));
        }
        let edge = |i: usize, v: usize| {
            let r = &self.rings[i];
            (r.start + v, r.start + (v + 1) % r.len())
        };
        let (to_a, to_b) = edge(fi, j);
        let (from_b, from_a) = edge(mi, k);
        let seam_state = || {
            let flag = |marked| if marked { "marked" } else { "unmarked" };
            format!(
                "fixed {:?} {}, moving {:?} {}",
                join.fixed,
                flag(seams[to_a]),
                [other, b, a],
                flag(seams[from_b])
            )
        };
        if let BorderAction::Separate(translate) = join.action {
            if !seams[to_a] || !seams[from_b] {
                return Err(format!("cut requires both seam marks ({})", seam_state()));
            }
            if uv[to_a] != uv[from_a] || uv[to_b] != uv[from_b] {
                return Err(format!("UVs are already split ({})", seam_state()));
            }
            if join.clearance <= 0. {
                return Err("separating charts requires positive clearance".into());
            }
            let (out, after) = self.move_charts(
                mesh,
                uv,
                seams,
                keys,
                pixels,
                ChartTransform {
                    targets: join.moving,
                    point_ids: ids,
                    arrangement: None,
                    translate,
                    degrees: 0.,
                    scale: 1.,
                    clearance: join.clearance,
                },
                MirrorStack::default(),
            )?;
            verify_placement(mesh, uv, &out, keys, ids, Some((join.fixed, true)))?;
            return Ok((out, after));
        }
        if seams[to_a] || seams[from_b] {
            return Err(format!("clear the explicit seam first ({})", seam_state()));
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
        verify_placement(mesh, uv, &out, keys, ids, Some((join.fixed, false)))?;
        after.validate_edit(mesh, &out, keys, pixels, join.clearance, &[], None)?;
        Ok((out, after))
    }
}

/// A local edit fixes two existing UV addresses to remove the free
/// translation, rotation and uniform scale of an island parameterization.
pub struct Unfold<'a> {
    pub targets: &'a [u64],
    pub anchors: [[u64; 2]; 2],
    pub relax: bool,
    pub clearance: f64,
}

struct ShellDomain {
    indices: Vec<usize>,
    domain: PolyMesh,
    original: Vec<[f32; 2]>,
    // Directed address -> (original corner slot, local uncut fan).
    addresses: HashMap<[u64; 2], (usize, usize)>,
}

impl ShellDomain {
    fn anchors(&self, pins: [[u64; 2]; 2]) -> Result<[(usize, usize); 2], String> {
        let locate = |key| {
            self.addresses
                .get(&key)
                .copied()
                .ok_or_else(|| format!("anchor {key:?} is not a selected polygon corner"))
        };
        let pair = [locate(pins[0])?, locate(pins[1])?];
        if self.original[pair[0].1] == self.original[pair[1].1] {
            return Err(format!(
                "select two distinct pin positions: {pins:?} coincide"
            ));
        }
        Ok(pair)
    }

    fn triangles(&self) -> (Vec<[usize; 3]>, f64) {
        let mut tris = Vec::new();
        let mut surface = 0.;
        for (i, face) in self.domain.faces.iter().enumerate() {
            surface += self.domain.face_area(i);
            for tri in self.domain.triangulate_face_corners(i) {
                tris.push(tri.map(|j| face.verts[j]));
            }
        }
        (tris, surface)
    }
}

#[derive(Clone, Copy)]
pub enum FanBoundary {
    /// Compare UV endpoints only. For inspecting physical continuity.
    Physical,
    /// Also stop at a seam declared on either bank.
    IncludeSeams,
}

fn uncut_fans(
    uv: &[[f32; 2]],
    seams: &[bool],
    sides: &HashMap<(u64, u64), Side>,
    target: &HashSet<u64>,
    policy: FanBoundary,
) -> Result<Vec<u32>, String> {
    // A chart can loop back to the same mesh point across a slit.
    // Join only corners linked by an uncut fan, never by position.
    use crate::invariants::dsu_union;
    let count = u32::try_from(uv.len()).map_err(|_| "too many solve corners")?;
    let mut parent: Vec<_> = (0..count).collect();
    for (&(a, b), side) in sides {
        let Some(mate) = sides.get(&(b, a)) else {
            continue;
        };
        if a >= b || !target.contains(&side.owner) || !target.contains(&mate.owner) {
            continue;
        }
        let split = match policy {
            FanBoundary::Physical => side.separated(Some(mate), uv),
            FanBoundary::IncludeSeams => side.cut(Some(mate), uv, seams),
        };
        if !split {
            dsu_union(&mut parent, side.from as u32, mate.to as u32);
            dsu_union(&mut parent, side.to as u32, mate.from as u32);
        }
    }
    Ok(parent)
}

impl Atlas {
    /// Read directed [polygon, point, successor] classes in authored order.
    /// The caller supplies authorized owners for this exact mesh and UV revision.
    /// Neither a common fan nor a common coordinate grants access across an edge.
    pub fn corner_fans(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        rings: &[Vec<u64>],
        owners: &[u64],
        policy: FanBoundary,
    ) -> Result<Vec<Vec<[u64; 3]>>, String> {
        use crate::invariants::dsu_find;
        let scope: HashSet<_> = owners.iter().copied().collect();
        if scope.is_empty()
            || scope.len() != owners.len()
            || uv.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("invalid UV fan input".into());
        }
        let sides = self
            .validated_sides(mesh, uv, seams, keys, rings, &[], 0)
            .map_err(|_| "invalid directed UV domain")?;
        if keys.iter().filter(|key| scope.contains(*key)).count() != scope.len() {
            return Err("invalid UV fan scope".into());
        }
        let mut parent = uncut_fans(uv, seams, &sides, &scope, policy)?;
        let mut classes = Vec::<Vec<[u64; 3]>>::new();
        let mut slots = HashMap::new();
        for (i, &owner) in keys.iter().enumerate() {
            if !scope.contains(&owner) {
                continue;
            }
            let ring = &rings[i];
            for (j, &point) in ring.iter().enumerate() {
                let root = dsu_find(&mut parent, (self.rings[i].start + j) as u32);
                let slot = *slots.entry(root).or_insert_with(|| {
                    classes.push(Vec::new());
                    classes.len() - 1
                });
                classes[slot].push([owner, point, ring[(j + 1) % ring.len()]]);
            }
        }
        Ok(classes)
    }

    fn shell_domain(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        ids: &[Vec<u64>],
        targets: &[u64],
    ) -> Result<ShellDomain, String> {
        let (charts, _) = self.chart_selection(keys, targets)?;
        let mut selected = charts.iter().map(|&c| &self.groups[c]);
        let first = selected.next().ok_or("select one UV island")?;
        if let Some(other) = selected.next() {
            return Err(format!(
                "select exactly one complete UV island: polygons {} and {} are separate",
                keys[first[0]], keys[other[0]]
            ));
        }
        // The solver takes mesh order, not the connectivity traversal order.
        let mut indices = first.clone();
        indices.sort_unstable();
        use crate::invariants::dsu_find;
        let sides = self.validated_sides(mesh, uv, seams, keys, ids, &indices, usize::MAX)?;
        let target: HashSet<_> = targets.iter().copied().collect();
        let mut parent = uncut_fans(uv, seams, &sides, &target, FanBoundary::IncludeSeams)?;
        let mut domain = PolyMesh::new();
        let mut original = Vec::new();
        let mut vertices = HashMap::new();
        let mut addresses = HashMap::new();
        for &i in &indices {
            let mut ring = Vec::new();
            for (j, &v) in mesh.faces[i].verts.iter().enumerate() {
                let k = self.rings[i].start + j;
                let root = dsu_find(&mut parent, k as u32);
                ring.push(*vertices.entry(root).or_insert_with(|| {
                    original.push(uv[k]);
                    domain.add_vert(mesh.verts[v])
                }));
                if addresses
                    .insert([keys[i], ids[i][j]], (k, ring[j]))
                    .is_some()
                {
                    return Err(format!("ambiguous UV corner on polygon {}", keys[i]));
                }
            }
            domain.add_face(ring, 0, None);
        }
        Ok(ShellDomain {
            indices,
            domain,
            original,
            addresses,
        })
    }

    /// Resolve directed addresses against one complete island.
    pub fn pin_positions(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        ids: &[Vec<u64>],
        targets: &[u64],
        anchors: [[u64; 2]; 2],
    ) -> Result<[[f32; 2]; 2], String> {
        let selected = self.shell_domain(mesh, uv, seams, keys, ids, targets)?;
        Ok(selected.anchors(anchors)?.map(|(k, _)| uv[k]))
    }

    /// Improve an existing chart in place. Never replace its parameterization
    /// with a fresh unwrap. A fold-safe ARAP step alone is not an improvement.
    pub fn optimize(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        ids: &[Vec<u64>],
        pixels: u32,
        targets: &[u64],
        pins: Option<[[u64; 2]; 2]>,
        clearance: f64,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        let shell = self.shell_domain(mesh, uv, seams, keys, ids, targets)?;
        let anchors = pins.map(|pair| shell.anchors(pair)).transpose()?;
        let indices = &shell.indices;
        for face in self.inspect(mesh, uv, seams, keys, ids, indices, usize::MAX)? {
            if face.signed_area <= 0. || face.folded || face.degenerate {
                return Err(format!("cannot optimize invalid polygon {}", face.polygon));
            }
        }
        let (tris, surface) = shell.triangles();
        if tris.is_empty() || tris.len() > 8000 || !surface.is_finite() || surface <= 1e-12 {
            return Err("select a measurable UV shell of at most 8000 triangles".into());
        }
        let vertices: Vec<_> = (0..shell.original.len()).collect();
        let score = |points: &[[f64; 2]]| {
            super::chart_uv_distortion(&shell.domain, &vertices, &tris, points)
        };
        let original: Vec<_> = shell.original.iter().map(|p| p.map(f64::from)).collect();
        let (stretch, cv) = score(&original);
        let unchanged = || {
            Self::checked_solution(
                mesh,
                uv,
                seams,
                keys,
                ids,
                pixels,
                indices,
                clearance,
                uv.to_vec(),
            )
        };
        if cv <= 0.08 && stretch <= 1.004 {
            return unchanged();
        }
        let mut solved = original.clone();
        if !super::relax_chart_arap(&shell.domain, &vertices, &tris, &mut solved, surface, 5) {
            return Err("no fold-safe optimization step on this UV shell".into());
        }
        // ARAP normalizes to model area. Restore the UV placement with a
        // positive similarity, using the directed pair when it is present.
        use crate::math::Vec3;
        let point = |[x, y]: [f64; 2]| Vec3::new(x, y, 0.);
        let (origin, target, angle, scale) = if let Some([(_, a), (_, b)]) = anchors {
            let axis = point(original[b]) - point(original[a]);
            let base = point(solved[b]) - point(solved[a]);
            if base.len() == 0. {
                return Err("optimization collapsed the pinned axis".into());
            }
            (
                point(solved[a]),
                point(original[a]),
                base.cross(axis).z.atan2(base.dot(axis)),
                axis.len() / base.len(),
            )
        } else {
            let center = |p: &[[f64; 2]]| {
                p.iter()
                    .fold(Vec3::new(0., 0., 0.), |sum, &v| sum + point(v))
                    * (1. / p.len() as f64)
            };
            let (origin, target) = (center(&solved), center(&original));
            let (mut dot, mut cross) = (0., 0.);
            for (&p, &q) in solved.iter().zip(&original) {
                let (x, y) = (point(p) - origin, point(q) - target);
                dot += x.dot(y);
                cross += x.cross(y).z;
            }
            let area = |p: &[[f64; 2]]| {
                tris.iter()
                    .map(|&[a, b, c]| {
                        (point(p[b]) - point(p[a]))
                            .cross(point(p[c]) - point(p[a]))
                            .z
                            .abs()
                    })
                    .sum::<f64>()
            };
            if dot == 0. && cross == 0. {
                return Err("ambiguous UV orientation after optimization".into());
            }
            (
                origin,
                target,
                cross.atan2(dot),
                (area(&original) / area(&solved)).sqrt(),
            )
        };
        if !scale.is_finite() || scale <= 0. || !angle.is_finite() {
            return Err("invalid UV scale or orientation after optimization".into());
        }
        let mut final_uv: Vec<_> = solved
            .iter()
            .map(|&v| {
                let p = target + (point(v) - origin).rotate_z(angle) * scale;
                [p.x as f32, p.y as f32]
            })
            .collect();
        if let Some(pair) = anchors {
            for (slot, fan) in pair {
                final_uv[fan] = uv[slot];
            }
        }
        let mut result = uv.to_vec();
        for (&i, face) in indices.iter().zip(&shell.domain.faces) {
            for (k, &v) in self.rings[i].clone().zip(&face.verts) {
                result[k] = final_uv[v];
            }
        }
        let checked = Self::checked_solution(
            mesh, uv, seams, keys, ids, pixels, indices, clearance, result,
        )?;
        // Score the stored result. On a uniformly scaled quad, rounding each
        // corner to f32 can make equal triangle densities slightly different.
        // Only classify this as roundoff if the unquantized solve is uniform
        // too. The upstream CV uses sqrt(E[x²] - E[x]²), hence sqrt(epsilon)
        // at zero variance. Never credit this noise as a density improvement.
        let stored: Vec<_> = final_uv.iter().map(|p| p.map(f64::from)).collect();
        let (new_stretch, new_cv) = score(&stored);
        let resolution = f64::from(f32::EPSILON);
        let density_preserved = new_cv <= cv
            || (new_cv <= resolution && score(&solved).1 <= 2. * f64::EPSILON.sqrt());
        if (cv > resolution && new_cv < cv * 0.95 && new_stretch <= stretch + 0.004)
            || (new_stretch < stretch - 0.004 && density_preserved)
        {
            Ok(checked)
        } else {
            unchanged()
        }
    }

    pub fn unfold(
        &self,
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        ids: &[Vec<u64>],
        pixels: u32,
        edit: Unfold<'_>,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        use crate::math::Vec3;
        let shell = self.shell_domain(mesh, uv, seams, keys, ids, edit.targets)?;
        let [(a, _), (b, _)] = shell.anchors(edit.anchors)?;
        let ShellDomain {
            indices,
            domain,
            original,
            ..
        } = &shell;
        let mut solved = vec![[0.; 2]; uv.len()];
        if edit.relax {
            let verts: Vec<_> = (0..domain.verts.len()).collect();
            let (tris, surface) = shell.triangles();
            let mut values: Vec<_> = original.iter().map(|uv| uv.map(f64::from)).collect();
            if !super::relax_chart_arap(domain, &verts, &tris, &mut values, surface, 5) {
                return Err(format!(
                    "no fold-safe relaxation step for pins {:?}",
                    edit.anchors
                ));
            }
            for (&i, face) in indices.iter().zip(&domain.faces) {
                for (j, &v) in face.verts.iter().enumerate() {
                    solved[self.rings[i].start + j] = values[v];
                }
            }
        } else {
            let faces: Vec<_> = (0..indices.len()).collect();
            let result = super::solve_chart_lscm(domain, &super::UvMeshPrep::new(domain), &faces);
            if result.bad_tris != 0 {
                return Err(format!(
                    "unfold produced {} inverted or collapsed triangles for pins {:?}",
                    result.bad_tris, edit.anchors
                ));
            }
            for (&i, local) in result.faces.iter().zip(&result.face_local_verts) {
                for (j, &v) in local.iter().enumerate() {
                    solved[self.rings[indices[i]].start + j] = result.uvs[v];
                }
            }
        }
        let point = |[x, y]: [f64; 2]| Vec3::new(x, y, 0.);
        let first = point(uv[a].map(f64::from));
        let axis = point(uv[b].map(f64::from)) - first;
        let origin = point(solved[a]);
        let base = point(solved[b]) - origin;
        if axis.len() == 0. || base.len() == 0. {
            return Err(format!("coincident solved anchors {:?}", edit.anchors));
        }
        let angle = base.cross(axis).z.atan2(base.dot(axis));
        let ratio = axis.len() / base.len();
        let mut result = uv.to_vec();
        for &i in indices {
            for k in self.rings[i].clone() {
                let p = first + (point(solved[k]) - origin).rotate_z(angle) * ratio;
                result[k] = if solved[k] == solved[a] {
                    uv[a]
                } else if solved[k] == solved[b] {
                    uv[b]
                } else {
                    [p.x as f32, p.y as f32]
                };
            }
        }
        Self::checked_solution(
            mesh,
            uv,
            seams,
            keys,
            ids,
            pixels,
            indices,
            edit.clearance,
            result,
        )
    }

    fn checked_solution(
        mesh: &PolyMesh,
        uv: &[[f32; 2]],
        seams: &[bool],
        keys: &[u64],
        ids: &[Vec<u64>],
        pixels: u32,
        indices: &[usize],
        clearance: f64,
        result: Vec<[f32; 2]>,
    ) -> Result<(Vec<[f32; 2]>, Self), String> {
        let after = Self::analyze(mesh, &result, seams, pixels)?;
        if cut_signature(uv, seams, keys, ids)? != cut_signature(&result, seams, keys, ids)? {
            return Err("UV solve changed the directed cuts".into());
        }
        for f in after.inspect(mesh, &result, seams, keys, ids, indices, usize::MAX)? {
            if f.signed_area <= 0. || f.folded || f.degenerate {
                return Err(format!("invalid UV solution on polygon {}", f.polygon));
            }
        }
        verify_physical_change(uv, &result, keys, ids, None)?;
        after.validate_edit(mesh, &result, keys, pixels, clearance, &[], None)?;
        Ok((result, after))
    }
}

/// Develop a path of quadrilaterals by measuring each station in the
/// frame of the incoming edge. The two rails need not have equal length.
fn flatten_ribbon(
    mesh: &mut PolyMesh,
    faces: &[usize],
    adjacency: &crate::mesh::EdgeAdjacency,
    face_id: &dyn Fn(usize) -> u64,
) -> Result<(), String> {
    use crate::{math::Vec3, mesh::edge_key};
    let mut links = HashMap::new();
    let mut ends = Vec::new();
    for &f in faces {
        let ring = &mesh.faces[f].verts;
        if ring.len() != 4 {
            return Err(format!("non-quad ribbon polygon {}", face_id(f)));
        }
        let mut incident = Vec::new();
        for (k, &a) in ring.iter().enumerate() {
            let edge = edge_key(a, ring[(k + 1) % 4]);
            if let Some(&next) = adjacency.edge_faces[&edge].iter().find(|&&n| n != f) {
                links.insert((f, edge), next);
                incident.push(k);
            }
        }
        match incident.as_slice() {
            [side] => ends.push((f, (side + 2) % 4)),
            [left, right] if right - left == 2 => {}
            _ => return Err(format!("invalid ribbon topology at polygon {}", face_id(f))),
        }
    }
    ends.sort_unstable();
    if ends.len() != 2 {
        return Err("a ribbon needs two ends".into());
    }
    let (mut current, start) = ends[0];
    let first = &mesh.faces[current].verts;
    let mut entry = edge_key(first[start], first[(start + 1) % 4]);
    let mut visited = HashSet::new();
    let mut positions = HashMap::new();
    let mut distance = 0.;
    loop {
        if !visited.insert(current) {
            return Err("cyclic ribbon".into());
        }
        let vertices = &mesh.faces[current].verts;
        let offset = (0..4)
            .find(|&j| edge_key(vertices[j], vertices[(j + 1) % 4]) == entry)
            .ok_or("missing ribbon station")?;
        let [left, right, far_right, far_left] =
            std::array::from_fn(|j| vertices[(offset + j) % 4]);
        let tangent = mesh.verts[right] - mesh.verts[left];
        let opposite = mesh.verts[far_right] - mesh.verts[far_left];
        let (w, h) = (tangent.len(), opposite.len());
        if w.min(h) <= 0. {
            return Err(format!("zero width at polygon {}", face_id(current)));
        }
        let unit = tangent * w.recip();
        let run = mesh.verts[far_left] - mesh.verts[left];
        let along = run.dot(unit);
        let step = (run - unit * along).len();
        if (opposite - unit * h).len() > w.min(h) * 1e-6 || step <= w.max(h) * 1e-10 {
            return Err(format!(
                "invalid parallel strip at polygon {}",
                face_id(current)
            ));
        }
        if visited.len() == 1 {
            positions.insert(left, Vec3::new(0., w, 0.));
            positions.insert(right, Vec3::ZERO);
        }
        distance += step;
        let level = positions[&left].y - along;
        for (v, y) in [(far_left, level), (far_right, level - h)] {
            if positions.insert(v, Vec3::new(distance, y, 0.)).is_some() {
                return Err(format!(
                    "repeated ribbon vertex at polygon {}",
                    face_id(current)
                ));
            }
        }
        entry = edge_key(far_left, far_right);
        let Some(&next) = links.get(&(current, entry)) else {
            break;
        };
        current = next;
    }
    if visited.len() != faces.len() {
        return Err("disconnected ribbon".into());
    }
    for (v, flat) in positions {
        mesh.verts[v] = flat;
    }
    Ok(())
}

/// Parameterize the seam partition independently of any previous UV layer.
/// A shared point has a separate index in each incident chart. A slit that
/// does not disconnect a chart cannot be represented by this construction.
pub fn project_seams(
    mesh: &PolyMesh,
    seams: &[bool],
    ribbons: bool,
) -> Result<(Vec<[f32; 2]>, Atlas), String> {
    project_seams_by_face(mesh, seams, ribbons, &|i| i as u64)
}

fn project_seams_by_face(
    mesh: &PolyMesh,
    seams: &[bool],
    ribbons: bool,
    face_id: &dyn Fn(usize) -> u64,
) -> Result<(Vec<[f32; 2]>, Atlas), String> {
    use crate::mesh::edge_key;
    if seams.len() > 8192 {
        return Err("too many directed corners".into());
    }
    let topology = Atlas::from_seams(mesh, seams)?;
    if topology.groups.len() > 128 {
        return Err("too many seam regions".into());
    }
    let adjacency = mesh.build_adjacency();
    let mut split = PolyMesh::new();
    let mut copies = vec![HashMap::new(); topology.groups.len()];
    for (f, polygon) in mesh.faces.iter().enumerate() {
        let c = topology.labels[f];
        let mut indices = polygon.verts.clone();
        for (k, v) in indices.iter_mut().enumerate() {
            if seams[topology.rings[f].start + k] {
                let edge = edge_key(*v, polygon.verts[(k + 1) % polygon.verts.len()]);
                if adjacency.edge_faces[&edge]
                    .iter()
                    .any(|&i| i != f && topology.labels[i] == c)
                {
                    return Err(format!("internal seam on polygon {}", face_id(f)));
                }
            }
            let original = *v;
            *v = *copies[c]
                .entry(original)
                .or_insert_with(|| split.add_vert(mesh.verts[original]));
        }
        split.add_face(indices, 0, None);
    }
    let neighbors = split.build_adjacency();
    for group in &topology.groups {
        let seed = group[0];
        let normal = mesh.face_normal(seed);
        let base = mesh.verts[mesh.faces[seed].verts[0]];
        let planar = group.iter().all(|&f| {
            mesh.face_normal(f).dot(normal) >= 1. - 1e-10
                && mesh.faces[f]
                    .verts
                    .iter()
                    .all(|&v| (mesh.verts[v] - base).dot(normal).abs() <= 1e-7)
        });
        if !planar {
            if !ribbons {
                return Err(format!("non-planar chart at polygon {}", face_id(seed)));
            }
            flatten_ribbon(&mut split, group, &neighbors, face_id)?;
        }
    }
    if ribbons {
        let policy = crate::uv_policy::UvPolicy {
            split_max_depth: 0,
            strip_max_depth: 0,
            ..super::UV_POLICY_ARMS[0]
        };
        super::unwrap_lscm_with_policy(&mut split, 5., 1e-3, policy)?;
    } else {
        super::unwrap_lscm(&mut split, 5., 1e-3)?;
    }
    let coords: Vec<_> = split
        .faces
        .iter()
        .flat_map(|f| f.uvs.iter().copied())
        .collect();
    let result = Atlas::analyze(mesh, &coords, seams, 1)?;
    if !result.in_unit_square() || topology.labels != result.labels {
        return Err("projection changed the seam partition or left the tile".into());
    }
    let mut reference = vec![None; result.groups.len()];
    for (f, poly) in mesh.faces.iter().enumerate() {
        let values = &split.faces[f].uvs;
        let triangles = mesh.triangulate_face_corners(f);
        if values.len() != poly.verts.len() || triangles.len() + 2 != values.len() {
            return Err(format!("incomplete projection of polygon {}", face_id(f)));
        }
        for tri in triangles {
            let [a, b, c] = tri.map(|k| values[k].map(f64::from).into());
            if crate::curves::cross2d(a, b, c) <= 0. {
                return Err(format!("inverted projection at polygon {}", face_id(f)));
            }
            for (i, j) in tri.into_iter().zip(tri.into_iter().cycle().skip(1)) {
                let delta = |axis: usize| f64::from(values[i][axis]) - f64::from(values[j][axis]);
                let len = (mesh.verts[poly.verts[i]] - mesh.verts[poly.verts[j]]).len();
                let rate = delta(0).hypot(delta(1)) / len;
                let ratio = *reference[result.labels[f]].get_or_insert(rate);
                if !rate.is_finite() || (rate - ratio).abs() > 1e-5 * ratio {
                    return Err(format!("nonuniform projection at polygon {}", face_id(f)));
                }
            }
        }
    }
    Ok((coords, result))
}

/// Independent planar charts for a complete generated quad mesh.
pub enum QuadProjection {
    Rectangular,
    Faceted,
    Split,
}

impl QuadProjection {
    /// Explicit cuts are needed before validating coincident points on
    /// independent sheets. Other projections derive cuts from the mesh.
    pub fn initial_seams(&self, corners: usize) -> Option<Vec<bool>> {
        matches!(self, Self::Split).then(|| vec![true; corners])
    }
}

pub struct QuadLayout {
    pub packed: Fit,
    pub seams: Vec<bool>,
    pub threshold: Option<f64>,
}

pub fn layout_quads(
    mesh: &PolyMesh,
    selection: &[usize],
    sizes: &[(usize, usize)],
    mode: QuadProjection,
    margin: f64,
) -> Result<QuadLayout, String> {
    let count = mesh.faces.len();
    if !sizes.contains(&(count, mesh.verts.len()))
        || !(1..=128).contains(&count)
        || mesh.faces.iter().any(|face| face.verts.len() != 4)
        || selection.iter().copied().ne(0..count)
        || !(margin > 0. && margin <= 0.1)
    {
        return Err("select a complete quad shell with positive margin up to 0.1".into());
    }
    let threshold = match mode {
        QuadProjection::Rectangular => Some(1.),
        QuadProjection::Faceted => Some(0.),
        QuadProjection::Split => None,
    };
    let seams = match threshold {
        Some(angle) => mark_dihedral(mesh, &vec![false; count * 4], angle)?,
        None => mode
            .initial_seams(count * 4)
            .ok_or("missing initial cuts")?,
    };
    if let Some(side) = seams.iter().position(|&cut| !cut) {
        return Err(format!(
            "expected a separate chart at polygon {}, side {}",
            side / 4,
            side % 4
        ));
    }
    let (mut uv, flat) = project_seams(mesh, &seams, false)?;
    if matches!(mode, QuadProjection::Rectangular) {
        uv = flat.straighten(mesh, &uv, &seams, 1, selection)?.0;
    }
    // Independent projections may temporarily coincide before placement.
    // Physical separation is verified on the first stored layout below.
    let (even, atlas, _) =
        Atlas::scaled_coordinates(mesh, &uv, &seams, 1, DensityGoal::ConserveArea)?;
    let charts = atlas.selected_charts(selection)?;
    let packed = atlas.fit(
        mesh,
        &even,
        &seams,
        &charts,
        Padding::Tile(margin),
        true,
        None,
    )?;
    let stored = &packed.measurement;
    // A marked edge alone is not proof of a physical discontinuity.
    let physical = super::indexed_islands(mesh, &packed.coordinates, &vec![false; seams.len()])?;
    if stored.groups.len() != count
        || physical.len() != count
        || !stored.in_unit_square()
        || stored
            .texels_per_unit
            .iter()
            .any(|&v| !v.is_finite() || v <= 0.)
    {
        return Err("expected separate nondegenerate charts inside the atlas".into());
    }
    Ok(QuadLayout {
        packed,
        seams,
        threshold,
    })
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Projection {
    Planar,
    Strip,
    Box,
    Cylinder,
}

// A regular Z prism can be cut at an exact integer station. This keeps both
// endpoints of the wrap distinct without floating point branch decisions.
pub enum BandMapping<'a> {
    Unit {
        sides: &'a [usize],
        quarter_turns: usize,
    },
    Developed,
}

pub fn cylinder_band(
    mesh: &PolyMesh,
    uv: &mut [[f32; 2]],
    mode: BandMapping<'_>,
) -> Result<(), String> {
    cylinder_band_by_face(mesh, uv, mode, &|i| i as u64)
}

fn cylinder_band_by_face(
    mesh: &PolyMesh,
    uv: &mut [[f32; 2]],
    mode: BandMapping<'_>,
    face_id: &dyn Fn(usize) -> u64,
) -> Result<(), String> {
    let count: usize = mesh.faces.iter().map(|f| f.verts.len()).sum();
    super::indexed_islands(mesh, uv, &vec![false; count])?;
    let solid = crate::MeshInvariants::compute(mesh);
    let volume = mesh.signed_volume();
    if solid.components != 1 || !solid.is_valid_solid() || !volume.is_finite() || volume <= 0. {
        return Err("cylinder requires a single outward solid".into());
    }
    let half = mesh
        .verts
        .first()
        .ok_or("missing cylinder vertices")?
        .z
        .abs();
    if !half.is_finite() || half == 0. || !mesh.verts.iter().all(|v| v.z.abs() == half) {
        return Err("expected two symmetric Z levels".into());
    }
    let mut band = Vec::new();
    let mut offset = 0;
    for (id, face) in mesh.faces.iter().enumerate() {
        let level = mesh.verts[face.verts[0]].z;
        if face.verts.iter().any(|&v| mesh.verts[v].z != level) {
            band.push((id, offset));
        }
        offset += face.verts.len();
    }
    let n = band.len();
    if n < 3 {
        return Err("missing cylindrical band".into());
    }
    let first = mesh.verts[mesh.faces[band[0].0].verts[0]];
    let radius = first.x.hypot(first.y);
    if !radius.is_finite() || radius < 1e-6 {
        return Err("cylinder radius too small".into());
    }
    let (shift, width, height, base) = match mode {
        BandMapping::Unit {
            sides,
            quarter_turns,
        } => {
            let mut ids = sides.to_vec();
            ids.sort_unstable();
            if n % 4 != 0
                || !(1..=2).contains(&quarter_turns)
                || ids.into_iter().ne(band.iter().map(|b| b.0))
            {
                return Err("select every cylindrical side and no cap".into());
            }
            (quarter_turns * (n / 4), 1., 0.5, -1.)
        }
        BandMapping::Developed => (
            0,
            2. * radius * (std::f64::consts::PI / n as f64).sin() * n as f64,
            1.,
            -half,
        ),
    };
    let mut used = vec![false; n];
    for (id, start) in band {
        let error = || {
            format!(
                "expected consecutive regular cylinder stations at polygon {}",
                face_id(id)
            )
        };
        let face = &mesh.faces[id].verts;
        if face.len() != 4 {
            return Err(error());
        }
        let mut stations = [0; 4];
        for (i, &v) in face.iter().enumerate() {
            let p = mesh.verts[v];
            let angle = p.y.atan2(p.x) * n as f64 / std::f64::consts::TAU;
            if (angle - angle.round()).abs() > 1e-5
                || (p.x.hypot(p.y) - radius).abs() > radius * 1e-5
            {
                return Err(error());
            }
            stations[i] = (angle.round() as isize + shift as isize).rem_euclid(n as isize) as usize;
        }
        let mut lower = None;
        for i in 0..4 {
            let j = (i + 1) % 4;
            let a = mesh.verts[face[i]];
            let b = mesh.verts[face[j]];
            if a.z != b.z {
                if a.x != b.x || a.y != b.y {
                    return Err(error());
                }
            } else if a.z < 0. && lower.replace(stations[i]).is_some() {
                return Err(error());
            }
        }
        let lo = lower.ok_or_else(error)?;
        if std::mem::replace(&mut used[lo], true) {
            return Err(error());
        }
        let mut seen = [false; 4];
        for i in 0..4 {
            let delta = (stations[i] + n - lo) % n;
            let z = mesh.verts[face[i]].z;
            if delta > 1 || std::mem::replace(&mut seen[delta * 2 + usize::from(z > 0.)], true) {
                return Err(error());
            }
            uv[start + i] = [
                ((lo + delta) as f64 / n as f64 * width) as f32,
                ((z - base) * height) as f32,
            ];
        }
    }
    Ok(())
}

/// Orthographic projection along the dominant normal component. Adjacent
/// faces projected from different sides must stay separate even if their
/// projected edge coordinates happen to agree before packing.
fn box_planes(mesh: &PolyMesh, cuts: &mut [bool], keys: &[u64]) -> Result<Vec<[f32; 2]>, String> {
    use crate::mesh::edge_key;
    let mut owners = HashMap::new();
    let mut result = Vec::with_capacity(cuts.len());
    let origin = mesh.verts.first().ok_or("missing box vertices")?;
    for (i, face) in mesh.faces.iter().enumerate() {
        let normal = mesh.face_normal(i).to_array();
        let mut axis = 0;
        for j in 1..3 {
            if normal[j].abs() > normal[axis].abs() {
                axis = j;
            }
        }
        if !normal[axis].is_finite() || normal[axis] == 0. {
            return Err(format!("invalid box normal at polygon {}", keys[i]));
        }
        let plane = (axis, normal[axis].is_sign_negative());
        for (k, &v) in face.verts.iter().enumerate() {
            let edge = edge_key(v, face.verts[(k + 1) % face.verts.len()]);
            if let Some(other) = owners.insert(edge, plane) {
                if other != plane {
                    cuts[result.len()] = true;
                }
            }
            let p = (mesh.verts[v] - *origin).to_array();
            result.push([
                (p[(axis + 1) % 3] * normal[axis].signum()) as f32,
                p[(axis + 2) % 3] as f32,
            ]);
        }
    }
    Ok(result)
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProjectionRegion {
    pub face_ids: Vec<u64>,
    pub region_pixels: [u32; 3],
}

/// Reproject complete, detached islands into a square on the existing tile.
/// A selection may contain collapsed faces, so do not require a valid source
/// area. The surrounding atlas must still be usable after the repair.
pub fn project(
    mesh: &PolyMesh,
    uv: &[[f32; 2]],
    seams: &[bool],
    keys: &[u64],
    corners: &[Vec<u64>],
    pixels: u32,
    method: Projection,
    gap: f64,
    rotate: bool,
    repair: Option<ProjectionRegion>,
) -> Result<(Vec<[f32; 2]>, Atlas), String> {
    let Some(scope) = repair else {
        return project_into(
            mesh, seams, keys, corners, pixels, method, gap, rotate, None,
        );
    };
    if !gap.is_finite() || gap <= 0. {
        return Err("a repair requires positive final pixel clearance".into());
    }
    let input = Atlas::analyze(mesh, uv, seams, pixels)?;
    let (charts, _) = input.chart_selection(keys, &scope.face_ids)?;
    if charts.len() == input.groups.len() {
        return Err("select a proper subset of the atlas for repair".into());
    }
    let mut selected: Vec<_> = charts
        .iter()
        .flat_map(|&c| input.groups[c].iter().copied())
        .collect();
    selected.sort_unstable();
    let facets = input.inspect(mesh, uv, seams, keys, corners, &selected, usize::MAX)?;
    let targets: HashSet<_> = scope.face_ids.iter().copied().collect();
    for face in facets {
        for (j, neighbor) in face.neighbors.iter().enumerate() {
            if neighbor.is_some_and(|id| !targets.contains(&id)) && !face.physical_cuts[j] {
                return Err(format!(
                    "cut the repair boundary at polygon {}, point {} first",
                    face.polygon, face.vertices[j]
                ));
            }
        }
    }
    let mut patch = PolyMesh::new();
    patch.verts.clone_from(&mesh.verts);
    patch.faces = selected.iter().map(|&i| mesh.faces[i].clone()).collect();
    patch.compact_unused_verts();
    let slots: Vec<_> = selected
        .iter()
        .flat_map(|&i| input.rings[i].clone())
        .collect();
    let local_keys: Vec<_> = selected.iter().map(|&i| keys[i]).collect();
    let local_ids: Vec<_> = selected.iter().map(|&i| corners[i].clone()).collect();
    let local_seams: Vec<_> = slots.iter().map(|&i| seams[i]).collect();
    let (rows, _) = project_into(
        &patch,
        &local_seams,
        &local_keys,
        &local_ids,
        pixels,
        method,
        gap,
        rotate,
        Some(scope.region_pixels),
    )?;
    let mut output = uv.to_vec();
    if slots.len() != rows.len() {
        return Err("repair changed the number of corners".into());
    }
    for (slot, row) in slots.into_iter().zip(rows) {
        output[slot] = row;
    }
    let after = Atlas::analyze(mesh, &output, seams, pixels)?;
    after.chart_selection(keys, &scope.face_ids)?;
    after.validate_edit(mesh, &output, keys, pixels, gap, &[], None)?;
    Ok((output, after))
}

fn project_into(
    mesh: &PolyMesh,
    seams: &[bool],
    keys: &[u64],
    corners: &[Vec<u64>],
    pixels: u32,
    method: Projection,
    gap: f64,
    rotate: bool,
    region: Option<[u32; 3]>,
) -> Result<(Vec<[f32; 2]>, Atlas), String> {
    // A repair compacts the selected polygons. Report the source IDs even
    // when projection fails before placement can check the final atlas.
    if keys.len() != mesh.faces.len() {
        return Err("expected one face ID per projection polygon".into());
    }
    let face_id = |i: usize| keys[i];
    let mut cuts = seams.to_vec();
    let (coords, initial) = match method {
        Projection::Box | Projection::Cylinder => {
            super::indexed_islands(mesh, &vec![[0.; 2]; seams.len()], seams)?;
            let mut data = box_planes(mesh, &mut cuts, keys)?;
            if matches!(method, Projection::Cylinder) {
                cuts.copy_from_slice(seams);
                cylinder_band_by_face(mesh, &mut data, BandMapping::Developed, &face_id)?;
            }
            let atlas = Atlas::analyze(mesh, &data, &cuts, pixels)?;
            (data, atlas)
        }
        _ => project_seams_by_face(mesh, seams, matches!(method, Projection::Strip), &face_id)?,
    };
    // Projected planes can coincide before their first placement. Compare
    // the requested cuts against the physical border of the stored result.
    let (stored, packed) = initial.place_pixels(
        mesh,
        &coords,
        &cuts,
        keys,
        corners,
        pixels,
        PixelPlacement {
            rotate,
            gap,
            region,
            filter: None,
            domains: None,
            mirrors: &[],
        },
        PackingScale::Fit,
    )?;
    let result = Atlas::analyze(mesh, &stored, seams, pixels)?;
    if result.labels != packed.labels
        || cut_signature(&stored, &vec![false; stored.len()], keys, corners)?
            != cut_signature(&stored, &cuts, keys, corners)?
    {
        return Err("projected chart boundaries did not survive storage".into());
    }
    verify_projection(&result, mesh, &stored, seams, keys, corners)?;
    Ok((stored, result))
}

/// Check final stored corners with the same degeneracy and winding criteria
/// reported by surface inspection, including after a tile inset.
fn verify_projection(
    atlas: &Atlas,
    mesh: &PolyMesh,
    stored: &[[f32; 2]],
    seams: &[bool],
    keys: &[u64],
    corners: &[Vec<u64>],
) -> Result<(), String> {
    let all: Vec<_> = (0..mesh.faces.len()).collect();
    for face in atlas.inspect(mesh, stored, seams, keys, corners, &all, usize::MAX)? {
        let reason = if let Some(reason) = face.mapping_error() {
            reason
        } else if face.signed_area <= 0. {
            "nonpositive area"
        } else {
            continue;
        };
        return Err(format!(
            "invalid projection at polygon {}: {reason}",
            face.polygon
        ));
    }
    Ok(())
}

/// Build a first atlas without changing the source mesh. Reserve the tile
/// border before fitting the inner atlas, then check actual f32 footprints:
/// the packer can reduce an infeasible padding request internally.
pub fn auto_layout(
    mesh: &PolyMesh,
    seams: &[bool],
    keys: &[u64],
    pixels: u32,
    angle: f64,
    gap: f64,
) -> Result<(Vec<[f32; 2]>, Atlas), String> {
    let (uv, atlas, _) = auto_layout_with_coverage(mesh, seams, keys, pixels, angle, gap)?;
    Ok((uv, atlas))
}

/// Return the same first atlas as [`auto_layout`] and the measurements used
/// to validate its stored coordinates at the requested texture resolution.
pub fn auto_layout_with_coverage(
    mesh: &PolyMesh,
    seams: &[bool],
    keys: &[u64],
    pixels: u32,
    angle: f64,
    gap: f64,
) -> Result<(Vec<[f32; 2]>, Atlas, Coverage), String> {
    if seams.iter().any(|&s| s) {
        return Err("automatic segmentation would override marked seams".into());
    }
    if pixels == 0
        || !gap.is_finite()
        || gap < 0.
        || gap * 2. >= f64::from(pixels)
        || !(0.0..=180.).contains(&angle)
        || keys.len() != mesh.faces.len()
    {
        return Err("invalid automatic layout angle, resolution or padding".into());
    }
    let guard = 2. * f64::from(f32::EPSILON);
    let border = gap / f64::from(pixels) + guard;
    let inner = 1. - 2. * border;
    if inner <= 0. {
        return Err("no usable tile after padding".into());
    }
    let mut work = mesh.clone();
    let stats = super::unwrap_lscm(&mut work, angle, (border / inner) as f32)?;
    if stats.inverted_tris != 0 {
        return Err("automatic layout inverted triangles".into());
    }
    let mut out = Vec::with_capacity(seams.len());
    for face in &work.faces {
        if face.uvs.len() != face.verts.len() {
            return Err("incomplete automatic UVs".into());
        }
        out.extend(
            face.uvs
                .iter()
                .map(|p| p.map(|x| (border + inner * f64::from(x)) as f32)),
        );
    }
    let atlas = Atlas::analyze(mesh, &out, seams, pixels)?;
    if atlas.groups.len() != stats.charts {
        return Err("automatic charts split after storage".into());
    }
    verify_projection(&atlas, mesh, &out, seams, keys, &indexed_rings(mesh))?;
    let coverage = atlas.validate_edit(mesh, &out, keys, pixels, gap, &[], None)?;
    Ok((out, atlas, coverage))
}
