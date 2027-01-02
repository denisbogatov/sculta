//! Finer facets for curved faces in `.3mf` export.
//!
//! A modelling mesh follows a cylinder or sphere with as few facets as the script asked for. A
//! slicer prints those facets. Faces remember the exact surface they came from, so export can
//! split the edges that stray from it and move the new vertices onto the surface. The modelling
//! mesh itself never changes.
//!
//! Splits happen on edges, and both neighbours of an edge use the same new vertex, so a closed
//! mesh stays closed.

use std::borrow::Cow;

use smallvec::SmallVec;

use crate::analytic::{project_2_surfaces, snap_3_surfaces, AnalyticSurface, SurfaceRef};
use crate::boolean::{check_self_intersections, OverlapCheck, SELF_INTERSECTION_BUDGET};
use crate::fasthash::{map_with_capacity, FastMap, FastSet};
use crate::math::Vec3;
use crate::mesh::{Face, PolyMesh};
use crate::step_brep::{in_surface_band, surface_validation_tol, tri_normal_aligned};

/// Largest allowed gap between a facet and its exact surface, in millimetres.
const FACET_TOLERANCE_MM: f64 = 0.01;

/// Parts longer than 100 mm get a proportionally looser tolerance, which keeps files bounded.
const FACET_TOLERANCE_RATIO: f64 = 0.01 / 100.0;

/// Refinement stops before a part grows past this many triangles.
const MAX_TRIANGLES: usize = 500_000;

/// Every round halves the edges it splits, which cuts their gap by about four.
const MAX_ROUNDS: usize = 12;

type Edge = (usize, usize);

fn edge(a: usize, b: usize) -> Edge {
    (a.min(b), a.max(b))
}

#[derive(Clone, Copy)]
struct Tri {
    v: [usize; 3],
    face: usize,
    /// The surface this triangle is known to follow.
    surface: Option<SurfaceRef>,
}

impl Tri {
    fn with(self, v: [usize; 3]) -> Self {
        Self { v, ..self }
    }
}

fn is_curved(s: &AnalyticSurface) -> bool {
    !matches!(s, AnalyticSurface::Plane { .. })
}

/// Return `mesh` with enough facets on its curved faces to print smoothly, or `mesh` itself when
/// no face needs more. `mm_per_unit` is the printed size of one model unit.
pub fn refine_curved_facets(mesh: &PolyMesh, mm_per_unit: f64) -> Cow<'_, PolyMesh> {
    let has_curves = mesh.faces.iter().any(|f| {
        f.surface.and_then(|s| mesh.surfaces.get(s.id as usize)).is_some_and(is_curved)
    });
    let bounds = mesh.aabb();
    if !has_curves || !bounds.is_valid() {
        return Cow::Borrowed(mesh);
    }
    let size = bounds.size();
    let longest = size.x.max(size.y).max(size.z);
    let tolerance = (FACET_TOLERANCE_MM / mm_per_unit).max(longest * FACET_TOLERANCE_RATIO);
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Cow::Borrowed(mesh);
    }

    let mut work = Refiner::new(mesh, size.len(), tolerance);
    let mut changed = false;
    for _ in 0..MAX_ROUNDS {
        if !work.split_round() {
            break;
        }
        changed = true;
    }
    if !changed {
        return Cow::Borrowed(mesh);
    }

    let refined = work.into_mesh();
    // Thin gaps can close when facets move out to the true surface. Keep the mesh that was checked.
    let clear = |m: &PolyMesh| {
        check_self_intersections(m, SELF_INTERSECTION_BUDGET) == OverlapCheck::Clear
    };
    if !clear(&refined) && clear(mesh) {
        return Cow::Borrowed(mesh);
    }
    Cow::Owned(refined)
}

struct Refiner<'a> {
    mesh: &'a PolyMesh,
    verts: Vec<Vec3>,
    tris: Vec<Tri>,
    /// Edges that must stay whole because splitting them would fold a triangle over.
    pinned: FastSet<Edge>,
    /// How close a vertex must be to a surface to count as on it.
    on_surface: f64,
    diagonal: f64,
    tolerance: f64,
}

impl<'a> Refiner<'a> {
    fn new(mesh: &'a PolyMesh, diagonal: f64, tolerance: f64) -> Self {
        let mut tris = Vec::with_capacity(mesh.faces.len() * 2);
        for (face, f) in mesh.faces.iter().enumerate() {
            for v in mesh.triangulate_face(face) {
                let surface = f.surface.filter(|&s| follows_surface(mesh, s, v, diagonal));
                tris.push(Tri { v, face, surface });
            }
        }
        let mut out = Self {
            mesh,
            verts: mesh.verts.clone(),
            tris,
            pinned: FastSet::default(),
            on_surface: 1e-6 * diagonal,
            diagonal,
            tolerance,
        };
        out.snap_vertices();
        out
    }

    fn surface(&self, s: SurfaceRef) -> &'a AnalyticSurface {
        &self.mesh.surfaces[s.id as usize]
    }

    fn cross(&self, [a, b, c]: [Vec3; 3]) -> Vec3 {
        (b - a).cross(c - a)
    }

    /// Cuts leave vertices on the flat facets of a curved tool, slightly off its true surface.
    /// Move them onto the surfaces that meet there.
    fn snap_vertices(&mut self) {
        let mut incident: Vec<SmallVec<[u32; 4]>> = vec![SmallVec::new(); self.verts.len()];
        let mut fixed = vec![false; self.verts.len()];
        for t in &self.tris {
            for v in t.v {
                match t.surface {
                    Some(s) if !incident[v].contains(&s.id) => incident[v].push(s.id),
                    Some(_) => {}
                    None => fixed[v] = true,
                }
            }
        }
        let mut moved = vec![false; self.verts.len()];
        for (v, ids) in incident.iter().enumerate() {
            let seed = self.verts[v];
            let surfaces: SmallVec<[&AnalyticSurface; 4]> =
                ids.iter().map(|&id| &self.mesh.surfaces[id as usize]).collect();
            let off = |p: Vec3| {
                surfaces.iter().any(|s| {
                    let d = s.signed_distance(p).abs();
                    d.is_nan() || d > self.on_surface
                })
            };
            if fixed[v] || !surfaces.iter().any(|s| is_curved(s)) || !off(seed) {
                continue;
            }
            let reach = 0.03 * self.diagonal;
            let target = match surfaces[..] {
                [a] => Some(a.project_point(seed)),
                [a, b] => Some(project_2_surfaces(a, b, seed, reach)),
                [a, b, c] => snap_3_surfaces(a, b, c, seed, reach),
                _ => None,
            };
            if let Some(p) = target.filter(|&p| p.is_finite() && (p - seed).len() <= reach && !off(p)) {
                self.verts[v] = p;
                moved[v] = true;
            }
        }
        // Put back any move that would fold a triangle over.
        loop {
            let mut reverted = false;
            for t in &self.tris {
                if !t.v.iter().any(|&v| moved[v]) {
                    continue;
                }
                let before = self.cross(t.v.map(|v| self.mesh.verts[v]));
                if self.cross(t.v.map(|v| self.verts[v])).dot(before) <= 0.0 {
                    for v in t.v {
                        if std::mem::take(&mut moved[v]) {
                            self.verts[v] = self.mesh.verts[v];
                            reverted = true;
                        }
                    }
                }
            }
            if !reverted {
                break;
            }
        }
    }

    /// Where the middle of an edge belongs, if it strays too far from the surfaces it borders.
    fn split_point(&self, (a, b): Edge, sides: [SurfaceRef; 2]) -> Option<Vec3> {
        let (s, t) = (self.surface(sides[0]), self.surface(sides[1]));
        if !is_curved(s) && !is_curved(t) {
            return None;
        }
        let on = |p: Vec3| {
            s.signed_distance(p).abs() <= self.on_surface && t.signed_distance(p).abs() <= self.on_surface
        };
        let (pa, pb) = (self.verts[a], self.verts[b]);
        if !on(pa) || !on(pb) {
            return None;
        }
        let middle = (pa + pb) * 0.5;
        let target = if sides[0].id == sides[1].id {
            s.project_point(middle)
        } else {
            project_2_surfaces(s, t, middle, (pb - pa).len() * 0.5)
        };
        // On a sphere or torus the inside of a triangle strays a third further than its edges.
        let doubly_curved = |s: &AnalyticSurface| {
            matches!(s, AnalyticSurface::Sphere { .. } | AnalyticSurface::Torus { .. })
        };
        let limit = if doubly_curved(s) || doubly_curved(t) { 0.75 } else { 1.0 } * self.tolerance;
        ((target - middle).len() > limit && target.is_finite() && on(target)).then_some(target)
    }

    /// Split every edge that strays too far. Returns false once there is nothing left to do.
    fn split_round(&mut self) -> bool {
        // Both sides of every edge; an edge without exactly two is left alone.
        let mut sides: FastMap<Edge, SmallVec<[Option<SurfaceRef>; 2]>> =
            map_with_capacity(self.tris.len() * 3 / 2);
        for t in &self.tris {
            for k in 0..3 {
                sides.entry(edge(t.v[k], t.v[(k + 1) % 3])).or_default().push(t.surface);
            }
        }
        let mut points: FastMap<Edge, Vec3> = FastMap::default();
        for (&e, both) in &sides {
            if let [Some(s), Some(t)] = both[..] {
                if !self.pinned.contains(&e) {
                    if let Some(p) = self.split_point(e, [s, t]) {
                        points.insert(e, p);
                    }
                }
            }
        }

        // Pinning an edge changes how its other neighbour splits, so repeat until all agree.
        loop {
            let mut folded: SmallVec<[Edge; 8]> = SmallVec::new();
            for t in &self.tris {
                let edges = [0, 1, 2].map(|k| edge(t.v[k], t.v[(k + 1) % 3]));
                let middles = edges.map(|e| points.get(&e).copied());
                if middles.iter().all(Option::is_none) {
                    continue;
                }
                let corners = t.v.map(|v| self.verts[v]);
                let at = |i: usize| if i < 3 { corners[i] } else { middles[i - 3].unwrap_or(corners[0]) };
                let upright = self.children(t, at, middles.map(|m| m.is_some())).iter().all(|c| {
                    let p = c.map(at);
                    let normal = self.cross(p);
                    t.surface.is_some_and(|s| {
                        let centre = (p[0] + p[1] + p[2]) / 3.0;
                        normal.dot(self.surface(s).oriented_normal(centre, s.same_sense)) > 0.0
                    })
                });
                if !upright {
                    folded.extend(edges.into_iter().filter(|e| points.contains_key(e)));
                }
            }
            if folded.is_empty() {
                break;
            }
            for e in folded {
                points.remove(&e);
                self.pinned.insert(e);
            }
        }
        // Each split edge adds one triangle on each side.
        if points.is_empty() || self.tris.len() + 2 * points.len() > MAX_TRIANGLES {
            return false;
        }

        let old = std::mem::take(&mut self.tris);
        let mut new_verts: FastMap<Edge, usize> = map_with_capacity(points.len());
        let mut tris = Vec::with_capacity(old.len() + 2 * points.len());
        for t in &old {
            let middles = [0, 1, 2].map(|k| {
                let e = edge(t.v[k], t.v[(k + 1) % 3]);
                points.get(&e).map(|&p| {
                    *new_verts.entry(e).or_insert_with(|| {
                        self.verts.push(p);
                        self.verts.len() - 1
                    })
                })
            });
            let index = |i: usize| if i < 3 { t.v[i] } else { middles[i - 3].unwrap_or(t.v[0]) };
            let children = self.children(t, |i| self.verts[index(i)], middles.map(|m| m.is_some()));
            tris.extend(children.into_iter().map(|c| t.with(c.map(index))));
        }
        self.tris = tris;
        true
    }

    /// Triangles that replace `t`. Corners are 0 to 2; 3 to 5 are the middles of edges 01, 12, 20.
    fn children(
        &self,
        t: &Tri,
        at: impl Fn(usize) -> Vec3,
        split: [bool; 3],
    ) -> SmallVec<[[usize; 3]; 4]> {
        let count = split.iter().filter(|&&s| s).count();
        let mut out = SmallVec::new();
        match count {
            0 => out.push([0, 1, 2]),
            3 => out.extend([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]),
            1 => {
                let k = split.iter().position(|&s| s).unwrap_or(0);
                let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
                out.extend([[a, 3 + k, c], [3 + k, b, c]]);
            }
            _ => {
                // Cut off the corner between the two split edges, then halve the quad that is left
                // along the diagonal that follows the surface more closely.
                let k = split.iter().position(|&s| !s).unwrap_or(0);
                let (b, c, a) = (k, (k + 1) % 3, (k + 2) % 3);
                let (ca, ab) = (3 + (k + 1) % 3, 3 + (k + 2) % 3);
                out.push([a, ab, ca]);
                let gap = |i: usize, j: usize| {
                    let (p, q) = (at(i), at(j));
                    let stray = t.surface.map_or(0.0, |s| {
                        self.surface(s).signed_distance((p + q) * 0.5).abs()
                    });
                    (stray, (p - q).len_sq())
                };
                let (first, second) = (gap(ab, c), gap(b, ca));
                let equally_close = (first.0 - second.0).abs() <= self.on_surface;
                let use_first =
                    if equally_close { first.1 <= second.1 } else { first.0 < second.0 };
                if use_first {
                    out.extend([[ab, b, c], [ab, c, ca]]);
                } else {
                    out.extend([[ab, b, ca], [b, c, ca]]);
                }
            }
        }
        out
    }

    fn into_mesh(self) -> PolyMesh {
        let mut out = self.mesh.clone();
        out.verts = self.verts;
        out.faces = self
            .tris
            .iter()
            .map(|t| {
                let source = &self.mesh.faces[t.face];
                Face {
                    verts: SmallVec::from_slice(&t.v),
                    lineage: source.lineage,
                    tags: source.tags.clone(),
                    op_id: source.op_id,
                    mat_id: source.mat_id,
                    // `.3mf` export writes neither, and they no longer match the corners.
                    uvs: Vec::new(),
                    colors: Vec::new(),
                    surface: source.surface,
                }
            })
            .collect();
        out
    }
}

/// Whether a triangle still lies on the surface it is tagged with. A deformed part keeps its tags.
fn follows_surface(mesh: &PolyMesh, s: SurfaceRef, v: [usize; 3], diagonal: f64) -> bool {
    let Some(surface) = mesh.surfaces.get(s.id as usize).filter(|s| s.is_valid()) else {
        return false;
    };
    let (inside, outside) = surface_validation_tol(surface, diagonal);
    let [a, b, c] = v.map(|v| mesh.verts[v]);
    let cross = (b - a).cross(c - a);
    let area_sq = cross.len_sq();
    [a, b, c].iter().all(|&p| in_surface_band(surface, p, inside, outside))
        && area_sq > 0.0
        && tri_normal_aligned(surface, s.same_sense, cross, area_sq, a, b, c)
}
