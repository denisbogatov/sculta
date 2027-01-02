// SPDX-License-Identifier: GPL-2.0-or-later
//! Exterior FacadeWalls through the stitched border, before owner refill.
//! Specialization of nodes_building_walls.inc for single-row storey panels.

use crate::{PolyMesh, math::Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const EPS: f64 = 1e-5;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Hole {
    ring_id: usize,
    edge_id: usize,
    storey: usize,
    opening_id: u32,
    mode: usize,
    socket_kind: usize,
    left: f64,
    right: f64,
    sill: f64,
    head: f64,
    floor: f64,
    wall_top: f64,
    reveal_depth: f64,
}

#[derive(Serialize)]
pub(crate) struct Walls {
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    // Directed edge ID, region ordinal, surface kind (0 exterior, 1 reveal).
    owners: Vec<[usize; 3]>,
}

// Divide between adjacent openings. Blank splits use the merged 40 cm
// clearance zones, preferring the lower safe endpoint as in FacadePanel.
fn cuts(row: &[&Hole], length: f64) -> Result<Vec<f64>, String> {
    let mut zones: Vec<(f64, f64)> = Vec::new();
    for h in row {
        if let Some(last) = zones.last_mut() {
            if h.left - 0.4 <= last.1 + EPS {
                last.1 = last.1.max(h.right + 0.4);
                continue;
            }
        }
        zones.push((h.left - 0.4, h.right + 0.4));
    }
    let mut lines = vec![0.];
    for end in row
        .windows(2)
        .map(|p| (p[0].right + p[1].left) * 0.5)
        .chain([length])
    {
        let mut start = *lines.last().unwrap();
        while end - start > 4. + EPS {
            let mut x = start + (end - start) / ((end - start) / 4. - 1e-6).ceil();
            let usable = |v: f64| v > start + 0.4 && v < end - 0.4;
            for &(lo, hi) in &zones {
                if lo < x && x < hi {
                    x = if usable(lo) { lo } else { hi };
                }
            }
            if !usable(x)
                || row
                    .iter()
                    .any(|h| h.left - 0.4 < x - EPS && h.right + 0.4 > x + EPS)
            {
                return Err("No safe blank wall cut".into());
            }
            lines.push(x);
            start = x;
        }
        lines.push(end);
    }
    Ok(lines)
}

fn rect(l: f64, r: f64, b: f64, t: f64) -> [[f32; 2]; 4] {
    [
        [l as f32, b as f32],
        [r as f32, b as f32],
        [r as f32, t as f32],
        [l as f32, t as f32],
    ]
}

fn emit_row(
    row: &mut [&Hole],
    length: f64,
    b: f64,
    t: f64,
    at: impl Fn([f32; 2], f32) -> Vec3,
    mut emit: impl FnMut([Vec3; 4], usize),
) -> Result<(), String> {
    row.sort_by(|a, b| a.left.total_cmp(&b.left));
    if row.len() > 16
        || row.first().is_some_and(|h| h.left <= EPS)
        || row.last().is_some_and(|h| h.right >= length - EPS)
        || row.windows(2).any(|p| p[0].right + EPS >= p[1].left)
        || row.iter().map(|h| h.sill).fold(b, f64::max) + EPS
            >= row.iter().map(|h| h.head).fold(t, f64::min)
    {
        return Err("Expected separate columns on a single wall row".into());
    }
    for pair in cuts(row, length)?.windows(2) {
        let (l, r) = (pair[0], pair[1]);
        let outer = rect(l, r, b, t).map(|p| at(p, 0.));
        let Some(h) = row.iter().find(|h| h.left < r - EPS && h.right > l + EPS) else {
            emit(outer, 0);
            continue;
        };
        if h.left <= l + EPS || h.right >= r - EPS {
            return Err("Opening crosses wall tile".into());
        }
        let ring = rect(h.left, h.right, h.sill, h.head);
        let front = ring.map(|p| at(p, 0.));
        let back = ring.map(|p| at(p, h.reveal_depth as f32));
        for k in 0..4 {
            if k == 0 && h.sill == b {
                continue;
            }
            let j = (k + 1) % 4;
            emit([outer[k], outer[j], front[j], front[k]], 0);
            if h.reveal_depth > EPS {
                emit([front[k], front[j], back[j], back[k]], 1);
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Panel {
    size: [f64; 3],
    limit: f64,
    holes: Vec<Vec<f64>>,
}

// A single row never selects intermediate vertical bands. Occlusions,
// edge levels, explicit cuts and multi-storey layouts need other tiling.
fn panel(input: &[u8]) -> Result<serde_json::Value, String> {
    let Panel {
        size: [w, h, depth],
        limit,
        holes,
    } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if limit != 4.
        || !(0.1..=64.).contains(&w)
        || !(0.1..=64.).contains(&h)
        || !(0.00001..=10.).contains(&depth)
        || holes.len() > 16
    {
        return Err("Expected one bounded facade row with a four metre cut limit".into());
    }
    let b = -h * 0.5;
    let mut openings = Vec::new();
    for (id, values) in holes.iter().enumerate() {
        let &[x, y, width, height, ..] = values.as_slice() else {
            return Err("Incomplete facade opening".into());
        };
        let reveal_depth = values.get(4).copied().unwrap_or(depth);
        let mut sill = y - height * 0.5;
        if (sill - b).abs() < 1e-4 {
            sill = b;
        }
        let head = y + height * 0.5;
        if values.len() > 5
            || !(0.0..=10.).contains(&reveal_depth)
            || width <= EPS
            || height <= EPS
            || sill < b
            || head >= -b - 1e-4
            || head <= sill + EPS
            || x.abs() + width * 0.5 >= w * 0.5 - 1e-4
        {
            return Err("Expected interior openings or doors flush with the floor".into());
        }
        openings.push(Hole {
            left: (w - width) * 0.5 + x,
            right: (w + width) * 0.5 + x,
            sill,
            head,
            reveal_depth,
            ring_id: 0,
            edge_id: 0,
            storey: 0,
            opening_id: id as u32,
            mode: 0,
            socket_kind: usize::from(sill == b),
            floor: b,
            wall_top: -b,
        });
    }
    let mut row: Vec<_> = openings.iter().collect();
    let at = |[s, z]: [f32; 2], d: f32| {
        Vec3::new((s - w as f32 * 0.5) as f64, -f64::from(d), f64::from(z))
    };
    let mut strips = Vec::new();
    emit_row(&mut row, w, b, -b, at, |q, k| strips.push((q, k)))?;
    // The exchange visits reveals first and reflects the Y/Z axes.
    strips.sort_by_key(|(_, kind)| std::cmp::Reverse(*kind));
    let mut points = Vec::new();
    let mut faces = Vec::new();
    let mut uv = Vec::new();
    for (q, kind) in strips {
        let ids = q.map(|p| {
            let xyz = [p.x, p.y, p.z];
            points.iter().position(|v| *v == xyz).unwrap_or_else(|| {
                points.push(xyz);
                points.len() - 1
            })
        });
        let [a, b, c, d] = ids;
        if ids.iter().copied().collect::<BTreeSet<_>>().len() != 4 {
            return Err("Collapsed panel strip".into());
        }
        faces.push([a, d, c, b]);
        let chart = if kind == 0 {
            q.map(|p| [p.x, p.z])
        } else {
            let length = (q[1] - q[0]).len();
            let depth = -q[2].y;
            [[0., 0.], [length, 0.], [length, depth], [0., depth]]
        };
        uv.push([chart[0], chart[3], chart[2], chart[1]]);
    }
    Ok(serde_json::json!({"points":points, "faces":faces, "uv":uv}))
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_facade_panel_v1() -> u32 {
    1
}

/// # Safety
/// Caller provides valid buffers as for propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_facade_panel_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, panel) }
}

pub(crate) fn build(points: &[[f64; 2]], ids: &[usize], holes: Vec<Hole>) -> Result<Walls, String> {
    if points.len() != 6 || holes.is_empty() || holes.len() > 192 {
        return Err("Expected bounded L facade".into());
    }
    let mut panels: BTreeMap<_, Vec<&Hole>> = BTreeMap::new();
    let mut levels = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for h in &holes {
        if h.ring_id != 0
            || !ids.contains(&h.edge_id)
            || h.storey >= 8
            || h.mode != 0
            || h.socket_kind > 1
            || !seen.insert(h.opening_id)
            || !(0.01..=8.).contains(&h.reveal_depth)
            || h.floor < 0.
            || h.wall_top > 64.
            || h.wall_top - h.floor > 3.98
            || h.sill < h.floor
            || h.head >= h.wall_top - EPS
            || h.sill + EPS >= h.head
            || (h.socket_kind == 1) != (h.sill == h.floor)
            || h.left + EPS >= h.right
        {
            return Err("Unsupported wall opening".into());
        }
        let bounds = (h.floor, h.wall_top);
        if levels.insert(h.storey, bounds).is_some_and(|b| b != bounds) {
            return Err("Inconsistent wall levels".into());
        }
        panels.entry((h.edge_id, h.storey)).or_default().push(h);
    }
    let mut mesh = PolyMesh::new();
    let mut owners = Vec::new();
    for (i, &edge) in ids.iter().enumerate() {
        let [x, y] = points[i];
        let [u, v] = points[(i + 1) % points.len()];
        let length = (u - x).hypot(v - y);
        if (x != u && y != v) || !(0.1..=64.).contains(&length) {
            return Err("Expected orthogonal facade runs".into());
        }
        let (tx, ty) = (((u - x) / length) as f32, ((v - y) / length) as f32);
        let at = |[s, z]: [f32; 2], d: f32| {
            Vec3::new(
                f64::from(x as f32 + tx * s - ty * d),
                f64::from(y as f32 + ty * s + tx * d),
                f64::from(z),
            )
        };
        for (region, (&level, &(b, t))) in levels.iter().enumerate() {
            if level != region || level > 0 && levels[&(level - 1)].1 != b {
                return Err("Expected continuous wall schedule".into());
            }
            let row = panels.get_mut(&(edge, level)).ok_or("Missing panel row")?;
            let emit = |quad: [Vec3; 4], kind: usize| {
                let k = mesh.verts.len();
                mesh.verts.extend(quad);
                mesh.add_face([k, k + 1, k + 2, k + 3], 0, None);
                owners.push([edge, region, kind]);
            };
            emit_row(row, length, b, t, at, emit)?;
        }
    }
    let source = mesh.clone();
    mesh.weld_and_clean(0.00005);
    if mesh.faces.len() != owners.len() || mesh.verts.len() > 4096 {
        return Err("Wall weld changed face ownership or exceeded stitch budget".into());
    }
    // Sculta weld sorts the surviving points spatially. Owner fill needs
    // first use in the raw strips, before inserting adjacent border points.
    let mut remap = vec![usize::MAX; mesh.verts.len()];
    let mut ordered = Vec::new();
    for (before, after) in source.faces.iter().zip(&mut mesh.faces) {
        if before.lineage != after.lineage || before.verts.len() != after.verts.len() {
            return Err("Wall weld changed strip corners".into());
        }
        for (&old, id) in before.verts.iter().zip(&mut after.verts) {
            let p = mesh.verts[*id];
            if source.verts[old] != p {
                return Err("Wall weld moved a strip corner".into());
            }
            if remap[*id] == usize::MAX {
                remap[*id] = ordered.len();
                ordered.push(p);
            }
            *id = remap[*id];
        }
    }
    mesh.verts = ordered;
    let mut faces = Vec::new();
    for face in &mesh.faces {
        let mut ring = Vec::new();
        for (i, &a) in face.verts.iter().enumerate() {
            let start = mesh.verts[a];
            let d = mesh.verts[face.verts[(i + 1) % face.verts.len()]] - start;
            let len = d.len();
            let mut inside = Vec::new();
            for (id, &p) in mesh.verts.iter().enumerate() {
                let t = (p - start).dot(d) / (len * len);
                if t * len > EPS && (1. - t) * len > EPS && (p - (start + d * t)).len() < EPS {
                    inside.push((t, id));
                }
            }
            inside.sort_by(|a, b| a.0.total_cmp(&b.0));
            ring.push(a);
            ring.extend(inside.into_iter().map(|(_, id)| id));
        }
        faces.push(ring);
    }
    Ok(Walls {
        points: mesh.verts.iter().map(|p| [p.x, p.y, p.z]).collect(),
        faces,
        owners,
    })
}
