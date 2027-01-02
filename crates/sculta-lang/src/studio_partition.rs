//! Prove an authored partition of one or two outer caps. No cuts are inferred.

use super::{PolyMesh, Vec3, studio_point};
use std::collections::HashSet;

type Child = (usize, Vec<usize>); // replacement face, ordered parent corner offsets

// Changing diagonals could change interpolation even with identical vertex samples.
fn uniform<const N: usize>(values: &[[f32; N]], n: usize) -> bool {
    values.is_empty()
        || (values.len() == n
            && values[0].iter().all(|x| x.is_finite())
            && values.iter().all(|x| x == &values[0]))
}

// A simple boundary has winding zero or one. With strictly positive convex
// cells and every internal segment cancelled, this is also the coverage count.
fn disk(p: &[Vec3], normal: Vec3, children: &[Child]) -> bool {
    let n = p.len();
    let scale = p.iter().map(|&v| (v - p[0]).len_sq()).fold(0., f64::max);
    let eps = scale * 1e-12;
    let side = |a: usize, b: usize, c: usize| (p[b] - p[a]).cross(p[c] - p[a]).dot(normal);
    let mut edges = HashSet::new();
    for (_, corners) in children {
        let m = corners.len();
        for i in 0..m {
            let (a, b, c) = (corners[i], corners[(i + 1) % m], corners[(i + 2) % m]);
            if side(a, b, c) <= eps || !edges.insert((a, b)) {
                return false;
            }
        }
    }
    for i in 0..n {
        let j = (i + 1) % n;
        if !edges.contains(&(i, j)) || edges.contains(&(j, i)) {
            return false;
        }
    }
    for &(a, b) in &edges {
        if (a + 1) % n != b && !edges.contains(&(b, a)) {
            return false;
        }
        // Reject T-junctions and collinear overlaps, including the parent
        // contour. Collinear vertices beyond either endpoint are harmless.
        if (0..n).any(|c| {
            c != a && c != b && side(a, b, c).abs() <= eps && (p[c] - p[a]).dot(p[c] - p[b]) <= eps
        }) {
            return false;
        }
        for &(c, d) in &edges {
            if a == c || a == d || b == c || b == d {
                continue;
            }
            if side(a, b, c) * side(a, b, d) < 0. && side(c, d, a) * side(c, d, b) < 0. {
                return false;
            }
        }
    }
    true
}

pub(super) fn transfer(
    old: &PolyMesh,
    new: &mut PolyMesh,
    pairs: &[Option<usize>],
    pending: &[usize],
    retained: &[bool],
) -> Option<usize> {
    let parents: Vec<_> = (0..retained.len())
        .filter(|&i| !retained[i])
        .take(3)
        .collect();
    if !(1..=2).contains(&parents.len())
        || retained.len() != old.faces.len()
        || !(2..=124).contains(&pending.len())
        || pending.windows(2).any(|w| w[0] >= w[1])
        || new.faces.len() != old.faces.len() - parents.len() + pending.len()
        || new.faces.len() <= old.faces.len()
        || old.verts.len() != pairs.len()
        || new.verts.len() != pairs.len()
    {
        return None;
    }
    // With different face counts, the caller only supplies exact, unambiguous
    // Studio position matches. Require a permutation of the entire point set.
    let mut dst = vec![usize::MAX; pairs.len()];
    for (j, &pair) in pairs.iter().enumerate() {
        let i = pair?;
        if *dst.get(i)? != usize::MAX
            || !old.verts[i].is_finite()
            || !new.verts[j].is_finite()
            || new.verts[j].to_f32_array() != studio_point(old.verts[i].to_array())
        {
            return None;
        }
        dst[i] = j;
    }
    let mut anchored = vec![false; dst.len()];
    for (face, &kept) in old.faces.iter().zip(retained) {
        if kept {
            for &v in &face.verts {
                anchored[v] = true;
            }
        }
    }
    let mut plan = Vec::new();
    for &id in &parents {
        let face = &old.faces[id];
        let n = face.verts.len();
        if !(5..=64).contains(&n) || !uniform(&face.uvs, n) || !uniform(&face.colors, n) {
            return None;
        }
        let mut offsets = vec![None; dst.len()];
        for (k, &v) in face.verts.iter().enumerate() {
            if !anchored[v] {
                return None;
            }
            anchored[v] = false; // no repeated corners or shared parent vertices
            offsets[v] = Some(k);
        }
        // Even a single retained triangle on this cap could be another donor.
        if old.faces.iter().enumerate().any(|(i, f)| {
            retained[i]
                && f.verts
                    .iter()
                    .filter(|&&v| offsets[v].is_some())
                    .nth(2)
                    .is_some()
        }) {
            return None;
        }
        let mut children = Vec::new();
        for &j in pending {
            let child = new.faces.get(j)?;
            if !(3..=4).contains(&child.verts.len())
                || !child.uvs.is_empty()
                || !child.colors.is_empty()
                || child.surface.is_some()
            {
                return None;
            }
            if let Some(corners) = child
                .verts
                .iter()
                .map(|&v| offsets[(*pairs.get(v)?)?])
                .collect::<Option<Vec<_>>>()
            {
                children.push((j, corners));
            }
        }
        if children.iter().map(|(_, c)| c.len() - 2).sum::<usize>() != n - 2 {
            return None;
        }
        let normal = old.face_normal(id);
        let src: Vec<_> = face.verts.iter().map(|&v| old.verts[v]).collect();
        let out: Vec<_> = face.verts.iter().map(|&v| new.verts[dst[v]]).collect();
        let tol = src.iter().map(|&v| (v - src[0]).len()).fold(0., f64::max) * 1e-10;
        // A strict supporting plane excludes overlapping retained donors and
        // coincident caps. Check before and after the Studio coordinate boundary.
        for (v, &j) in dst.iter().enumerate() {
            let a = (old.verts[v] - src[0]).dot(normal);
            let b = (new.verts[j] - out[0]).dot(normal);
            if offsets[v].is_some() {
                if a.abs() > tol || b.abs() > 2e-6 {
                    return None;
                }
            } else if a >= -tol || b >= -2e-6 {
                return None;
            }
        }
        if !normal.is_finite() || !disk(&src, normal, &children) || !disk(&out, normal, &children) {
            return None;
        }
        if let Some(reference) = face.surface {
            let surface = old.surfaces.get(reference.id as usize)?;
            if !src
                .iter()
                .chain(&out)
                .all(|&p| surface.signed_distance(p).abs() <= 2e-6)
            {
                return None;
            }
        }
        plan.extend(children.into_iter().map(|(j, c)| (id, j, c)));
    }
    if plan.len() != pending.len() {
        return None;
    }

    // Commit only complete partitions. Keep the caller's fresh sibling lineages.
    for (id, j, corners) in plan {
        let source = &old.faces[id];
        let child = &mut new.faces[j];
        child.mat_id = source.mat_id;
        child.tags.clone_from(&source.tags);
        child.op_id = source.op_id;
        child.surface = source.surface;
        if !source.uvs.is_empty() {
            child.uvs = corners.iter().map(|&k| source.uvs[k]).collect();
        }
        if !source.colors.is_empty() {
            child.colors = corners.iter().map(|&k| source.colors[k]).collect();
        }
    }
    Some(parents.len())
}
