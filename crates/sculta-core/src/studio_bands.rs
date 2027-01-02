//! A directed seed fixes the side of every cut, including on the closing quad.

use super::{PolyMesh, Reply, band_reply, check_edit_mesh, check_weld_faces};
use std::collections::HashSet;

/// Studio stores each coordinate as f32. Distinct vertices can still become
/// collinear or flip a narrow child after rounding a large world offset.
pub(super) fn check_studio_mesh(mesh: &PolyMesh, components: usize) -> Result<(), String> {
    let mut rounded = mesh.clone();
    let mut positions = HashSet::new();
    let mut changed = false;
    for p in &mut rounded.verts {
        let xyz = p.to_f32_array();
        if !xyz.iter().all(|x| x.is_finite()) || !positions.insert(xyz.map(|x| (x + 0.0).to_bits()))
        {
            return Err("Band has ambiguous Studio point positions".into());
        }
        let stored = xyz.map(f64::from);
        changed |= stored != p.to_array();
        *p = super::Vec3::from_array(stored);
    }
    if changed {
        if check_edit_mesh(&rounded, components > 1)?.components != components {
            return Err("Band changes shell count at Studio precision".into());
        }
        check_weld_faces(&rounded)?;
        for i in 0..mesh.faces.len() {
            let alignment = mesh.face_normal(i).dot(rounded.face_normal(i));
            if !alignment.is_finite() || alignment <= 0.0 {
                return Err(format!(
                    "Band face {i} changes direction at Studio precision"
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn loop_cut(
    mesh: &PolyMesh,
    edges: &[[usize; 2]],
    count: usize,
    slide: f64,
) -> Result<Reply, String> {
    let &[seed] = edges else {
        return Err("Loop Cut needs one directed edge".into());
    };
    if !(1..=4).contains(&count) || !(-0.95..=0.95).contains(&slide) {
        return Err("Loop Cut needs 1–4 cuts and slide in [-0.95, 0.95]".into());
    }
    // A directed ring stays on the seed shell. Validate the other placements
    // as well, including separation after rounding to the stored coordinates.
    let before = check_edit_mesh(mesh, true)?;
    check_studio_mesh(mesh, before.components)?;
    check_weld_faces(mesh)?;
    let fractions = crate::quad_ring::ring_fractions(count, slide)?;
    let cut = crate::quad_ring::cut_quad_ring(mesh, seed, &fractions, 1)?;
    if cut.edges.len() > count * 128 {
        return Err("Loop Cut exceeds 128 quads".into());
    }
    if check_edit_mesh(&cut.mesh, before.components > 1)?.components != before.components {
        return Err("Loop Cut must preserve separate shells".into());
    }
    check_weld_faces(&cut.mesh)?;
    check_studio_mesh(&cut.mesh, before.components)?;
    let mut children = vec![Vec::new(); mesh.faces.len()];
    for (i, parent) in cut.source_faces.into_iter().enumerate() {
        children[parent].push(i);
    }
    let selected = children
        .iter()
        .filter(|ids| ids.len() > 1)
        .flatten()
        .copied()
        .collect();
    band_reply(mesh, cut.mesh, children, selected, cut.edges, Some(count))
}
