//! SPI1 wraps one canonical SPM1 seed and native, per-face/corner attributes.
//! This decoder belongs to the disposable Studio adapter, never to stock Sculta.
use super::{count, PolyMesh, INVALID, LIMIT};
use crate::mesh::Material;
use serde::Deserialize;
use std::collections::HashSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Channels {
    // Only an explicit editor reversal owns the orientation of a closed shell.
    #[serde(default)]
    preserve_winding: bool,
    materials: Vec<Material>,
    slots: Vec<u16>,
    uv: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    #[serde(default)]
    placements: Option<usize>,
    #[serde(default)]
    placement_tags: Option<Vec<Vec<String>>>,
    #[serde(default)]
    cut_face_tags: Option<Vec<Vec<String>>>,
}

pub(super) fn decode(bytes: &[u8]) -> Result<PolyMesh, String> {
    if bytes.len() > LIMIT {
        return Err(INVALID.into());
    }
    let mut body = bytes.strip_prefix(b"SPI1").ok_or(INVALID)?;
    let size = count(&mut body)?;
    if size >= body.len() || !body.starts_with(b"SPM1") {
        return Err(INVALID.into());
    }
    // Require canonical geometry, so a malformed envelope cannot recurse.
    let attrs: Channels = serde_json::from_slice(&body[size..]).map_err(|e| e.to_string())?;
    let mut mesh = super::decode_geometry(&body[..size], attrs.preserve_winding)?;
    let corners: usize = mesh.faces.iter().map(|f| f.verts.len()).sum();
    let mut names = HashSet::new();
    if attrs.materials.len() > 65536
        || attrs.slots.len() != mesh.faces.len()
        || (!attrs.uv.is_empty() && attrs.uv.len() != corners)
        || (!attrs.colors.is_empty() && attrs.colors.len() != corners)
        || attrs.uv.iter().flatten().any(|v| !v.is_finite())
        || attrs
            .colors
            .iter()
            .flatten()
            .any(|v| !(0.0..=1.0).contains(v))
    {
        return Err("Invalid SPI1 face or corner channels".into());
    }
    for m in &attrs.materials {
        if m.name.trim().is_empty()
            || m.name.contains('\0')
            || !names.insert(&m.name)
            || !m
                .color
                .iter()
                .chain(&m.emissive)
                .chain([&m.roughness, &m.metallic, &m.transmission])
                .all(|v| (0.0..=1.0).contains(v))
            || !m.emissive_strength.is_finite()
            || m.emissive_strength < 0.
            || !(1.0..=3.0).contains(&m.ior)
        {
            return Err("Invalid SPI1 material".into());
        }
    }
    let mut start = 0;
    for (f, slot) in mesh.faces.iter_mut().zip(attrs.slots) {
        if usize::from(slot) >= attrs.materials.len().max(1) {
            return Err("Missing SPI1 material".into());
        }
        let end = start + f.verts.len();
        f.mat_id = slot;
        if !attrs.uv.is_empty() {
            f.uvs = attrs.uv[start..end].to_vec();
        }
        if !attrs.colors.is_empty() {
            f.colors = attrs.colors[start..end].to_vec();
        }
        start = end;
    }
    mesh.materials = attrs.materials;
    // SPI1 carries one ordered tag table for identical copies. The Studio
    // reader also verifies the native hierarchy fingerprint after replay.
    // A cut may affect just one copy. Require the complete output table
    // and keep cutter sides distinct from their material donors.
    if let Some(tags) = attrs.cut_face_tags {
        if attrs.placement_tags.is_some()
            || tags.len() != mesh.faces.len()
            || tags.is_empty()
            || tags.iter().any(|row| match row.as_slice() {
                [tag] => !matches!(tag.as_str(), "imported" | "wall" | "cap"
                    | "top" | "bottom" | "front" | "back" | "left" | "right"),
                [origin, tag] => !matches!(origin.as_str(), "imported" | "wall") || tag != "cap",
                _ => true,
            })
        {
            return Err("Invalid SPI1 cut face tags".into());
        }
        for (face, row) in mesh.faces.iter_mut().zip(tags) {
            face.tags = row.iter().map(|t| t.as_str().into()).collect();
        }
    }
    if let Some(tags) = attrs.placement_tags {
        let count = attrs.placements.ok_or("Missing SPI1 copy count")?;
        if count < 2
            || tags.is_empty()
            || tags.len().checked_mul(count) != Some(mesh.faces.len())
            || tags.iter().any(|row| {
                row.len() > 2
                    || row
                        .iter()
                        .any(|t| !matches!(t.as_str(), "imported" | "wall" | "cap"))
            })
        {
            return Err("Invalid SPI1 copy tags".into());
        }
        for (face, row) in mesh.faces.iter_mut().zip(tags.iter().cycle()) {
            face.tags = row.iter().map(|t| t.as_str().into()).collect();
        }
    }
    if let Some(count) = attrs.placements {
        use crate::boolean::{check_overlapping_components, OverlapCheck};
        use crate::invariants::MeshInvariants;

        let inv = MeshInvariants::compute(&mesh);
        if count < 2 || count != inv.components || !inv.is_valid_solid()
            || !matches!(check_overlapping_components(&mesh), OverlapCheck::Clear)
        {
            return Err("Invalid SPI1 copy placements".into());
        }
        mesh.placement_count = count;
    }
    if attrs.preserve_winding {
        mesh.intents.insert("studio:reverse-winding".into());
    }
    Ok(mesh)
}
