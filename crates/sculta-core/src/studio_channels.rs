//! Native channel fingerprints for the Studio revision envelope.
//! The journal is authoritative. These values only detect changes on replay.
use super::{GeomHasher, PolyMesh};
use serde::Serialize;

fn metadata(hash: &mut GeomHasher, value: &impl Serialize) -> Result<(), String> {
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    payload(hash, &bytes);
    Ok(())
}

fn payload(hash: &mut GeomHasher, bytes: &[u8]) {
    hash.word(bytes.len() as u64);
    for chunk in bytes.chunks(8) {
        let mut word = [0; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        hash.word(u64::from_le_bytes(word));
    }
}

impl PolyMesh {
    pub fn studio_channels(&self, group: Option<&str>) -> Result<serde_json::Value, String> {
        let mut hierarchy = GeomHasher::new();
        metadata(&mut hierarchy, &(group, &self.pivot))?;
        let mut material = GeomHasher::new();
        metadata(
            &mut material,
            &(
                &self.materials,
                self.smooth_angle_deg,
                self.weighted_normals,
                &self.render_meta,
            ),
        )?;
        // The upstream Material serializer explicitly skips both image slots.
        for slot in &self.materials {
            for image in [&slot.base_color_tex, &slot.emissive_tex] {
                material.word(image.is_some() as u64);
                if let Some(t) = image {
                    metadata(&mut material, &(&t.name, t.mime, t.sampler))?;
                    payload(&mut material, t.data.as_ref());
                }
            }
        }
        let mut uv = GeomHasher::new();
        for (i, f) in self.faces.iter().enumerate() {
            if !f.tags.is_empty() {
                hierarchy.word(i as u64);
                hierarchy.word(f.tags.len() as u64);
                for tag in &f.tags {
                    payload(&mut hierarchy, tag.as_str().as_bytes());
                }
            }
            if f.mat_id != 0 || !f.colors.is_empty() {
                material.word(i as u64);
                material.word(f.mat_id.into());
                material.word(f.colors.len() as u64);
            }
            for v in f.colors.iter().flatten() {
                material.word(v.to_bits().into());
            }
            if f.uvs.is_empty() {
                continue;
            }
            uv.word(i as u64);
            uv.word(f.uvs.len() as u64);
            for v in f.uvs.iter().flatten() {
                uv.word(v.to_bits().into());
            }
        }
        Ok(serde_json::json!({
            "materials": format!("{:032x}", material.finish()),
            "uv": format!("{:032x}", uv.finish()),
            "hierarchy": format!("{:032x}", hierarchy.finish()),
        }))
    }
}
