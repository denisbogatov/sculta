//! Read placed authoring attributes in exactly the same order as the SPM stream.
//! Keep large arrays off the bounded JSON-RPC line, as for Studio snapshots.
use super::Scene;
use serde_json::{json, Map, Value};

impl Scene {
    pub fn studio_export(&self, positions: bool) -> Result<Value, String> {
        let mut parts = Map::new();
        let mut counts = Map::new();
        let mut total = 0;
        for node in self.placed_nodes() {
            let mesh = node.world_mesh();
            total += mesh.faces.len();
            if parts.len() >= 128 || total > 20000 || parts.contains_key(node.name) {
                return Err("Invalid Studio export assembly".into());
            }
            if mesh
                .materials
                .iter()
                .any(|m| m.base_color_tex.is_some() || m.emissive_tex.is_some())
            {
                return Err(format!(
                    "{}: embedded texture transfer is unavailable",
                    node.name
                ));
            }
            let pivot = mesh.pivot.as_ref().map(|p| p.resolve(&mesh).to_array());
            let (normals, _) = mesh.compute_corner_normals_flat();
            let normals: Vec<_> = normals.iter().map(|v| v.to_array()).collect();
            let mut uv = Vec::new();
            let mut colors = Vec::new();
            let mut slots = Vec::new();
            let mut sizes = Vec::new();
            let mut tags = Vec::new();
            for f in &mesh.faces {
                if (!f.uvs.is_empty() && f.uvs.len() != f.verts.len())
                    || (!f.colors.is_empty() && f.colors.len() != f.verts.len())
                {
                    return Err(format!("{}: invalid corner data", node.name));
                }
                uv.extend_from_slice(&f.uvs);
                colors.extend_from_slice(&f.colors);
                slots.push(f.mat_id);
                sizes.push(f.verts.len());
                tags.push(f.tags.iter().map(|t| t.as_str()).collect::<Vec<_>>());
            }
            counts.insert(node.name.to_owned(), json!(sizes.len()));
            parts.insert(
                node.name.to_owned(),
                json!({
                    "pivot": pivot, "materials": mesh.materials, "slots": slots,
                    "sizes": sizes, "normals": normals, "uv": uv, "colors": colors, "tags": tags
                }),
            );
            if positions {
                // Transport f64 bits to avoid a second decimal parse before instancing.
                parts.get_mut(node.name).ok_or("Missing source solid")?["vertexBits"] =
                    json!(mesh.verts.iter().map(|p| p.to_array().map(f64::to_bits)).collect::<Vec<_>>());
            }
        }
        let bytes = serde_json::to_vec(&parts).map_err(|e| e.to_string())?;
        if bytes.len() > 32 << 20 {
            return Err("Studio export attributes exceed 32 MiB".into());
        }
        std::fs::write("studio-export.json", bytes).map_err(|e| e.to_string())?;
        Ok(Value::Object(counts))
    }
}
