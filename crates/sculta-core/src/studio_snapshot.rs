//! Private, build-bound Studio state. Never import process permissions or paths.
use super::*;
use crate::{instancing::Trs, mesh::Texture};
use std::collections::HashMap;

#[derive(Serialize, Deserialize)]
struct Image(String, String, Arc<[u8]>, [u16; 4]);
impl Image {
    fn from_ref(t: &Texture) -> Self {
        Self(
            t.name.clone(),
            t.mime.to_string(),
            t.data.clone(),
            t.sampler,
        )
    }
    fn texture(self) -> Result<Texture, String> {
        let mime = match self.1.as_str() {
            "image/png" => "image/png",
            "image/jpeg" => "image/jpeg",
            _ => return Err("Unknown snapshot texture format".into()),
        };
        Ok(Texture {
            name: self.0,
            mime,
            data: self.2,
            sampler: self.3,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct Geometry {
    mesh: Arc<PolyMesh>,
    placements: usize,
    textures: Vec<(usize, Option<Image>, Option<Image>)>,
}
impl Geometry {
    fn decode(mut self) -> Result<Arc<PolyMesh>, String> {
        let mesh = Arc::make_mut(&mut self.mesh);
        mesh.placement_count = self.placements;
        for (i, color, light) in self.textures {
            let mat = mesh.materials.get_mut(i).ok_or("Missing material")?;
            mat.base_color_tex = color.map(Image::texture).transpose()?;
            mat.emissive_tex = light.map(Image::texture).transpose()?;
        }
        Ok(self.mesh)
    }
}
#[derive(Default)]
struct Pool {
    ids: HashMap<*const PolyMesh, usize>,
    geometry: Vec<Geometry>,
}
impl Pool {
    fn add(&mut self, m: &Arc<PolyMesh>) -> usize {
        *self.ids.entry(Arc::as_ptr(m)).or_insert_with(|| {
            let i = self.geometry.len();
            let textures = m
                .materials
                .iter()
                .enumerate()
                .filter_map(|(j, mat)| {
                    let c = mat.base_color_tex.as_ref().map(Image::from_ref);
                    let l = mat.emissive_tex.as_ref().map(Image::from_ref);
                    (c.is_some() || l.is_some()).then_some((j, c, l))
                })
                .collect();
            self.geometry.push(Geometry {
                mesh: m.clone(),
                placements: m.placement_count,
                textures,
            });
            i
        })
    }
}
#[derive(Serialize, Deserialize)]
struct Instance(
    String,
    usize,
    Trs,
    Option<String>,
    Option<Arc<str>>,
    Option<usize>,
    usize,
);
#[derive(Serialize, Deserialize)]
struct Frame {
    boolean_approximate: bool,
    parts: BTreeMap<String, (usize, MeshInvariants, (bool, bool))>,
    part_groups: BTreeMap<String, String>,
    group_pivots: BTreeMap<String, Pivot>,
    group_frames: Arc<crate::import::GroupFrames>,
    #[serde(default)]
    cameras: Vec<SceneCamera>,
    #[serde(default)]
    lights: Vec<SceneLight>,
    instances: BTreeMap<String, Vec<Instance>>,
    scalars: BTreeMap<String, f64>,
    consumed_operands: BTreeSet<String>,
    part_order: Vec<String>,
    op_counter: u32,
    unit: Unit,
    export_settings: ExportSettings,
    saved_seq: u64,
}
impl Frame {
    fn encode(s: SceneSnapshot, p: &mut Pool) -> Self {
        let SceneSnapshot {
            boolean_approximate,
            parts,
            part_groups,
            group_pivots,
            group_frames,
            cameras,
            lights,
            instances,
            scalars,
            consumed_operands,
            part_order,
            op_counter,
            unit,
            export_settings,
            saved_seq,
        } = s;
        let parts = parts
            .into_iter()
            .map(|(k, v)| (k, (p.add(&v.mesh), v.inv.clone(), v.certs)))
            .collect();
        let instances = instances
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    v.into_iter()
                        .map(|i| {
                            Instance(
                                i.name,
                                p.add(&i.mesh),
                                i.trs,
                                i.group,
                                i.source,
                                i.captured.upgrade().map(|m| p.add(&m)),
                                i.original_count,
                            )
                        })
                        .collect(),
                )
            })
            .collect();
        Self {
            boolean_approximate,
            parts,
            part_groups,
            group_pivots,
            group_frames,
            cameras,
            lights,
            instances,
            scalars,
            consumed_operands,
            part_order,
            op_counter,
            unit,
            export_settings,
            saved_seq,
        }
    }
    fn decode(self, meshes: &[Arc<PolyMesh>]) -> Result<SceneSnapshot, String> {
        let Self {
            boolean_approximate,
            parts,
            part_groups,
            group_pivots,
            group_frames,
            cameras,
            lights,
            instances,
            scalars,
            consumed_operands,
            part_order,
            op_counter,
            unit,
            export_settings,
            saved_seq,
        } = self;
        let mesh = |i: usize| meshes.get(i).cloned().ok_or("Unknown snapshot mesh");
        let mut restored = BTreeMap::new();
        for (k, (i, inv, certs)) in parts {
            restored.insert(
                k,
                Arc::new(CachedPart::new(mesh(i)?, inv, certs, None, None)),
            );
        }
        let mut sets = BTreeMap::new();
        for (k, rows) in instances {
            let mut values = Vec::new();
            for Instance(name, i, trs, group, source, captured, original_count) in rows {
                values.push(SceneInstance {
                    name,
                    mesh: mesh(i)?,
                    source,
                    original_count,
                    captured: captured
                        .map(|id| mesh(id).map(|m| Arc::downgrade(&m)))
                        .transpose()?
                        .unwrap_or_default(),
                    trs,
                    group,
                });
            }
            sets.insert(k, values);
        }
        Ok(SceneSnapshot {
            boolean_approximate,
            parts: restored,
            part_groups,
            group_pivots,
            group_frames,
            cameras,
            lights,
            instances: sets,
            scalars,
            consumed_operands,
            part_order,
            op_counter,
            unit,
            export_settings,
            saved_seq,
        })
    }
}
#[derive(Serialize, Deserialize)]
struct State {
    current: Frame,
    undo: Vec<Frame>,
    named: BTreeMap<String, Frame>,
    geometry: Vec<Geometry>,
    revision: u64,
    rendered: u64,
    exported: u64,
    assets: BTreeMap<String, Vec<u8>>,
    notes: Vec<String>,
    warnings: Vec<String>,
    #[serde(default)]
    seam_warnings: Vec<String>,
}

// Preserve serde's exact float and attribute handling. The header still holds
// the complete history, but independent geometry blocks can run concurrently.
// Blocks stay in pool order, so all frame and captured-instance IDs are stable.
const MAGIC: &[u8] = b"SCS1";
const BLOCKS: usize = 16;

fn map_blocks<T: Sync, R: Send>(
    blocks: &[T],
    f: impl Fn(&T) -> Result<R, serde_json::Error> + Sync,
) -> Result<Vec<R>, String> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let workers = std::env::var("PROPC_CPU_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(available)
        .min(available)
        .min(4);
    let band = blocks.len().div_ceil(workers);
    let run = |batch: &[T]| {
        batch
            .iter()
            .map(&f)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())
    };
    std::thread::scope(|scope| {
        let (first, rest) = blocks.split_at(band);
        let mut jobs = Vec::new();
        for batch in rest.chunks(band) {
            let run = &run;
            jobs.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || run(batch))
                    .map_err(|e| e.to_string())?,
            );
        }
        let mut values = run(first)?;
        for job in jobs {
            values.extend(job.join().map_err(|_| "Snapshot thread failed")??);
        }
        Ok(values)
    })
}

impl State {
    fn encode(mut self) -> Result<Vec<u8>, String> {
        if self.geometry.len() < 2
            || self
                .geometry
                .iter()
                .map(|g| g.mesh.faces.len())
                .sum::<usize>()
                < 4096
        {
            return serde_json::to_vec(&self).map_err(|e| e.to_string());
        }
        let geometry = std::mem::take(&mut self.geometry);
        let groups: Vec<_> = geometry.chunks(geometry.len().div_ceil(BLOCKS)).collect();
        let blocks = map_blocks(&groups, |g| serde_json::to_vec(g))?;
        let header = serde_json::to_vec(&self).map_err(|e| e.to_string())?;
        let mut bytes = Vec::with_capacity(
            5 + header.len() + blocks.iter().map(|b| b.len() + 4).sum::<usize>(),
        );
        bytes.extend_from_slice(MAGIC);
        bytes.push(blocks.len() as u8);
        for block in blocks {
            let size = u32::try_from(block.len()).map_err(|_| "Snapshot block too large")?;
            bytes.extend_from_slice(&size.to_le_bytes());
            bytes.extend_from_slice(&block);
        }
        bytes.extend_from_slice(&header);
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        let Some(payload) = bytes.strip_prefix(MAGIC) else {
            return serde_json::from_slice(bytes).map_err(|e| e.to_string());
        };
        let invalid = "Invalid snapshot blocks";
        let (&count, mut tail) = payload.split_first().ok_or(invalid)?;
        if !(1..=BLOCKS).contains(&(count as usize)) {
            return Err(invalid.into());
        }
        let mut blocks = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let (size, rest) = tail.split_first_chunk::<4>().ok_or(invalid)?;
            let (block, next) = rest
                .split_at_checked(u32::from_le_bytes(*size) as usize)
                .ok_or(invalid)?;
            blocks.push(block);
            tail = next;
        }
        let mut state: Self = serde_json::from_slice(tail).map_err(|e| e.to_string())?;
        if !state.geometry.is_empty() {
            return Err(invalid.into());
        }
        let groups = map_blocks(&blocks, |b| serde_json::from_slice::<Vec<Geometry>>(b))?;
        state.geometry = groups.into_iter().flatten().collect();
        Ok(state)
    }
}

impl Scene {
    pub fn studio_save(&self) -> Result<Vec<u8>, String> {
        let mut pool = Pool::default();
        let mut frame = |s: Arc<SceneSnapshot>| Frame::encode(Arc::unwrap_or_clone(s), &mut pool);
        let state = State {
            current: frame(self.capture_snapshot()),
            undo: self
                .history
                .undo_stack
                .iter()
                .cloned()
                .map(&mut frame)
                .collect(),
            named: self
                .history
                .snapshots
                .iter()
                .map(|(k, v)| (k.clone(), frame(v.clone())))
                .collect(),
            geometry: pool.geometry,
            revision: self.revision,
            rendered: self.last_rendered_rev,
            exported: self.last_exported_rev,
            assets: self.assets.clone(),
            notes: self.query_notes.clone(),
            warnings: self.eval_warnings.clone(),
            seam_warnings: self.subsurf_seam_warnings.clone(),
        };
        state.encode()
    }
    pub fn studio_open(&mut self, bytes: &[u8]) -> Result<(), String> {
        let state = State::decode(bytes)?;
        let meshes = state
            .geometry
            .into_iter()
            .map(Geometry::decode)
            .collect::<Result<Vec<_>, _>>()?;
        let current = state.current.decode(&meshes)?;
        let mut history = SceneHistory::default();
        for f in state.undo {
            history.undo_stack.push(Arc::new(f.decode(&meshes)?));
        }
        for (k, f) in state.named {
            history.snapshots.insert(k, Arc::new(f.decode(&meshes)?));
        }
        self.restore_snapshot(Arc::new(current));
        self.history = Box::new(history);
        self.revision = state.revision;
        self.last_rendered_rev = state.rendered;
        self.last_exported_rev = state.exported;
        self.assets = state.assets;
        self.query_notes = state.notes;
        self.eval_warnings = state.warnings;
        self.subsurf_seam_warnings = state.seam_warnings;
        Ok(())
    }
}
