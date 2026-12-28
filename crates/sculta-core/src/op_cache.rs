//! Memory of finished work, so that re-evaluating a mostly unchanged script is cheap.
//!
//! Three kinds of result are remembered, each under a key derived from content alone: pipe
//! operations, whole-part validation, and pairwise contact checks. Because keys describe inputs
//! completely, an entry can become useless but never wrong, and nothing has to be invalidated.
//!
//! Face operation ids need care. They come from a counter that keeps running, so the same script
//! gets other ids each time. Only equality, order and "is zero" matter to an operation, so
//! [`OpKeyBuilder`] hashes ids by order of first appearance plus their ranking, and [`StoredOp`]
//! keeps what it takes to translate the ids of a remembered result into the current numbering.
//!
//! How a caller uses it, all through [`crate::Scene`]:
//! 1. describe every input with an [`OpKeyBuilder`], then `scene.op_key(builder)`;
//! 2. `scene.cached_op(&key)` answers a hit completely;
//! 3. otherwise `scene.op_mark()`, run the operation, `scene.store_op(key, mark, &result)`.

use crate::analytic::AnalyticSurface;
use crate::boolean::OverlapCheck;
use crate::fasthash::{le_words, FastMap, FastSet};
use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::{GeomHasher, PolyMesh};
use crate::scene::{OpResult, PartChecks};
use crate::spatial::ContactKind;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Arc;

/// An input with more distinct operation ids than this is not worth keying.
const MAX_DISTINCT_IDS: usize = 512;
const MAX_PARTS: usize = 256;
const MAX_CONTACTS: usize = 4096;

/// Collects everything that the result of an operation depends on.
///
/// Feed inputs in a fixed order. Anything that cannot be described calls [`Self::reject`], after
/// which no key comes out and the operation simply runs.
#[derive(Default)]
pub struct OpKeyBuilder {
    hash: GeomHasher,
    ids: Vec<u32>,
    slot_of: FastMap<u32, u32>,
    /// Neighbouring faces mostly share an id, which saves the lookup.
    last: Option<(u32, u32)>,
    rejected: bool,
}

impl OpKeyBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one 64-bit word.
    #[inline]
    pub fn word(&mut self, x: u64) {
        self.hash.word(x);
    }

    /// Add a string together with its length.
    pub fn text(&mut self, s: &str) {
        self.word(s.len() as u64);
        le_words(s.as_bytes()).for_each(|word| self.word(word));
    }

    /// Add a small value by its `Debug` text.
    pub fn debug(&mut self, value: &dyn Debug) {
        self.text(&format!("{value:?}"));
    }

    /// Add the full content of a mesh. A mesh with embedded textures rejects the key.
    pub fn mesh(&mut self, mesh: &PolyMesh) {
        mesh.describe_content(self);
    }

    /// Give up: the operation has an input that cannot be described.
    pub fn reject(&mut self) {
        self.rejected = true;
    }

    /// False once some input was rejected, so callers can stop early.
    #[must_use]
    pub fn is_usable(&self) -> bool {
        !self.rejected
    }

    /// Exact bits of a float.
    #[inline]
    pub(crate) fn float(&mut self, x: f64) {
        self.word(x.to_bits());
    }

    #[inline]
    pub(crate) fn opt_float(&mut self, x: Option<f64>) {
        self.word(u64::from(x.is_some()));
        self.float(x.unwrap_or(0.0));
    }

    #[inline]
    pub(crate) fn opt_u128(&mut self, x: Option<u128>) {
        self.word(u64::from(x.is_some()));
        let x = x.unwrap_or(0);
        self.word(x as u64);
        self.word((x >> 64) as u64);
    }

    #[inline]
    pub(crate) fn point(&mut self, p: Vec3) {
        self.hash
            .words3(p.x.to_bits(), p.y.to_bits(), p.z.to_bits());
    }

    /// Position of `id` in order of first appearance across all inputs so far.
    #[inline]
    pub(crate) fn op_slot(&mut self, id: u32) -> u32 {
        match self.last {
            Some((seen, slot)) if seen == id => slot,
            _ => self.find_slot(id),
        }
    }

    fn find_slot(&mut self, id: u32) -> u32 {
        let next = self.ids.len() as u32;
        let slot = *self.slot_of.entry(id).or_insert(next);
        if slot == next {
            if self.ids.len() == MAX_DISTINCT_IDS {
                self.rejected = true;
                self.slot_of.remove(&id);
                return next;
            }
            self.ids.push(id);
        }
        self.last = Some((id, slot));
        slot
    }

    pub(crate) fn surface(&mut self, surface: &AnalyticSurface) {
        let (kind, points, sizes): (u64, [Vec3; 3], [f64; 2]) = match *surface {
            AnalyticSurface::Plane {
                origin,
                normal,
                ref_dir,
            } => (0, [origin, normal, ref_dir], [0.0; 2]),
            AnalyticSurface::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => (1, [origin, axis, ref_dir], [radius, 0.0]),
            AnalyticSurface::Cone {
                origin,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            } => (2, [origin, axis, ref_dir], [base_radius, semi_angle]),
            AnalyticSurface::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => (3, [center, axis, ref_dir], [radius, 0.0]),
            AnalyticSurface::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => (4, [center, axis, ref_dir], [major_radius, minor_radius]),
        };
        self.word(kind);
        points.into_iter().for_each(|p| self.point(p));
        sizes.into_iter().for_each(|x| self.float(x));
    }

    /// Close the key against the operation counter as it stands before the operation runs.
    pub(crate) fn finish(mut self, counter: u32) -> Option<OpKey> {
        if self.rejected {
            return None;
        }
        let mut sorted = self.ids.clone();
        sorted.sort_unstable();
        self.word(self.ids.len() as u64);
        for i in 0..self.ids.len() {
            let id = self.ids[i];
            let rank = sorted.partition_point(|&other| other < id) as u64;
            // An operation draws its own ids from just above the counter, so an input id up
            // there may meet one of them. Its distance settles whether it does.
            let above = u64::from(id.saturating_sub(counter));
            self.word(rank | (u64::from(id == 0) << 32));
            self.word(above);
        }
        Some(OpKey {
            hash: self.hash.finish(),
            ids: self.ids,
            counter,
        })
    }
}

/// Identity of an operation applied to particular inputs.
pub struct OpKey {
    hash: u128,
    ids: Vec<u32>,
    counter: u32,
}

impl OpKey {
    pub(crate) fn hash(&self) -> u128 {
        self.hash
    }

    pub(crate) fn counter(&self) -> u32 {
        self.counter
    }
}

/// A finished operation in the id numbering of the run that produced it.
pub(crate) struct StoredOp {
    result: OpResult,
    notes: Vec<String>,
    ids: Vec<u32>,
    counter: u32,
    advance: u32,
}

/// A remembered operation translated to the current numbering.
pub(crate) struct Replay {
    pub(crate) result: OpResult,
    pub(crate) counter: u32,
}

impl StoredOp {
    /// `None` when some face id is neither new nor inherited from an input, since such an id
    /// could not be translated later.
    pub(crate) fn new(
        key: OpKey,
        counter_after: u32,
        notes: Vec<String>,
        result: &OpResult,
    ) -> Option<Self> {
        let OpKey { ids, counter, .. } = key;
        let advance = counter_after.checked_sub(counter)?;
        let known: FastSet<u32> = ids.iter().copied().collect();
        let mut last = None;
        for face in &result.0.faces {
            if last != Some(face.op_id) {
                if face.op_id <= counter && !known.contains(&face.op_id) {
                    return None;
                }
                last = Some(face.op_id);
            }
        }
        Some(Self {
            result: result.clone(),
            notes,
            ids,
            counter,
            advance,
        })
    }

    pub(crate) fn notes(&self) -> &[String] {
        &self.notes
    }

    pub(crate) fn size(&self) -> usize {
        self.result.0.heap_estimate()
            + self.ids.len() * std::mem::size_of::<u32>()
            + self.notes.iter().map(String::len).sum::<usize>()
            + std::mem::size_of::<Self>()
    }

    /// Translate the result for the current inputs. `None` means: treat it as a miss.
    pub(crate) fn replay(&self, key: &OpKey) -> Option<Replay> {
        if key.ids.len() != self.ids.len() {
            return None;
        }
        let counter = key.counter.checked_add(self.advance)?;
        let inherited: FastMap<u32, u32> = self
            .ids
            .iter()
            .copied()
            .zip(key.ids.iter().copied())
            .collect();
        let mut result = self.result.clone();
        let mut last = None;
        for face in &mut result.0.faces {
            let old = face.op_id;
            face.op_id = match last {
                Some((from, to)) if from == old => to,
                _ if old > self.counter => key.counter.checked_add(old - self.counter)?,
                _ => *inherited.get(&old)?,
            };
            last = Some((old, face.op_id));
        }
        Some(Replay { result, counter })
    }
}

/// What the validation of a part established. It holds for every part with the same content, so
/// it leaves out the mesh and the name.
#[derive(Clone)]
pub(crate) struct PartFindings {
    /// Results worked out on demand, shared with the parts that they were worked out for.
    pub(crate) checks: Arc<PartChecks>,
    /// Whether the mesh is certified free of self-intersections, and a closed manifold.
    pub(crate) certs: (bool, bool),
    pub(crate) inv: MeshInvariants,
}

type ContactKey = (u128, u128, u64, Option<u64>);

struct Slot {
    op: Arc<StoredOp>,
    size: usize,
    used_at: u64,
}

/// The store itself. Shared between scenes behind a mutex that is never held during real work.
pub(crate) struct OpCache {
    budget: usize,
    size: usize,
    clock: u64,
    ops: FastMap<u128, Slot>,
    /// Validated parts by [`part_key`].
    pub(crate) parts: BoundedMap<u128, PartFindings>,
    pub(crate) contacts: BoundedMap<ContactKey, (ContactKind, f64)>,
}

/// A map for small values that starts over when a new key would exceed its limit.
pub(crate) struct BoundedMap<K, V> {
    entries: FastMap<K, V>,
    limit: usize,
}

impl<K: Eq + Hash, V: Clone> BoundedMap<K, V> {
    fn new(limit: usize) -> Self {
        Self { entries: FastMap::default(), limit }
    }

    pub(crate) fn get(&self, key: &K) -> Option<V> {
        self.entries.get(key).cloned()
    }

    pub(crate) fn put(&mut self, key: K, value: V) {
        if let Some(present) = self.entries.get_mut(&key) {
            *present = value;
            return;
        }
        if self.entries.len() >= self.limit {
            self.entries.clear();
        }
        self.entries.insert(key, value);
    }
}

impl std::fmt::Debug for OpCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpCache")
            .field("ops", &self.ops.len())
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

impl OpCache {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            budget,
            size: 0,
            clock: 0,
            ops: FastMap::default(),
            parts: BoundedMap::new(MAX_PARTS),
            contacts: BoundedMap::new(MAX_CONTACTS),
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    pub(crate) fn op(&mut self, hash: u128) -> Option<Arc<StoredOp>> {
        let now = self.tick();
        let slot = self.ops.get_mut(&hash)?;
        slot.used_at = now;
        Some(Arc::clone(&slot.op))
    }

    /// Whether a result of this size is worth keeping at all.
    pub(crate) fn accepts(&self, size: usize) -> bool {
        size <= self.budget / 2
    }

    pub(crate) fn put_op(&mut self, hash: u128, op: StoredOp) {
        let size = op.size();
        if !self.accepts(size) {
            return;
        }
        let used_at = self.tick();
        let slot = Slot {
            op: Arc::new(op),
            size,
            used_at,
        };
        if let Some(old) = self.ops.insert(hash, slot) {
            self.size -= old.size;
        }
        self.size += size;
        if self.size > self.budget {
            self.evict_oldest();
        }
    }

    /// Drop the operations unused for longest until the rest fit the budget.
    fn evict_oldest(&mut self) {
        let mut by_age: Vec<(u64, u128)> =
            self.ops.iter().map(|(&hash, slot)| (slot.used_at, hash)).collect();
        by_age.sort_unstable();
        for (_, hash) in by_age {
            self.size -= self.ops.remove(&hash).map_or(0, |gone| gone.size);
            if self.size <= self.budget {
                return;
            }
        }
    }
}

/// Content identity of a part together with the arguments its validation depends on.
pub(crate) fn part_key(
    mesh: &PolyMesh,
    strict: bool,
    certs: Option<(bool, bool)>,
    checks: (Option<OverlapCheck>, Option<OverlapCheck>),
    certs_already_stamped: bool,
) -> Option<u128> {
    let mut key = OpKeyBuilder::new();
    key.debug(&(strict, certs, checks, certs_already_stamped));
    key.mesh(mesh);
    // Part content only compares ids with each other, so there is no counter to relate them to.
    key.finish(u32::MAX).map(|key| key.hash())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::invariants::LintOptions;
    use crate::mesh::{Material, Texture};
    use crate::primitives::make_box;
    use crate::Scene;

    fn cached_scene() -> Scene {
        let mut scene = Scene::new();
        scene.enable_op_cache(1 << 20);
        scene
    }

    fn key_of(scene: &Scene, meshes: &[&PolyMesh]) -> Option<OpKey> {
        let mut key = OpKeyBuilder::new();
        meshes.iter().for_each(|mesh| key.mesh(mesh));
        scene.op_key(key)
    }

    /// Stand-in for a boolean: joins `a` and `b`, gives one face a new id, and leaves a note.
    /// Returns whether the answer came from memory.
    fn join(scene: &mut Scene, a: &PolyMesh, b: &PolyMesh) -> (OpResult, bool) {
        let key = key_of(scene, &[a, b]);
        if let Some(hit) = key.as_ref().and_then(|key| scene.cached_op(key)) {
            return (hit, true);
        }
        let mark = scene.op_mark();
        scene.next_op();
        let op = scene.next_op();
        let mut mesh = a.clone();
        mesh.append_mesh(b);
        mesh.faces[0].op_id = op;
        scene.push_note("joined");
        let result = (mesh, None, (Some(OverlapCheck::Clear), None));
        if let Some(key) = key {
            scene.store_op(key, mark, &result);
        }
        (result, false)
    }

    fn boxes(scene: &mut Scene) -> (PolyMesh, PolyMesh) {
        let a = make_box(1.0, 1.0, 1.0, scene.next_op());
        let mut b = make_box(1.0, 2.0, 1.0, scene.next_op());
        b.translate(Vec3::new(5.0, 0.0, 0.0));
        b.faces[2].op_id = 0;
        (a, b)
    }

    #[test]
    fn a_hit_equals_a_real_run_in_the_current_numbering() {
        let (mut plain, mut cached) = (Scene::new(), cached_scene());
        for round in 0..3 {
            let mut seen = Vec::new();
            for scene in [&mut plain, &mut cached] {
                // Uneven gaps between ids must not matter.
                for _ in 0..round {
                    scene.next_op();
                }
                let (a, b) = boxes(scene);
                let (result, hit) = join(scene, &a, &b);
                assert_eq!(hit, scene.has_op_cache() && round > 0);
                seen.push(format!(
                    "{result:?} {:?} {}",
                    scene.take_notes(),
                    scene.next_op()
                ));
            }
            assert_eq!(seen[0], seen[1], "round {round}");
        }
    }

    #[test]
    fn a_hit_after_undo_accounts_for_ids_above_the_counter() {
        let mut scene = cached_scene();
        let (a, b) = boxes(&mut scene);
        let (first, _) = join(&mut scene, &a, &b);
        // Rewind the counter below the inputs' ids: the new ids may now meet theirs.
        let rewound = |cache: bool| {
            let mut s = if cache {
                scene.fresh_with_same_cache()
            } else {
                Scene::new()
            };
            s.next_op();
            join(&mut s, &a, &b)
        };
        let (expected, _) = rewound(false);
        assert_ne!(format!("{expected:?}"), format!("{first:?}"));
        for hit_expected in [false, true] {
            let (got, hit) = rewound(true);
            assert_eq!(hit, hit_expected);
            assert_eq!(format!("{got:?}"), format!("{expected:?}"));
        }
    }

    #[test]
    fn keys_follow_id_order_and_sharing_but_not_values() {
        let scene = cached_scene();
        let hash = |ids: [u32; 3]| {
            let mut mesh = make_box(1.0, 1.0, 1.0, u32::MAX);
            for (face, id) in mesh.faces.iter_mut().zip(ids.into_iter().cycle()) {
                face.op_id = id;
            }
            let mut key = OpKeyBuilder::new();
            key.mesh(&mesh);
            key.finish(1000).unwrap().hash()
        };
        assert!(scene.has_op_cache());
        assert_eq!(hash([1, 2, 3]), hash([10, 200, 999]));
        assert_ne!(hash([1, 2, 3]), hash([2, 1, 3]));
        assert_ne!(hash([1, 2, 3]), hash([1, 2, 2]));
        assert_ne!(hash([1, 2, 3]), hash([0, 2, 3]));
        assert_ne!(hash([1, 2, 1001]), hash([1, 2, 1002]));
    }

    #[test]
    fn undescribable_inputs_have_no_key() {
        let scene = cached_scene();
        let mut mesh = make_box(1.0, 1.0, 1.0, 1);
        mesh.materials.push(Material::default());
        assert!(key_of(&scene, &[&mesh]).is_some());
        assert!(key_of(&Scene::new(), &[&mesh]).is_none());
        mesh.materials[0].emissive_tex = Some(Texture {
            name: String::new(),
            mime: "image/png",
            data: Arc::from([1u8, 2, 3]),
            sampler: [0; 4],
        });
        assert!(key_of(&scene, &[&mesh]).is_none());

        let mut many = PolyMesh::new();
        for id in 0..=MAX_DISTINCT_IDS as u32 {
            assert!(key_of(&scene, &[&many]).is_some(), "{id} ids");
            let mut one = make_box(1.0, 1.0, 1.0, id);
            one.faces.truncate(1);
            many.append_mesh(&one);
        }
        assert!(key_of(&scene, &[&many]).is_none());
    }

    #[test]
    fn results_with_warnings_or_foreign_ids_are_not_kept() {
        let mut scene = cached_scene();
        let (a, b) = boxes(&mut scene);
        for foreign in [false, true] {
            let key = key_of(&scene, &[&a]).unwrap();
            let mark = scene.op_mark();
            scene.next_op();
            let mut mesh = a.clone();
            if foreign {
                mesh.faces[0].op_id = b.faces[0].op_id;
            } else {
                scene.push_warning("careful");
            }
            scene.store_op(key, mark, &(mesh, None, (None, None)));
            let key = key_of(&scene, &[&a]).unwrap();
            assert!(scene.cached_op(&key).is_none());
        }
    }

    #[test]
    fn the_least_recently_used_operation_goes_first() {
        let entry = |scene: &Scene| {
            let mesh = make_box(1.0, 1.0, 1.0, 0);
            let key = key_of(scene, &[&mesh]).unwrap();
            StoredOp::new(key, 0, Vec::new(), &(mesh, None, (None, None))).unwrap()
        };
        let scene = cached_scene();
        let size = entry(&scene).size();
        let mut cache = OpCache::new(3 * size);
        for hash in [1, 2, 3, 2] {
            cache.put_op(hash, entry(&scene));
        }
        assert_eq!(cache.size, 3 * size);
        assert!(cache.op(1).is_some());
        cache.put_op(4, entry(&scene));
        let kept = [1, 2, 3, 4].map(|hash| cache.op(hash).is_some());
        assert_eq!(kept, [true, true, false, true]);

        let mut small = OpCache::new(2 * size - 1);
        small.put_op(1, entry(&scene));
        assert!(small.op(1).is_none());
    }

    #[test]
    fn repeated_parts_and_contacts_match_an_uncached_scene() {
        let (mut plain, mut cached) = (Scene::new(), cached_scene());
        for strict in [false, true] {
            for shift in [0.0, 0.001, 0.0] {
                let mut seen = Vec::new();
                for scene in [&mut plain, &mut cached] {
                    scene.strict_manifold = strict;
                    let mut inside_out = make_box(1.0, 1.0, 1.0, scene.next_op());
                    inside_out.flip_winding();
                    scene.set_part("flipped", inside_out).unwrap();
                    for (name, x) in [("a", 3.0), ("b", 4.0 + shift)] {
                        let mut mesh = make_box(1.0, 1.0, 1.0, scene.next_op());
                        mesh.translate(Vec3::new(x, 0.0, 0.0));
                        scene.set_part(name, mesh).unwrap();
                    }
                    let parts: Vec<_> = scene
                        .part_names()
                        .iter()
                        .map(|name| format!("{:?}", scene.get_part(name).unwrap()))
                        .collect();
                    seen.push((
                        parts,
                        scene.observe(0.0, None).text,
                        serde_json::to_string(&scene.lint(LintOptions::default())).unwrap(),
                    ));
                }
                assert_eq!(seen[0], seen[1], "strict={strict} shift={shift}");
            }
        }
    }
}
