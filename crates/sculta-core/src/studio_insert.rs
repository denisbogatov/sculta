// Private Sculta overlay. Resolve identities before constructing the destination frame.
// The host verifies pinned frames, unit/basis, display labels, grants and dependencies.
// Preserve per-face ownership order. Never derive parts from the draw manifest.
use super::MAX_ELEMENTS;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct InsertMap {
    root: String,
    parts: Vec<(String, String, String)>, // source, destination, destination parent
    // Indices of non-mesh structural nodes within parts, excluding the new root.
    structural: Vec<usize>,
    face_owners: Vec<usize>,
    points: Vec<(u64, u64)>,
    faces: Vec<(u64, u64)>,
    next_point: u64,
    next_face: u64,
}

struct Components<'a> {
    ids: &'a [u64],
    next: u64,
}
struct Objects<'a> {
    owners: &'a [String],
    structural: BTreeSet<String>,
    parents: BTreeMap<String, Option<String>>,
    points: Components<'a>,
    faces: Components<'a>,
}

fn append(old: Components<'_>, source: Components<'_>) -> Result<(Vec<(u64, u64)>, u64), String> {
    use crate::boundary::ComponentRemap;
    let n = old.ids.len();
    let count = n
        .checked_add(source.ids.len())
        .filter(|&n| n <= MAX_ELEMENTS)
        .ok_or("Scene exceeds the editable component budget")?;
    if source.next >= 1u64 << 53 || source.ids.is_empty() {
        return Err("Missing source components".into());
    }
    // Validate the source counter even when source IDs start at zero in every copy.
    ComponentRemap::new(source.ids.len(), 0, &[])?.labels(Some(source.ids), Some(source.next))?;
    let retained = (0..n).map(|i| (i, i)).collect::<Vec<_>>();
    let (all, next) =
        ComponentRemap::new(n, count, &retained)?.labels(Some(old.ids), Some(old.next))?;
    if next > (1u64 << 53) - 1 {
        return Err("Scene IDs exceed the journal range".into());
    }
    Ok((
        source
            .ids
            .iter()
            .copied()
            .zip(all[n..].iter().copied())
            .collect(),
        next,
    ))
}

impl Objects<'_> {
    fn check(&self) -> Result<(), String> {
        if self.owners.len() != self.faces.ids.len()
            || self.owners.len() > MAX_ELEMENTS
            || self.parents.len() > MAX_ELEMENTS
        {
            return Err("Invalid face owners".into());
        }
        let mut done = BTreeSet::new();
        let mut path = BTreeSet::new();
        let owners = self.owners.iter().collect::<BTreeSet<_>>();
        if owners.len() + self.structural.len() != self.parents.len()
            || self
                .structural
                .iter()
                .any(|k| owners.contains(k) || !self.parents.contains_key(k))
        {
            return Err("Incomplete part membership".into());
        }
        for name in owners {
            if name.is_empty() || name.len() > 1024 {
                return Err("Invalid source part".into());
            }
            let mut item = name;
            while !done.contains(item) {
                if !path.insert(item) {
                    return Err("Circular part hierarchy".into());
                }
                match self
                    .parents
                    .get(item)
                    .ok_or("Missing parent in the saved frame")?
                {
                    Some(p) => item = p,
                    None => break,
                }
            }
            done.extend(std::mem::take(&mut path));
        }
        if done.len() != self.parents.len() {
            return Err("Unreachable structural node".into());
        }
        Ok(())
    }
}

fn insert_map(
    operation: u128,
    target: Objects<'_>,
    source: Objects<'_>,
) -> Result<InsertMap, String> {
    target.check()?;
    source.check()?;
    let root = format!("Instance{operation:032x}");
    if operation == 0 || target.parents.contains_key(&root) {
        return Err("Reserved instance name or reused operation".into());
    }
    let names = source
        .parents
        .keys()
        .enumerate()
        .map(|(i, k)| (k, i))
        .collect::<BTreeMap<_, _>>();
    let key = |i: usize| format!("{root}_{i}");
    let mut parts = Vec::with_capacity(names.len());
    for (name, parent) in &source.parents {
        let id = key(names[name]);
        if target.parents.contains_key(&id) {
            return Err("Reserved scene part ID".into());
        }
        let parent = parent
            .as_ref()
            .map_or_else(|| root.clone(), |p| key(names[p]));
        parts.push((name.clone(), id, parent));
    }
    let structural = source.structural.iter().map(|name| names[name]).collect();
    let face_owners = source.owners.iter().map(|k| names[k]).collect();
    let (points, next_point) = append(target.points, source.points)?;
    let (faces, next_face) = append(target.faces, source.faces)?;
    Ok(InsertMap {
        root,
        parts,
        structural,
        face_owners,
        points,
        faces,
        next_point,
        next_face,
    })
}
// Issuance counters live outside the branch cursor. For explicit Redo use
// the original predecessor map and verify its ledger entry separately.
fn issue(
    operation: u128,
    mut target: Objects<'_>,
    source: Objects<'_>,
    counters: [u64; 2],
) -> Result<InsertMap, String> {
    for (record, floor) in [
        (&mut target.points, counters[0]),
        (&mut target.faces, counters[1]),
    ] {
        if floor < record.next || floor >= (1u64 << 53) {
            return Err("Stale scene reservation".into());
        }
        crate::boundary::ComponentRemap::new(record.ids.len(), 0, &[])?
            .labels(Some(record.ids), Some(record.next))?;
        record.next = floor;
    }
    let count = [
        source.points.ids.len() as u64,
        source.faces.ids.len() as u64,
    ];
    let map = insert_map(operation, target, source)?;
    if [map.next_point, map.next_face] != [counters[0] + count[0], counters[1] + count[1]] {
        return Err("Incomplete scene allocation".into());
    }
    Ok(map)
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Snapshot {
    owners: Vec<String>,
    structural: Vec<String>,
    parents: Vec<(String, Option<String>)>,
    points: Vec<u64>,
    faces: Vec<u64>,
    next_point: u64,
    next_face: u64,
}

impl Snapshot {
    fn objects(&self) -> Result<Objects<'_>, String> {
        let parents = self.parents.iter().cloned().collect::<BTreeMap<_, _>>();
        let structural = self.structural.iter().cloned().collect::<BTreeSet<_>>();
        if parents.len() != self.parents.len()
            || structural.len() != self.structural.len()
            || parents
                .keys()
                .any(|key| key.trim().is_empty() || key.len() > 1024)
            || self.points.len() > MAX_ELEMENTS
            || self.faces.len() > MAX_ELEMENTS
        {
            return Err("Invalid scene membership".into());
        }
        Ok(Objects {
            owners: &self.owners,
            parents,
            structural,
            points: Components {
                ids: &self.points,
                next: self.next_point,
            },
            faces: Components {
                ids: &self.faces,
                next: self.next_face,
            },
        })
    }
}

// The host supplies the authenticated issuance prefix, including undone entries.
// Redo must supply the original prefix and match its previously committed map.
#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Reservation {
    operation: String,
    parts: usize,
    next_point: u64,
    next_face: u64,
}

fn operation_id(value: &str) -> Result<u128, String> {
    if value.len() != 32
        || !value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        return Err("Expected a lowercase 128-bit insertion ID".into());
    }
    u128::from_str_radix(value, 16)
        .ok()
        .filter(|&id| id != 0)
        .ok_or("Reserved insertion ID".into())
}

pub(super) fn plan(
    operation: String,
    target: Snapshot,
    source: Snapshot,
    prefix: Vec<Reservation>,
) -> Result<serde_json::Value, String> {
    let (floor, prior) = ledger_prefix(&operation, &prefix)?;
    if prior.is_some() {
        return Err("Stale or duplicate scene reservation".into());
    }
    let map = preview(&operation, &target, &source, floor)?;
    serde_json::to_value(map).map_err(|e| e.to_string())
}

fn ledger_prefix<'a>(
    operation: &str,
    ledger: &'a [Reservation],
) -> Result<([u64; 2], Option<&'a Reservation>), String> {
    operation_id(operation)?;
    let mut previous = [0; 2];
    let mut found = None;
    let mut used = BTreeSet::new();
    for row in ledger {
        let prior = operation_id(&row.operation)?;
        if !used.insert(prior)
            || row.parts == 0
            || row.parts > MAX_ELEMENTS
            || row.next_point <= previous[0]
            || row.next_face <= previous[1]
            || row.next_point >= 1u64 << 53
            || row.next_face >= 1u64 << 53
        {
            return Err("Stale or duplicate scene reservation".into());
        }
        if row.operation == operation {
            found = Some((previous, Some(row)));
        }
        previous = [row.next_point, row.next_face];
    }
    Ok(found.unwrap_or((previous, None)))
}

fn preview(
    operation: &str,
    target: &Snapshot,
    source: &Snapshot,
    previous: [u64; 2],
) -> Result<InsertMap, String> {
    let id = operation_id(operation)?;
    let floors = [
        previous[0].max(target.next_point),
        previous[1].max(target.next_face),
    ];
    let target = target.objects()?;
    let source = source.objects()?;
    if target.parents.len() + source.parents.len() + 1 > MAX_ELEMENTS {
        return Err("Scene exceeds the editable object budget".into());
    }
    issue(id, target, source, floors)
}

// Apply only the identity and hierarchy portion of the transaction. The host
// supplies the ledger independently of the branch cursor and verifies the
// source and predecessor receipts before requesting a replay.
pub(super) fn compose(
    operation: String,
    mut target: Snapshot,
    source: Snapshot,
    ledger: Vec<Reservation>,
    replay: Option<InsertMap>,
) -> Result<serde_json::Value, String> {
    let (prefix, saved) = ledger_prefix(&operation, &ledger)?;
    let mapping = preview(&operation, &target, &source, prefix)?;
    let reservation = Reservation {
        operation,
        parts: mapping.parts.len(),
        next_point: mapping.next_point,
        next_face: mapping.next_face,
    };
    match (saved, replay) {
        (None, None) => {}
        (Some(row), Some(expected)) if *row == reservation && expected == mapping => {}
        _ => return Err("Missing or changed insertion receipt".into()),
    }
    attach(&mut target, &mapping)?;
    Ok(
        serde_json::json!({"mapping":mapping, "after":target, "reservation":reservation,
        "replayed":saved.is_some()}),
    )
}

fn attach(target: &mut Snapshot, mapping: &InsertMap) -> Result<(), String> {
    target.parents.push((mapping.root.clone(), None));
    target.structural.push(mapping.root.clone());
    for (_, id, parent) in &mapping.parts {
        target.parents.push((id.clone(), Some(parent.clone())));
    }
    target.structural.extend(
        mapping
            .structural
            .iter()
            .map(|&i| mapping.parts[i].1.clone()),
    );
    target.owners.extend(
        mapping
            .face_owners
            .iter()
            .map(|&i| mapping.parts[i].1.clone()),
    );
    target
        .points
        .extend(mapping.points.iter().map(|&(_, id)| id));
    target.faces.extend(mapping.faces.iter().map(|&(_, id)| id));
    target.next_point = mapping.next_point;
    target.next_face = mapping.next_face;
    target.objects()?.check()?;
    Ok(())
}

#[derive(Deserialize)]
#[serde(tag = "action", deny_unknown_fields)]
pub(super) enum Step {
    Add {
        operation: String,
        source: Box<Snapshot>,
        mapping: Box<InsertMap>,
        prototypes: Option<Vec<Prototype>>,
    },
    Place {
        operation: String,
        root: String,
        offset_mm: [f64; 3],
    },
    Undo {
        operation: String,
    },
    Redo {
        operation: String,
    },
}

struct Mark {
    parents: usize,
    structural: usize,
    points: usize,
    faces: usize,
    next_point: u64,
    next_face: u64,
}

impl Snapshot {
    fn mark(&self) -> Mark {
        Mark {
            parents: self.parents.len(),
            structural: self.structural.len(),
            points: self.points.len(),
            faces: self.faces.len(),
            next_point: self.next_point,
            next_face: self.next_face,
        }
    }
    fn restore(&mut self, mark: &Mark) {
        self.parents.truncate(mark.parents);
        self.structural.truncate(mark.structural);
        self.points.truncate(mark.points);
        self.faces.truncate(mark.faces);
        self.owners.truncate(mark.faces);
        self.next_point = mark.next_point;
        self.next_face = mark.next_face;
    }
}

// Object selection changes are not modeling steps. The host resolves display
// IDs to the pinned hierarchy and verifies visibility and locks separately.
#[derive(Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct ObjectPick {
    members: Vec<String>,
    active: Option<String>,
}

impl ObjectPick {
    fn validate(&self, frame: &Snapshot) -> Result<(), String> {
        let mut available = frame
            .parents
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<BTreeSet<_>>();
        if self.members.last() != self.active.as_ref()
            || self
                .members
                .iter()
                .any(|name| !available.remove(name.as_str()))
        {
            return Err("Missing, duplicate or inactive scene selection".into());
        }
        Ok(())
    }
    fn inserted(mapping: &InsertMap) -> Self {
        Self {
            members: vec![mapping.root.clone()],
            active: Some(mapping.root.clone()),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Picks {
    initial: ObjectPick,
    // At most the last explicit pick before a step, or at the saved cursor.
    changes: Vec<(usize, ObjectPick)>,
    saved: ObjectPick,
}

// The authenticated ledger includes ancestors and abandoned branches. Each Add
// consumes the next suffix entry. Undo and Redo only move the live cursor.
// Absolute Studio-space translation from the issued pose. Undo and redo never
// integrate floating-point deltas or take a fresh copy of the donor.
struct Placement {
    root: String,
    before: [f64; 3],
    after: [f64; 3],
    prior_pick: Option<ObjectPick>,
}

fn place_pick(root: &str) -> ObjectPick {
    ObjectPick {
        members: vec![root.to_owned()],
        active: Some(root.to_owned()),
    }
}

pub(super) fn restore_branch(
    mut base: Snapshot,
    ledger: Vec<Reservation>,
    inherited: usize,
    steps: Vec<Step>,
    expected: Snapshot,
    originals: Option<Vec<Prototype>>,
    picks: Option<Picks>,
    join: bool,
) -> Result<serde_json::Value, String> {
    if steps.is_empty() || steps.len() > MAX_ELEMENTS || inherited >= ledger.len() {
        return Err("Missing scene branch history".into());
    }
    ledger_prefix(&ledger[inherited].operation, &ledger)?;
    let original = originals.map(|items| decode(&base, items)).transpose()?;
    let mut next = inherited;
    let mut live = Vec::new();
    let mut redo = Vec::new();
    let mut poses = BTreeMap::<String, [f64; 3]>::new();
    let mut history = Vec::<(String, Option<Placement>)>::new();
    let mut undone = Vec::new();
    let mut identifiers: BTreeSet<String> = ledger.iter().map(|r| r.operation.clone()).collect();
    let count = steps.len();
    let (mut current, changes, saved) = match picks {
        Some(p) => {
            p.initial.validate(&base)?;
            (Some(p.initial), p.changes, Some(p.saved))
        }
        None => (None, Vec::new(), None),
    };
    let mut changes = changes.into_iter().peekable();
    for (index, step) in steps.into_iter().enumerate() {
        if changes.peek().is_some_and(|(at, _)| *at == index) {
            let (_, pick) = changes.next().unwrap();
            pick.validate(&base)?;
            current = Some(pick);
        }
        match step {
            Step::Add {
                operation,
                source,
                mapping,
                prototypes,
            } => {
                let row = ledger.get(next).ok_or("Missing insertion reservation")?;
                let prefix = if next == 0 {
                    [0; 2]
                } else {
                    [ledger[next - 1].next_point, ledger[next - 1].next_face]
                };
                if row.operation != operation
                    || row.parts != mapping.parts.len()
                    || row.next_point != mapping.next_point
                    || row.next_face != mapping.next_face
                    || preview(&operation, &base, &source, prefix)? != *mapping
                {
                    return Err("Changed insertion history".into());
                }
                let mark = base.mark();
                attach(&mut base, &mapping)?;
                if original.is_some() != prototypes.is_some() {
                    return Err("Missing or unexpected scene geometry".into());
                }
                let solids = prototypes.map(|items| decode(&source, items)).transpose()?;
                let previous = current
                    .as_mut()
                    .map(|p| std::mem::replace(p, ObjectPick::inserted(&mapping)));
                history.push((operation.clone(), None));
                undone.clear();
                poses.insert(mapping.root.clone(), [0.; 3]);
                live.push((operation, mapping, mark, solids, previous));
                next += 1;
                redo.clear();
            }
            Step::Place {
                operation,
                root,
                offset_mm,
            } => {
                operation_id(&operation)?;
                let pose = poses.get_mut(&root).ok_or("Missing insertion root")?;
                if !identifiers.insert(operation.clone())
                    || current.as_ref() != Some(&place_pick(&root))
                    || offset_mm
                        .iter()
                        .any(|v| !v.is_finite() || v.abs() > 100_000.)
                    || *pose == offset_mm
                {
                    return Err("Invalid instance placement or selection".into());
                }
                let before = std::mem::replace(pose, offset_mm);
                let prior_pick = current.replace(place_pick(&root));
                history.push((
                    operation,
                    Some(Placement {
                        root,
                        before,
                        after: offset_mm,
                        prior_pick,
                    }),
                ));
                undone.clear();
                redo.clear();
            }
            Step::Undo { operation } => {
                let (id, mut movement) = history.pop().ok_or("Empty scene history")?;
                if id != operation {
                    return Err("Stale scene undo".into());
                }
                if let Some(ref mut pose) = movement {
                    *poses.get_mut(&pose.root).ok_or("Missing placement root")? = pose.before;
                    current = pose.prior_pick.take();
                    undone.push((id, movement));
                    continue;
                }
                undone.push((id, None));
                let mut entry = live.pop().ok_or("No insertion to undo")?;
                if entry.0 != operation {
                    return Err("Stale insertion undo".into());
                }
                poses.remove(&entry.1.root);
                base.restore(&entry.2);
                current = entry.4.take();
                redo.push(entry);
            }
            Step::Redo { operation } => {
                let (id, mut movement) = undone.pop().ok_or("Empty scene redo")?;
                if id != operation {
                    return Err("Stale scene redo".into());
                }
                if let Some(ref mut pose) = movement {
                    *poses.get_mut(&pose.root).ok_or("Missing placement root")? = pose.after;
                    pose.prior_pick = current.replace(place_pick(&pose.root));
                    history.push((id, movement));
                    continue;
                }
                history.push((id, None));
                let mut entry = redo.pop().ok_or("No insertion to redo")?;
                if entry.0 != operation {
                    return Err("Stale insertion redo".into());
                }
                // LIFO restores only the validated suffix of this exact predecessor.
                attach(&mut base, &entry.1)?;
                poses.insert(entry.1.root.clone(), [0.; 3]);
                entry.4 = current
                    .as_mut()
                    .map(|p| std::mem::replace(p, ObjectPick::inserted(&entry.1)));
                live.push(entry);
            }
        }
    }
    if next != ledger.len() || base != expected {
        return Err("Scene branch disagrees with saved membership or reservations".into());
    }
    if let Some((at, pick)) = changes.next() {
        if at != count || changes.next().is_some() {
            return Err("Out-of-order scene selection".into());
        }
        pick.validate(&base)?;
        current = Some(pick);
    }
    if current != saved {
        return Err("Saved scene selection changed".into());
    }
    let mut result = serde_json::json!({"live":live.iter().map(|x| &x.0).collect::<Vec<_>>(),
        "lastRoot":live.last().map(|x| &x.1.root),"redo":undone.last().map(|x| &x.0),
        "reserved":ledger.last()});
    if let Some(pick) = current {
        result["selection"] = serde_json::to_value(pick).map_err(|e| e.to_string())?;
    }
    // Materialize the final cursor only. Retired entries keep their reservations
    // but never introduce geometry into the reopened child.
    if let Some(original) = original {
        let mut packed = join.then(|| PackedScene::new(&base));
        let mut scene = crate::Scene::new();
        for (name, (mesh, ..)) in &original {
            scene
                .set_part(name.clone(), mesh.clone())
                .map_err(|e| e.to_string())?;
        }
        let mut batches = Vec::with_capacity(live.len());
        for (_, map, _, solids, _) in &live {
            batches.push(insert_into(
                &mut scene,
                map,
                solids.as_ref().ok_or("Missing insertion geometry")?,
                packed.as_mut(),
                poses[&map.root],
            )?);
        }
        if scene.part_names().len() != original.len() {
            return Err("Changed base scene membership".into());
        }
        for (id, (mesh, pt, fc, normals, flags, _)) in &original {
            if let Some(pack) = &mut packed {
                pack.add(id, mesh, pt, fc, normals.as_deref(), flags.as_deref())?;
            }
            let part = scene.get_part(id).map_err(|e| e.to_string())?;
            if !unchanged(part, mesh) {
                return Err("Changed base scene prototype".into());
            }
        }
        if let Some(pack) = packed {
            result["assembly"] = serde_json::to_value(pack.finish()?).map_err(|e| e.to_string())?;
        }
        result["instances"] = serde_json::Value::Array(batches);
    }
    Ok(result)
}

// A detached instance batch. The caller supplies only decoded, neutral source
// solids in the same pinned basis as the destination. Unsupported layers must
// not be stripped to make an operand fit this schema.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Prototype {
    #[serde(skip_serializing_if = "Option::is_none")]
    vertex_bits: Option<Vec<[u64; 3]>>,
    part: String,
    points: Vec<u64>,
    faces: Vec<u64>,
    mesh: super::SelectionMesh,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<Vec<Vec<String>>>,
    uv: Option<Vec<Vec<[f32; 2]>>>,
    colors: Option<Vec<Vec<[f32; 4]>>>,
    normals: Option<Vec<Vec<[f32; 3]>>>,
    flags: Option<Vec<Vec<u32>>>,
}

// Preserve global point order, not first face-use order. Polygon corner data
// follows AssemblyOrder even when two parts alternate in the source buffer.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Assembly {
    mesh: super::SelectionMesh,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<Vec<Vec<String>>>,
    uv: Option<Vec<[f32; 2]>>,
    colors: Option<Vec<[f32; 4]>>,
    normals: Option<Vec<[f32; 3]>>,
    flags: Option<Vec<u32>>,
}

fn split_rows<T: Copy>(
    stream: Option<&[T]>,
    corners: &[u32],
    faces: &[[u32; 2]],
) -> Option<Vec<Vec<T>>> {
    stream.map(|values| {
        let mut start = 0;
        faces
            .iter()
            .map(|&[_, end]| {
                let end = end as usize;
                let row = corners[start..end]
                    .iter()
                    .map(|&i| values[i as usize])
                    .collect();
                start = end;
                row
            })
            .collect()
    })
}

pub(super) fn split(source: Snapshot, data: Assembly) -> Result<serde_json::Value, String> {
    let objects = source.objects()?;
    objects.check()?;
    if data
        .tags
        .as_ref()
        .is_some_and(|tags| tags.len() != source.faces.len())
    {
        return Err("Missing assembly polygon tags".into());
    }
    let mesh = data.mesh;
    if mesh.faces.len() != source.faces.len() || mesh.points.len() != source.points.len() {
        return Err("Missing assembly component identities".into());
    }
    for ids in [objects.points, objects.faces] {
        if ids.next >= 1u64 << 53 {
            return Err("Invalid component counter".into());
        }
        crate::boundary::ComponentRemap::new(ids.ids.len(), 0, &[])?
            .labels(Some(ids.ids), Some(ids.next))?;
    }
    let mut names = BTreeMap::new();
    let mut owner = vec![None; mesh.points.len()];
    let mut sizes = Vec::new();
    let mut labels = Vec::new();
    let mut count = 0;
    for (face, name) in mesh.faces.iter().zip(&source.owners) {
        let next = names.len();
        let id = *names.entry(name).or_insert(next);
        labels.push(id as u32);
        sizes.push(u32::try_from(face.len()).map_err(|_| "Oversize polygon")?);
        count += face.len();
        for &i in face {
            let slot = owner.get_mut(i).ok_or("Unknown assembly point")?;
            if slot.replace(id).is_some_and(|prior| prior != id) {
                return Err("Shared assembly point".into());
            }
        }
    }
    if [
        data.uv.as_ref().map(Vec::len),
        data.colors.as_ref().map(Vec::len),
        data.normals.as_ref().map(Vec::len),
        data.flags.as_ref().map(Vec::len),
    ]
    .into_iter()
    .flatten()
    .any(|len| len != count)
    {
        return Err("Incomplete assembly corner stream".into());
    }
    let mut ends = vec![[0; 2]; names.len()];
    let mut faces = vec![[0; 2]; sizes.len()];
    let mut corners = vec![0; count];
    crate::spatial::AssemblyOrder::write(&sizes, &labels, &mut ends, &mut faces, &mut corners)?;
    let mut points = vec![Vec::new(); names.len()];
    let mut local = Vec::with_capacity(owner.len());
    for (i, key) in owner.into_iter().enumerate() {
        let ids = &mut points[key.ok_or("Unowned assembly point")?];
        local.push(ids.len());
        ids.push(i);
    }
    let mut parts = Vec::with_capacity(names.len());
    for (part, i) in names {
        let [f, c] = if i == 0 { [0, 0] } else { ends[i - 1] };
        let ff = &faces[f as usize..ends[i][0] as usize];
        let cc = &corners[c as usize..ends[i][1] as usize];
        let ids = &points[i];
        parts.push(Prototype {
            vertex_bits: None,
            part: part.clone(),
            points: ids.iter().map(|&p| source.points[p]).collect(),
            faces: ff.iter().map(|&[f, _]| source.faces[f as usize]).collect(),
            mesh: super::SelectionMesh {
                points: ids.iter().map(|&p| mesh.points[p]).collect(),
                faces: ff
                    .iter()
                    .map(|&[f, _]| mesh.faces[f as usize].iter().map(|&p| local[p]).collect())
                    .collect(),
            },
            tags: data.tags.as_ref().and_then(|tags| {
                let rows = ff
                    .iter()
                    .map(|&[f, _]| tags[f as usize].clone())
                    .collect::<Vec<_>>();
                rows.iter().any(|r| !r.is_empty()).then_some(rows)
            }),
            uv: split_rows(data.uv.as_deref(), cc, ff),
            colors: split_rows(data.colors.as_deref(), cc, ff),
            normals: split_rows(data.normals.as_deref(), cc, ff),
            flags: split_rows(data.flags.as_deref(), cc, ff),
        });
    }
    let result = serde_json::to_value(&parts).map_err(|_| "Invalid assembly streams")?;
    decode(&source, parts)?;
    Ok(serde_json::json!({"prototypes":result}))
}

// These authored channels live outside PolyMesh. Retain the directed corner
// order only after the actual instance prototype has matched every polygon.
fn check_rows<T>(mesh: &crate::PolyMesh, rows: &[Vec<T>]) -> Result<(), String> {
    if rows.len() != mesh.faces.len()
        || rows
            .iter()
            .zip(&mesh.faces)
            .any(|(row, face)| row.len() != face.verts.len())
    {
        return Err("Incomplete instance channel".into());
    }
    Ok(())
}

fn copy_layer<const N: usize>(
    values: Option<Vec<Vec<[f32; N]>>>,
    mesh: &mut crate::PolyMesh,
    put: impl Fn(&mut crate::mesh::Face, Vec<[f32; N]>),
) -> Result<(), String> {
    let Some(rows) = values else {
        return Ok(());
    };
    check_rows(mesh, &rows)?;
    for (row, f) in rows.into_iter().zip(&mut mesh.faces) {
        if row.iter().flatten().any(|v| !v.is_finite()) {
            return Err("Invalid instance corner channel".into());
        }
        put(f, row);
    }
    Ok(())
}

pub(super) fn instance_batch(
    operation: String,
    target: Snapshot,
    source: Snapshot,
    prefix: Vec<Reservation>,
    mapping: InsertMap,
    prototypes: Vec<Prototype>,
) -> Result<serde_json::Value, String> {
    use crate::Scene;
    let (floor, prior) = ledger_prefix(&operation, &prefix)?;
    if prior.is_some() || preview(&operation, &target, &source, floor)? != mapping {
        return Err("Changed insertion plan".into());
    }
    let meshes = decode(&source, prototypes)?;
    insert_into(&mut Scene::new(), &mapping, &meshes, None, [0.; 3])
}

type Solid = (
    crate::PolyMesh,
    Vec<u64>,
    Vec<u64>,
    Option<Vec<Vec<[f32; 3]>>>,
    Option<Vec<Vec<u32>>>,
    Option<Vec<crate::math::Vec3>>,
);
type Solids = BTreeMap<String, Solid>;

fn decode(source: &Snapshot, prototypes: Vec<Prototype>) -> Result<Solids, String> {
    let mut parts = BTreeMap::new();
    for proto in prototypes {
        if parts.insert(proto.part.clone(), proto).is_some() {
            return Err("Duplicate source prototype".into());
        }
    }
    let mut source_faces = BTreeMap::<&str, Vec<u64>>::new();
    for (id, owner) in source.faces.iter().zip(&source.owners) {
        source_faces.entry(owner).or_default().push(*id);
    }
    // Per-part point streams are ordered subsequences of the source frame.
    // Membership alone would allow a swap of two IDs on unchanged coordinates.
    let point_order = source
        .points
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect::<BTreeMap<_, _>>();
    let mut point_ids = BTreeSet::new();
    let mut meshes = BTreeMap::new();
    for (owner, ids) in source_faces {
        let proto = parts.remove(owner).ok_or("Missing source prototype")?;
        let mut previous = None;
        for id in &proto.points {
            let &index = point_order.get(id).ok_or("Unknown source point")?;
            if previous.is_some_and(|last| last >= index) || !point_ids.insert(*id) {
                return Err("Changed source point order or ownership".into());
            }
            previous = Some(index);
        }
        if proto.faces != ids
            || proto.faces.len() != proto.mesh.faces.len()
            || proto.points.len() != proto.mesh.points.len()
        {
            return Err("Prototype component identity mismatch".into());
        }
        let mut mesh = proto.mesh.into_mesh();
        super::check_mesh(&mesh)?;
        if let Some(tags) = proto.tags {
            if tags.len() != mesh.faces.len() || tags.iter().all(Vec::is_empty) {
                return Err("Invalid face tag rows".into());
            }
            for (face, row) in mesh.faces.iter_mut().zip(tags) {
                if row.len() > 128 {
                    return Err("Too many tags on one polygon".into());
                }
                for tag in row {
                    if tag.is_empty()
                        || tag.len() > 1024
                        || tag.chars().any(char::is_control)
                        || face.has_tag(&tag)
                    {
                        return Err("Invalid or repeated face tag".into());
                    }
                    face.add_tag(tag);
                }
            }
        }
        copy_layer(proto.uv, &mut mesh, |f, row| f.uvs = row)?;
        copy_layer(proto.colors, &mut mesh, |f, row| f.colors = row)?;
        if let Some(rows) = &proto.normals {
            check_rows(&mesh, rows)?;
            for row in rows {
                let donors = (0..row.len()).map(|i| vec![i]).collect::<Vec<_>>();
                crate::quad_refine::check_split_normals(row, row, &donors, 1e-6)?;
            }
        }
        if let Some(rows) = &proto.flags {
            check_rows(&mesh, rows)?;
            let marks = rows
                .iter()
                .map(|row| {
                    row.iter()
                        .copied()
                        .map(u8::try_from)
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "Unsupported instance edge flags")?;
            let slices = marks.iter().map(Vec::as_slice).collect::<Vec<_>>();
            crate::boundary::check_sheet_positions(&mesh, &slices, None, f32::MAX)
                .map_err(|_| "Invalid instance positions or opposite edge flags")?;
        }
        let precise = if let Some(bits) = proto.vertex_bits {
            if bits.len() != mesh.verts.len() {
                return Err("Missing prototype coordinates".into());
            }
            let mut rows = Vec::with_capacity(bits.len());
            for (row, stored) in bits.into_iter().zip(&mesh.verts) {
                let xyz = row.map(f64::from_bits);
                if xyz.iter().any(|v| !v.is_finite())
                    || xyz.map(|x| (x as f32) as f64) != stored.to_array()
                {
                    return Err("Changed prototype coordinates".into());
                }
                rows.push(crate::math::Vec3::from_array(xyz));
            }
            Some(rows)
        } else {
            None
        };
        meshes.insert(
            owner.to_owned(),
            (mesh, proto.points, ids, proto.normals, proto.flags, precise),
        );
    }
    if !parts.is_empty()
        || point_ids.len() != source.points.len()
        || !source.points.iter().all(|id| point_ids.contains(id))
    {
        return Err("Unexpected prototype or point ID".into());
    }
    Ok(meshes)
}

fn insert_into(
    scene: &mut crate::Scene,
    mapping: &InsertMap,
    meshes: &Solids,
    mut packed: Option<&mut PackedScene>,
    offset_mm: [f64; 3],
) -> Result<serde_json::Value, String> {
    use crate::{instancing::Trs, math::Vec3};
    let delta =
        crate::spatial::signed_axes(&[Vec3::from_array(offset_mm) / 1000.0], [1, -3, 2])?[0];
    let placement = Trs::from_translation(delta);
    let parents = mapping
        .parts
        .iter()
        .map(|(_, key, parent)| (key, parent))
        .collect::<BTreeMap<_, _>>();
    let points = mapping.points.iter().copied().collect::<BTreeMap<_, _>>();
    let faces = mapping.faces.iter().copied().collect::<BTreeMap<_, _>>();
    let prior = scene
        .instance_members()
        .map(|(_, m)| m.name.clone())
        .collect::<BTreeSet<_>>();
    if mapping
        .parts
        .iter()
        .any(|(_, id, _)| prior.contains(id) || scene.get_part(id).is_ok())
    {
        return Err("Occupied instance destination".into());
    }
    scene.with_transaction(|dest| -> Result<_, String> {
        let mut issued = BTreeMap::new();
        for (src, id, parent) in &mapping.parts {
            let Some((mesh, pt, fc, normals, flags, precise)) = meshes.get(src.as_str()) else {
                continue;
            };
            let mut path = vec![parent.as_str()];
            let mut cursor = parent;
            let mut length = parent.len();
            while cursor != &mapping.root {
                cursor = parents.get(cursor).ok_or("Invalid parent ID")?;
                length += 1 + cursor.len();
                if length > 1024 {
                    return Err("Instance hierarchy is too deep".into());
                }
                path.push(cursor);
            }
            path.reverse();
            let group = path.join("/");
            dest.add_instances(
                id.clone(),
                mesh.clone(),
                vec![placement],
                Some(group.clone()),
            )
            .map_err(|e| e.to_string())?;
            issued.insert(id, (mesh, group, pt, fc, normals, flags, precise));
        }
        let mut batch = BTreeMap::new();
        if dest.total_instance_count() != prior.len() + issued.len() {
            return Err("Changed instance membership".into());
        }
        for (_, member) in dest.instance_members() {
            if prior.contains(&member.name) {
                continue;
            }
            let (original, group, pt, fc, normals, flags, precise) = issued
                .remove(&member.name)
                .ok_or("Unexpected instance ID")?;
            if member.group.as_ref() != Some(&group)
                || member.trs != placement
                || !unchanged(&member.mesh, original)
            {
                return Err("Sculta changed the inserted prototype".into());
            }
            let placed;
            let mesh: &crate::PolyMesh = if offset_mm == [0.; 3] {
                &member.mesh
            } else {
                let mut world = if let Some(verts) = precise {
                    let mut source = original.clone();
                    source.verts.clone_from(verts);
                    member.trs.transform_mesh(&source)
                } else {
                    member.trs.transform_mesh(&member.mesh)
                };
                // The scene stream stores f32 positions. Compare exactly with
                // those coordinates after reopen, preserving the prototype.
                for point in &mut world.verts {
                    *point = Vec3::from_array(point.to_array().map(|x| (x as f32) as f64));
                }
                super::check_mesh(&world)?;
                if world.verts == member.mesh.verts {
                    return Err("Instance movement was lost during packing".into());
                }
                placed = world;
                &placed
            };
            let mapped_points = pt.iter().map(|i| points[i]).collect::<Vec<_>>();
            let mapped_faces = fc.iter().map(|i| faces[i]).collect::<Vec<_>>();
            if let Some(pack) = &mut packed {
                pack.add(
                    &member.name,
                    mesh,
                    &mapped_points,
                    &mapped_faces,
                    normals.as_deref(),
                    flags.as_deref(),
                )?;
            }
            batch.insert(
                member.name.clone(),
                serde_json::json!({
                    "normals":normals,"flags":flags,"group":group,"points":mapped_points,
                    "faces":mapped_faces,
                    "xyz":mesh.verts.iter().map(|v|v.to_array()).collect::<Vec<_>>(),
                    "polygons":mesh.faces.iter().map(|f| &f.verts).collect::<Vec<_>>(),
                    "uv":mesh.faces.iter().map(|f| &f.uvs).collect::<Vec<_>>(),
                    "colors":mesh.faces.iter().map(|f| &f.colors).collect::<Vec<_>>()
                }),
            );
            if offset_mm != [0.; 3] {
                batch
                    .get_mut(&member.name)
                    .ok_or("Missing placed instance")?["translation"] =
                    serde_json::json!(member.trs.translation);
            }
            if mesh.faces.iter().any(|f| !f.tags.is_empty()) {
                let item = batch
                    .get_mut(&member.name)
                    .ok_or("Missing tagged instance")?;
                item["tags"] = serde_json::json!(mesh
                    .faces
                    .iter()
                    .map(|f| f.tags.iter().map(|tag| tag.as_str()).collect::<Vec<_>>())
                    .collect::<Vec<_>>());
            }
        }
        if !issued.is_empty() {
            return Err("Incomplete instance batch".into());
        }
        Ok(serde_json::json!({"root":mapping.root,"members":batch}))
    })
}

fn unchanged(mesh: &crate::PolyMesh, original: &crate::PolyMesh) -> bool {
    !(mesh.verts != original.verts
        || mesh.faces.len() != original.faces.len()
        || mesh.faces.iter().zip(&original.faces).any(|(a, b)| {
            a.verts != b.verts
                || a.uvs != b.uvs
                || a.colors != b.colors
                || a.mat_id != b.mat_id
                || a.tags != b.tags
                || a.lineage != b.lineage
        }))
}
// Assemble by the issued component labels, never by part traversal order.
// A packed channel cannot encode partial presence without inventing data.
struct PackedScene<'a> {
    frame: &'a Snapshot,
    points: BTreeMap<u64, usize>,
    faces: BTreeMap<u64, usize>,
    xyz: Vec<Option<[f64; 3]>>,
    rows: Vec<Option<PackedFace>>,
    channels: Option<[bool; 4]>,
}

struct PackedFace {
    polygon: Vec<usize>,
    tags: Vec<String>,
    uv: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    normals: Vec<[f32; 3]>,
    flags: Vec<u32>,
}

impl<'a> PackedScene<'a> {
    fn new(frame: &'a Snapshot) -> Self {
        let index = |ids: &[u64]| ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        Self {
            frame,
            points: index(&frame.points),
            faces: index(&frame.faces),
            xyz: vec![None; frame.points.len()],
            rows: (0..frame.faces.len()).map(|_| None).collect(),
            channels: None,
        }
    }

    fn add(
        &mut self,
        owner: &str,
        mesh: &crate::PolyMesh,
        points: &[u64],
        faces: &[u64],
        normals: Option<&[Vec<[f32; 3]>]>,
        flags: Option<&[Vec<u32>]>,
    ) -> Result<(), String> {
        let mut local = Vec::with_capacity(points.len());
        for (id, v) in points.iter().zip(&mesh.verts) {
            let &idx = self.points.get(id).ok_or("Unknown packed point")?;
            if self.xyz[idx].replace(v.to_array()).is_some() {
                return Err("Reused packed point".into());
            }
            local.push(idx);
        }
        for (i, (id, f)) in faces.iter().zip(&mesh.faces).enumerate() {
            let &idx = self.faces.get(id).ok_or("Unknown packed face")?;
            if self.frame.owners[idx] != owner || self.rows[idx].is_some() {
                return Err("Changed packed face owner".into());
            }
            let mask = [
                !f.uvs.is_empty(),
                !f.colors.is_empty(),
                normals.is_some(),
                flags.is_some(),
            ];
            if *self.channels.get_or_insert(mask) != mask {
                return Err("Incompatible assembly corner channels".into());
            }
            self.rows[idx] = Some(PackedFace {
                polygon: f.verts.iter().map(|&v| local[v as usize]).collect(),
                tags: f.tags.iter().map(|t| t.as_str().to_owned()).collect(),
                uv: f.uvs.clone(),
                colors: f.colors.clone(),
                normals: normals.map(|rows| rows[i].clone()).unwrap_or_default(),
                flags: flags.map(|rows| rows[i].clone()).unwrap_or_default(),
            });
        }
        Ok(())
    }

    fn finish(self) -> Result<Assembly, String> {
        let points = self
            .xyz
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("Incomplete assembly vertices")?;
        let [has_uv, has_colors, has_normals, has_flags] = self.channels.ok_or("Empty assembly")?;
        let mut faces = Vec::with_capacity(self.rows.len());
        let (mut uv, mut colors, mut normals, mut flags) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut tags = Vec::with_capacity(self.rows.len());
        for row in self.rows {
            let f = row.ok_or("Incomplete assembly polygons")?;
            tags.push(f.tags);
            faces.push(f.polygon);
            uv.extend(f.uv);
            colors.extend(f.colors);
            normals.extend(f.normals);
            flags.extend(f.flags);
        }
        Ok(Assembly {
            mesh: super::SelectionMesh { points, faces },
            tags: tags.iter().any(|r| !r.is_empty()).then_some(tags),
            uv: has_uv.then_some(uv),
            colors: has_colors.then_some(colors),
            normals: has_normals.then_some(normals),
            flags: has_flags.then_some(flags),
        })
    }
}

// None is the original ungrouped source. A group changes hierarchy even when
// all authored positions and directed corner values are byte-identical.
pub(super) fn instance_channels(
    source: Snapshot,
    prototypes: Vec<Prototype>,
    groups: BTreeMap<String, String>,
) -> Result<serde_json::Value, String> {
    let objects = source.objects()?;
    objects.check()?;
    let meshes = decode(&source, prototypes)?;
    if groups.iter().any(|(id, path)| {
        !meshes.contains_key(id)
            || path.is_empty()
            || path.len() > 1024
            || path
                .split('/')
                .any(|segment| segment.is_empty() || segment.chars().any(char::is_control))
    }) {
        return Err("Invalid instance group binding".into());
    }
    let mut records = BTreeMap::new();
    for (name, (mesh, ..)) in &meshes {
        let group = groups.get(name).map(String::as_str);
        records.insert(name, mesh.studio_channels(group)?);
    }
    Ok(serde_json::json!({"channels":records}))
}
