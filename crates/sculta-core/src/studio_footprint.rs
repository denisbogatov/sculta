// SPDX-License-Identifier: GPL-2.0-or-later
//! BuildingFootprint plans. Each station describes its outgoing cyclic edge in XY metres.

use crate::math::Vec3;
use crate::spatial::closest_pts_seg_seg;
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};
use std::collections::BTreeMap;

const GAP: f64 = 0.001;

#[derive(Clone, Copy)]
struct Station {
    p: Vec3,
    edge: usize,
    side: u8,
    wing: u8,
    corner: u8,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Curve {
    points: Vec<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    station: Option<Sample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entrances: Option<Vec<Sample>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stations: Option<Vec<Sample>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    walls: Option<crate::studio_walls::Walls>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rim: Option<RimSurface>,
    edge_ids: Vec<usize>,
    corner_kinds: Vec<u8>,
    side_kinds: Vec<u8>,
    wing_ids: Vec<u8>,
    ring_ids: Vec<u8>,
    effective: BTreeMap<String, f64>,
}

struct Inputs {
    remaining: BTreeMap<String, Number>,
    effective: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Generated {
    kind: u8,
    steps: Vec<Vec<Value>>,
    outputs: BTreeMap<String, usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedStations {
    plan: Generated,
    stations: Vec<Opening>,
}

impl Generated {
    fn resolve(self) -> Result<BTreeMap<String, Number>, String> {
        const OUTPUTS: [&str; 9] = [
            "Width",
            "Depth",
            "Left Wing Width",
            "Right Wing Width",
            "Back Depth",
            "Court Width",
            "Court Depth",
            "Court Offset",
            "Stem Width",
        ];
        if self.kind != 1 || !(1..=128).contains(&self.steps.len()) {
            return Err("Generated L plans require Kind 1 and 1..=128 steps".into());
        }
        if self.outputs.len() != OUTPUTS.len()
            || !OUTPUTS.iter().all(|&k| self.outputs.contains_key(k))
        {
            return Err("Expected exactly nine generated footprint sockets".into());
        }

        // Math sockets store binary32 after every operation, before the plan's binary64 fit.
        let mut values: Vec<f32> = Vec::with_capacity(self.steps.len());
        for (i, step) in self.steps.iter().enumerate() {
            let Some((Value::String(op), args)) = step.split_first() else {
                return Err(format!("Missing operation at footprint step {i}"));
            };
            let read = |arg: &Value| {
                arg.as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .and_then(|index| values.get(index))
                    .copied()
                    .ok_or_else(|| format!("Expected a previous step at footprint step {i}"))
            };
            let result = match (op.as_str(), args) {
                ("CONST", [x]) => x.as_f64().ok_or("Expected numeric footprint constant")? as f32,
                ("ROUND", [x]) => (read(x)? + 0.5).floor(),
                ("FLOOR", [x]) => read(x)?.floor(),
                ("DIVIDE", [a, b]) => {
                    let divisor = read(b)?;
                    if divisor == 0. {
                        return Err("Division by zero in footprint".into());
                    }
                    read(a)? / divisor
                }
                ("MULTIPLY", [a, b]) => read(a)? * read(b)?,
                ("ADD", [a, b]) => read(a)? + read(b)?,
                ("SUBTRACT", [a, b]) => read(a)? - read(b)?,
                ("MINIMUM", [a, b]) => read(a)?.min(read(b)?),
                ("MAXIMUM", [a, b]) => read(a)?.max(read(b)?),
                ("COMPARE", [a, b, epsilon]) => {
                    if (read(a)? - read(b)?).abs() <= read(epsilon)?.max(f32::EPSILON) {
                        1.
                    } else {
                        0.
                    }
                }
                ("SWITCH", [condition, off, on]) => {
                    let (off, on) = (read(off)?, read(on)?);
                    match read(condition)? {
                        0. => off,
                        1. => on,
                        _ => return Err("Expected a binary footprint switch condition".into()),
                    }
                }
                _ => return Err(format!("Invalid operation or arity at footprint step {i}")),
            };
            if !result.is_finite() {
                return Err(format!("Non-finite footprint step {i}"));
            }
            values.push(result);
        }
        let mut inputs = BTreeMap::new();
        for (name, index) in self.outputs {
            let value = values.get(index).ok_or("Invalid footprint output index")?;
            // The common source wires Stem Width on every plan. Only T plans consume it.
            if name != "Stem Width" {
                inputs.insert(
                    name,
                    Number::from_f64(f64::from(*value)).ok_or("Invalid footprint output")?,
                );
            }
        }
        inputs.insert("Kind".into(), self.kind.into());
        inputs.insert("Bay Count".into(), 0.into());
        Ok(inputs)
    }
}

impl Inputs {
    fn integer(&mut self, name: &str, max: usize) -> Result<usize, String> {
        self.remaining
            .remove(name)
            .and_then(|v| v.as_u64())
            .filter(|&v| v <= max as u64)
            .map(|v| v as usize)
            .ok_or_else(|| format!("{name} must be an integer in 0..={max}"))
    }

    fn scalar(&mut self, name: &str, low: f64, high: f64) -> Result<f64, String> {
        let value = self
            .remaining
            .remove(name)
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("{name} must be a finite float"))?;
        let fitted = f64::from(value).clamp(low, high.max(low));
        self.effective.insert(name.to_owned(), fitted);
        Ok(fitted)
    }

    fn base(&mut self) -> Result<Vec<Station>, String> {
        let kind = self.integer("Kind", 4)?;
        let w = self.scalar("Width", 0.1, 1000.)?;
        let d = self.scalar("Depth", 0.1, 1000.)?;
        let left = self.scalar("Left Wing Width", 0.01, w - 0.02)?;
        let right = self.scalar("Right Wing Width", 0.01, w - left - 0.01)?;
        let back = self.scalar("Back Depth", 0.01, d - 0.01)?;
        let cw = self.scalar("Court Width", 0.01, w - left - right)?;
        let cd = self.scalar("Court Depth", 0.01, d - back)?;
        let offset = self.scalar(
            "Court Offset",
            -w / 2. + left + cw / 2.,
            w / 2. - right - cw / 2.,
        )?;
        let x = -w / 2.;
        let y = -d / 2.;
        let a = offset - cw / 2.;
        let b = offset + cw / 2.;
        let court = -y - cd;
        let mut tip = |name: &str| {
            self.remaining
                .entry(name.to_owned())
                .or_insert_with(|| Number::from(1000));
            self.scalar(name, 0.01, if kind == 2 { cd } else { d - back })
                .map(|depth| court + depth)
        };
        let lt = tip("Left Wing Depth")?;
        let rt = tip("Right Wing Depth")?;
        let stations = match kind {
            1 => vec![
                (x, y, 0, 0),
                (-x, y, 2, 0),
                (-x, y + back, 1, 0),
                (x + left, y + back, 1, 1),
                (x + left, -y, 2, 1),
                (x, -y, 0, 1),
            ],
            2 => vec![
                (x, y, 0, 0),
                (-x, y, 0, 2),
                (-x, rt, 2, 2),
                (b, rt, 1, 2),
                (b, court, 1, 0),
                (a, court, 1, 1),
                (a, lt, 2, 1),
                (x, lt, 0, 1),
            ],
            _ => return Err("Unsupported footprint kind".into()),
        };
        Ok(stations
            .into_iter()
            .enumerate()
            .map(|(i, (x, y, side, wing))| Station {
                p: Vec3::new(x, y, 0.),
                edge: i * 100,
                side,
                wing,
                corner: 0,
            })
            .collect())
    }

    fn corners(&mut self, ring: &mut Vec<Station>) -> Result<(), String> {
        for slot in 0..8 {
            let prefix = format!("Corner {} ", slot + 1);
            let kind = format!("{prefix}Kind");
            let size = format!("{prefix}Size");
            if !self.remaining.contains_key(&kind) && !self.remaining.contains_key(&size) {
                self.effective.insert(size, 0.);
                continue;
            }
            let treatment = self.integer(&kind, 2)?;
            let amount = self.scalar(&size, 0., 100.)?;
            self.effective.insert(size.clone(), 0.);
            if treatment == 0 || amount < GAP {
                continue;
            }
            let i = ring
                .iter()
                .position(|v| v.edge == slot * 100)
                .ok_or("Missing source corner")?;
            let v = ring[i];
            let before = v.p - ring[(i + ring.len() - 1) % ring.len()].p;
            let after = ring[(i + 1) % ring.len()].p - v.p;
            if treatment == 2 && before.cross(after).z <= 0. {
                continue;
            }
            let limit = amount.min(0.24 * before.len()).min(0.24 * after.len());
            let u = before * before.len().recip();
            let t = after * after.len().recip();
            let accepted = fit(ring, limit, |candidate, s| {
                let corner = if treatment == 1 { 2 } else { 0 };
                let edge = 10000 + slot * 4;
                let p = v.p - u * s;
                candidate[i] = Station {
                    p: v.p + t * s,
                    corner,
                    ..v
                };
                if treatment == 2 {
                    candidate.insert(
                        i,
                        Station {
                            p: p + t * s,
                            edge: edge + 1,
                            ..v
                        },
                    );
                }
                candidate.insert(
                    i,
                    Station {
                        p,
                        edge,
                        corner,
                        ..v
                    },
                );
            });
            self.effective.insert(size, accepted);
        }
        Ok(())
    }

    fn bays(&mut self, base: &[Station], ring: &mut Vec<Station>) -> Result<(), String> {
        for slot in 0..self.integer("Bay Count", 8)? {
            let prefix = format!("Bay {} ", slot + 1);
            let edge = self.integer(&format!("{prefix}Edge"), 7)?;
            let pos = self.scalar(&format!("{prefix}Position"), 0., 1.)?;
            let width = self.scalar(&format!("{prefix}Width"), 0., 1000.)?;
            let projection = self.scalar(&format!("{prefix}Projection"), -100., 100.)?;
            let bevel = self.scalar(&format!("{prefix}Chamfer"), -100., 100.)?;
            for key in ["Width", "Projection", "Chamfer"] {
                self.effective.insert(format!("{prefix}{key}"), 0.);
            }
            if width < GAP || projection.abs() < GAP {
                continue;
            }
            let origin = base[edge].p;
            let delta = base[(edge + 1) % base.len()].p - origin;
            let extent = delta.len();
            let center = (pos * extent).clamp(2. * GAP, extent - 2. * GAP);
            let t = delta * extent.recip();
            let normal = Vec3::new(t.y, -t.x, 0.);
            // Only untouched portions of the original side can acquire a new bay.
            for i in 0..ring.len() {
                let start = ring[i];
                if start.edge / 100 != edge {
                    continue;
                }
                let lo = (start.p - origin).dot(t) + GAP;
                let hi = (ring[(i + 1) % ring.len()].p - origin).dot(t) - GAP;
                let half = (width / 2.).min(center - lo).min(hi - center);
                if half < GAP {
                    continue;
                }
                let chamfer = bevel.abs().min(half * 0.99);
                let accepted = fit(ring, projection.abs(), |candidate, magnitude| {
                    let p = magnitude.copysign(projection);
                    let c = chamfer.min(magnitude);
                    let full = magnitude - c < GAP;
                    let shift = c.copysign(p);
                    let id = 20000 + slot * 10;
                    let l = center - half;
                    let r = center + half;
                    let mut at = i + 1;
                    let mut point = |along, out, edge, corner| {
                        candidate.insert(
                            at,
                            Station {
                                p: origin + t * along + normal * out,
                                edge,
                                corner,
                                ..start
                            },
                        );
                        at += 1;
                    };
                    if c < GAP {
                        point(l, 0., id, 0);
                        point(l, p, id + 2, 0);
                        point(r, p, id + 4, 0);
                    } else if bevel < 0. {
                        point(l, 0., id, 2);
                        if !full {
                            point(l + c, shift, id + 1, 2);
                        }
                        point(l + c, p, id + 2, 0);
                        point(r - c, p, id + 3, 0);
                        if !full {
                            point(r - c, shift, id + 4, 2);
                        }
                    } else {
                        if full {
                            point(l, 0., id + 1, 2);
                        } else {
                            point(l, 0., id, 0);
                            point(l, p - shift, id + 1, 2);
                        }
                        point(l + c, p, id + 2, 2);
                        point(r - c, p, id + 3, 2);
                        if !full {
                            point(r, p - shift, id + 4, 2);
                        }
                    }
                    let corner = if c >= GAP && (bevel < 0. || full) {
                        2
                    } else {
                        0
                    };
                    point(r, 0., edge * 100 + slot + 1, corner);
                });
                if accepted > 0. {
                    for (key, value) in [
                        ("Position", center / extent),
                        ("Width", 2. * half),
                        ("Projection", accepted.copysign(projection)),
                        ("Chamfer", chamfer.min(accepted).copysign(bevel)),
                    ] {
                        self.effective.insert(format!("{prefix}{key}"), value);
                    }
                }
                break;
            }
        }
        Ok(())
    }
}

fn simple(ring: &[Station]) -> bool {
    let n = ring.len();
    let mut area = 0.;
    for i in 0..n {
        let a = ring[i].p;
        let b = ring[(i + 1) % n].p;
        if (b - a).len() < GAP * 0.1 {
            return false;
        }
        area += a.cross(b).z;
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = ring[j].p;
            let d = ring[(j + 1) % n].p;
            // The 3D closest-pair solver treats very short crossings as parallel.
            // Test the planar orientation first, then include endpoint contacts.
            let straddles = |a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
                (b - a).cross(c - a).z * (b - a).cross(d - a).z < 0.
            };
            let touches = |v, x, y| {
                let (p, q) = closest_pts_seg_seg(v, v, x, y);
                (p - q).len() < 1e-7
            };
            if (straddles(a, b, c, d) && straddles(c, d, a, b))
                || touches(a, c, d)
                || touches(b, c, d)
                || touches(c, a, b)
                || touches(d, a, b)
            {
                return false;
            }
        }
    }
    area >= GAP * GAP
}

fn fit(ring: &mut Vec<Station>, mut size: f64, apply: impl Fn(&mut Vec<Station>, f64)) -> f64 {
    for _ in 0..20 {
        if size < GAP {
            break;
        }
        let mut candidate = ring.clone();
        apply(&mut candidate, size);
        if simple(&candidate) {
            *ring = candidate;
            return size;
        }
        size *= 0.5;
    }
    0.
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RimRequest {
    plan: Generated,
    rim: [(f32, f32); 4],
    height: f32,
}

#[derive(Serialize)]
struct RimSurface {
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    uv: Vec<Vec<[f32; 2]>>,
}

fn rim_surface(
    points: &[[f64; 2]],
    (shape, height): ([(f32, f32); 4], f32),
) -> Result<RimSurface, String> {
    // Translation along Z commutes with the XY miter. Lift the section
    // before rim_quad so its metre projection sees the final positions.
    if !height.is_finite() || !(0.0..=64.0).contains(&height) {
        return Err("Invalid cornice elevation".into());
    }
    let mesh = crate::studio_rim::Rim {
        path: points.iter().map(|&[x, y]| (x, y)).collect(),
        profile: shape
            .into_iter()
            .map(|(x, z)| (f64::from(x), f64::from(z + height)))
            .collect(),
        mode: 1.,
        shared: 0.,
        limit: 4.,
        scale: 1.,
        seam: None,
        doors: Default::default(),
    }
    .build(0)?;
    Ok(RimSurface {
        points: mesh.verts.iter().map(|p| [p.x, p.y, p.z]).collect(),
        faces: mesh.faces.iter().map(|f| f.verts.to_vec()).collect(),
        uv: mesh.faces.into_iter().map(|f| f.uvs).collect(),
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WallRequest {
    plan: Generated,
    openings: Vec<crate::studio_walls::Hole>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Measured {
    plan: BTreeMap<String, Number>,
    station: Opening,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entrances {
    plan: BTreeMap<String, Number>,
    entrances: [Opening; 4],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Opening {
    edge: usize,
    length: f64,
    axis: f64,
    offset: f32,
    sill: f32,
}

#[derive(Serialize)]
struct Sample {
    position: [f64; 3],
    tangent: [f64; 3],
    wall_normal: [f64; 3],
    mount_offset: f64,
    edge_id: usize,
    ring_id: usize,
}

impl Opening {
    fn sample(self, points: &[[f64; 2]], ids: &[usize]) -> Result<Sample, String> {
        let i = ids
            .iter()
            .position(|&id| id == self.edge)
            .ok_or("Unknown directed station edge")?;
        if !self.offset.is_finite() || !self.sill.is_finite() {
            return Err("Invalid facade station".into());
        }
        let [x, y] = points[i];
        let [u, v] = points[(i + 1) % points.len()];
        let delta = Vec3::new(u - x, v - y, 0.);
        let length = delta.len();
        if (length - self.length).abs() > 1e-6 || !(0.0..=length).contains(&self.axis) {
            return Err("Measured station no longer fits the directed run".into());
        }
        let t = Vec3::new(
            f64::from((delta.x / length) as f32),
            f64::from((delta.y / length) as f32),
            0.,
        );
        // Source POINT storage applies the along-edge and mount terms in binary32.
        let coordinate = |origin: f64, tangent: f64, normal: f64| {
            f64::from(
                origin as f32 + tangent as f32 * self.axis as f32 + normal as f32 * self.offset,
            )
        };
        Ok(Sample {
            position: [
                coordinate(x, t.x, t.y),
                coordinate(y, t.y, -t.x),
                f64::from(self.sill),
            ],
            tangent: [t.x, t.y, 0.],
            wall_normal: [t.y, -t.x, 0.],
            mount_offset: f64::from(self.offset),
            edge_id: self.edge,
            ring_id: 0,
        })
    }
}

fn execute(input: &[u8]) -> Result<Curve, String> {
    let mut station = None;
    let mut entrances = None;
    let mut stations = None;
    let mut openings = None;
    let mut rim = None;
    let remaining = match serde_json::from_slice::<BTreeMap<String, Number>>(input) {
        Ok(direct) => {
            if direct.get("Kind").and_then(Number::as_u64) != Some(2) {
                return Err("Direct BuildingFootprint requires Kind 2".into());
            }
            direct
        }
        Err(_) => {
            if input.iter().find(|c| !c.is_ascii_whitespace()) != Some(&b'{') {
                return Err("Expected a footprint object".into());
            }
            if let Ok(request) = serde_json::from_slice::<Measured>(input) {
                if request.plan.len() != 10
                    || request.plan.get("Kind").and_then(Number::as_u64) != Some(2)
                    || request.plan.get("Bay Count").and_then(Number::as_u64) != Some(0)
                {
                    return Err("Measured opening requires a plain U plan".into());
                }
                station = Some(request.station);
                request.plan
            } else if let Ok(request) = serde_json::from_slice::<Entrances>(input) {
                if request.plan.get("Kind").and_then(Number::as_u64) != Some(2)
                    || request.plan.get("Bay Count").and_then(Number::as_u64) != Some(6)
                {
                    return Err("Expected measured six-bay U plan".into());
                }
                entrances = Some(request.entrances);
                request.plan
            } else if let Ok(request) = serde_json::from_slice::<RimRequest>(input) {
                if request.plan.kind != 1 {
                    return Err("Expected generated L plan for cornice".into());
                }
                rim = Some((request.rim, request.height));
                request.plan.resolve()?
            } else if let Ok(request) = serde_json::from_slice::<WallRequest>(input) {
                if request.plan.kind != 1 {
                    return Err("Expected generated L plan for walls".into());
                }
                openings = Some(request.openings);
                request.plan.resolve()?
            } else if let Ok(request) = serde_json::from_slice::<GeneratedStations>(input) {
                if request.stations.len() > 48 || request.plan.kind != 1 {
                    return Err("Expected at most 48 generated L stations".into());
                }
                stations = Some(request.stations);
                request.plan.resolve()?
            } else {
                serde_json::from_slice::<Generated>(input)
                    .map_err(|e| e.to_string())?
                    .resolve()?
            }
        }
    };
    let mut inputs = Inputs {
        remaining,
        effective: BTreeMap::new(),
    };
    let base = inputs.base()?;
    let mut ring = base.clone();
    inputs.corners(&mut ring)?;
    inputs.bays(&base, &mut ring)?;
    if let Some(key) = inputs.remaining.keys().next() {
        return Err(format!(
            "Unknown or inactive BuildingFootprint input: {key}"
        ));
    }
    let n = ring.len();
    let corner_kinds = (0..n)
        .map(|i| {
            let v = ring[i];
            if v.corner == 2 {
                return 2;
            }
            let turn = (v.p - ring[(i + n - 1) % n].p)
                .cross(ring[(i + 1) % n].p - v.p)
                .z;
            if turn < -1e-10 {
                1
            } else if turn > 1e-10 {
                0
            } else {
                3
            }
        })
        .collect();
    // The cyclic curve and its effective constant attributes use binary32 storage.
    for v in &mut ring {
        v.p = Vec3::new(f64::from(v.p.x as f32), f64::from(v.p.y as f32), 0.);
    }
    if !simple(&ring) {
        return Err("Invalid footprint at curve precision".into());
    }
    for value in inputs.effective.values_mut() {
        *value = f64::from(*value as f32);
    }
    let points: Vec<_> = ring.iter().map(|v| [v.p.x, v.p.y]).collect();
    let edge_ids: Vec<_> = ring.iter().map(|v| v.edge).collect();
    let sample = |s: Opening| s.sample(&points, &edge_ids);
    Ok(Curve {
        rim: rim.map(|spec| rim_surface(&points, spec)).transpose()?,
        walls: openings
            .map(|rows| crate::studio_walls::build(&points, &edge_ids, rows))
            .transpose()?,
        station: station.map(sample).transpose()?,
        stations: stations
            .map(|rows| rows.into_iter().map(sample).collect::<Result<Vec<_>, _>>())
            .transpose()?,
        entrances: entrances
            .map(|entries| {
                entries
                    .into_iter()
                    .map(sample)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
        points,
        edge_ids,
        corner_kinds,
        side_kinds: ring.iter().map(|v| v.side).collect(),
        wing_ids: ring.iter().map(|v| v.wing).collect(),
        ring_ids: vec![0; n],
        effective: inputs.effective,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_footprint_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint, readable input and writable output buffers of the given sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_footprint_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, execute) }
}
