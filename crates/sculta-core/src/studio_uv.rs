//! Shared UV0 island metrics and density controls for Sculta graph operands.

use crate::PolyMesh;
use crate::math::Vec3;
use crate::uv::layout::{Atlas, DensityGoal};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    uv: Vec<[f32; 2]>,
    edges: Vec<u32>,
    texture_size: u32,
    selection: Vec<usize>,
    address_page: Option<[usize; 2]>,
    surface: Option<SurfacePage>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Report {
    #[serde(skip)]
    atlas: Atlas,
    islands: usize,
    face_island: Vec<usize>,
    #[serde(skip)]
    uv_areas: Vec<f64>,
    density: Vec<f64>,
    mean: f64,
    minimum: [f64; 2],
    maximum: [f64; 2],
    fits: bool,
    selected: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    packed_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    margin_preserved: Option<bool>,
}

#[derive(Serialize)]
pub struct Probe {
    #[serde(flatten)]
    report: Report,
    #[serde(skip_serializing_if = "Option::is_none")]
    addresses: Option<Vec<Address>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    surface: Option<Vec<SurfaceFace>>,
    #[serde(rename = "domainSummary", skip_serializing_if = "Option::is_none")]
    domain_summary: Option<Vec<crate::uv::layout::DomainSummary>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    coverage: Option<Coverage>,
    #[serde(rename = "autoCoverage", skip_serializing_if = "Option::is_none")]
    auto_coverage: Option<Coverage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transformed: Option<Layout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seam_edit: Option<SeamResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pin_positions: Option<[[f32; 2]; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    picked: Option<crate::uv::layout::SurfaceHit>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Address {
    id: usize,
    #[serde(rename = "pointUV", skip_serializing_if = "Option::is_none")]
    point_uv: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    texel_center: Option<[u32; 2]>,
}

#[derive(Serialize)]
struct SeamResult {
    flags: Vec<u32>,
    report: Report,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Coverage {
    required_pixels: f64,
    occupancy: Option<f64>,
    overlap: Option<[u64; 2]>,
    touch: Option<[u64; 2]>,
    insufficient_gap: Option<[u64; 2]>,
    gutter_pixels: Option<f64>,
    gutter_pair: Option<[u64; 2]>,
    border_pixels: f64,
    border_face_id: u64,
    invalid_face_id: Option<u64>,
    mirror_pairs: usize,
}

impl Coverage {
    fn from_measurement(c: crate::uv::layout::Coverage, required_pixels: f64) -> Self {
        Self {
            required_pixels,
            occupancy: c.occupied,
            overlap: c.first_conflict,
            touch: c.first_touch,
            insufficient_gap: c.insufficient,
            gutter_pixels: c.gutter_pixels,
            gutter_pair: c.gutter_pair,
            border_pixels: c.border_pixels,
            border_face_id: c.border_face_id,
            invalid_face_id: c.invalid_face_id,
            mirror_pairs: c.shared,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SurfacePage {
    #[serde(default)]
    domain_summary: bool,
    #[serde(default)]
    triangle_samples: bool,
    #[serde(default, deserialize_with = "supplied_scope")]
    reference_texels_per_meter: Option<f64>,
    face_ids: Vec<u64>,
    point_ids: Vec<Vec<u64>>,
    offset: usize,
    limit: usize,
    gutter_pixels: Option<f64>,
    #[serde(default, deserialize_with = "supplied_scope")]
    tile_margin: Option<f64>,
    #[serde(default)]
    mirror_pairs: Vec<[u64; 2]>,
    transform: Option<Transform>,
    packed_margin: Option<f64>,
    seams: Option<SeamEdit>,
    seam_angle: Option<f64>,
    sew: Option<Sew>,
    cut: Option<Cut>,
    unfold: Option<Unfold>,
    #[serde(default, deserialize_with = "supplied_scope")]
    optimize: Option<Optimize>,
    pin: Option<Pin>,
    surface_pick: Option<crate::uv::layout::SurfaceQuery>,
    auto_layout: Option<AutoLayout>,
    projection: Option<Projection>,
    pack_pixels: Option<PixelPack>,
    domains: Option<Vec<(String, u32)>>,
}

// An omitted scope means the full atlas. A present but invalid scope must
// never silently acquire that meaning.
fn supplied_scope<'de, D, T>(input: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(input).map(Some)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PixelPack {
    rotate: bool,
    gutter_pixels: f64,
    #[serde(default, deserialize_with = "supplied_scope")]
    region_pixels: Option<[u32; 3]>,
    #[serde(default, deserialize_with = "supplied_scope")]
    selection: Option<crate::uv::layout::ChartFilter>,
    #[serde(default)]
    mirror_pairs: Vec<[u64; 2]>,
    #[serde(default, deserialize_with = "translation_margin")]
    translate_only: Option<f64>,
}

// Only an omitted option means Fit. Accept one named margin, never a
// positional sequence, duplicate member or null masquerading as omission.
fn translation_margin<'de, D: serde::Deserializer<'de>>(input: D) -> Result<Option<f64>, D::Error> {
    use serde::de::{Error, MapAccess, Visitor};
    struct Margin;
    impl<'de> Visitor<'de> for Margin {
        type Value = Option<f64>;

        fn expecting(&self, out: &mut std::fmt::Formatter) -> std::fmt::Result {
            out.write_str("an object containing only marginPixels")
        }

        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            if map.next_key::<String>()?.as_deref() != Some("marginPixels") {
                return Err(M::Error::missing_field("marginPixels"));
            }
            let margin = map.next_value::<f64>()?;
            if map.next_key::<String>()?.is_some() {
                return Err(M::Error::custom("expected only marginPixels"));
            }
            Ok(Some(margin))
        }
    }
    input.deserialize_map(Margin)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AutoLayout {
    angle_degrees: f64,
    gutter_pixels: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Projection {
    mode: crate::uv::layout::Projection,
    #[serde(default, deserialize_with = "supplied_scope")]
    repair: Option<crate::uv::layout::ProjectionRegion>,
    gutter_pixels: f64,
    rotate: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Pin {
    face_ids: Vec<u64>,
    pins: [[u64; 2]; 2],
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Unfold {
    face_ids: Vec<u64>,
    pins: [[u64; 2]; 2],
    relax: bool,
    gutter_pixels: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Optimize {
    face_ids: Vec<u64>,
    #[serde(default, deserialize_with = "supplied_scope")]
    pins: Option<[[u64; 2]; 2]>,
    gutter_pixels: f64,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Sew {
    fixed_edge: [u64; 3],
    face_ids: Vec<u64>,
    gutter_pixels: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Cut {
    fixed_edge: [u64; 3],
    face_ids: Vec<u64>,
    gutter_pixels: f64,
    translate_pixels: [f64; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeamEdit {
    addresses: Vec<[u64; 3]>,
    marked: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Transform {
    face_ids: Vec<u64>,
    #[serde(default)]
    mirror_pairs: Vec<[u64; 2]>,
    arrangement: Option<crate::uv::layout::Arrangement>,
    translate_pixels: [f64; 2],
    rotate_degrees: f64,
    scale: f64,
    gutter_pixels: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TriangleRead {
    point_ids: [u64; 3],
    signed_uv_area: f64,
    square_meters: f64,
    texels_per_meter: Option<f64>,
    anisotropy: Option<f64>,
    density_ratio: Option<f64>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FaceRead {
    // A coordinate address does not establish an authored texture or tile set.
    tile: Option<[i32; 2]>,
    reference_texels_per_meter: Option<f64>,
    centimeters_per_tile: Option<f64>,
    triangles: Vec<TriangleRead>,
}

fn tile_address((lo, hi): crate::uv::layout::Rect) -> Option<[i32; 2]> {
    let mut tile = [0; 2];
    for axis in 0..2 {
        let start = lo[axis].floor();
        // An upper boundary at an integer belongs to the occupied tile.
        if !(lo[axis] < hi[axis] && hi[axis] <= start + 1.
            && start >= i32::MIN as f64 && start <= i32::MAX as f64)
        {
            return None;
        }
        tile[axis] = start as i32;
    }
    Some(tile)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SurfaceFace {
    #[serde(skip_serializing_if = "Option::is_none")]
    measurement: Option<FaceRead>,
    face_id: u64,
    point_ids: Vec<u64>,
    opposite_face_ids: Vec<Option<u64>>,
    cuts: Vec<bool>,
    physical_cuts: Vec<bool>,
    signed_area: f64,
    degenerate: bool,
    folded: bool,
    mean_stretch: Option<f64>,
    max_anisotropy: Option<f64>,
    triangle_witness: Option<crate::uv::layout::TriangleWitness>,
    local_texels_per_meter: Option<f64>,
    minimum: [f64; 2],
    maximum: [f64; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FeatureQuery {
    capabilities: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
enum ProbeResult {
    Features { features: &'static [&'static str] },
    Measurements(Box<Probe>),
}

fn execute(input: &[u8]) -> Result<ProbeResult, String> {
    if serde_json::from_slice::<FeatureQuery>(input).is_ok_and(|q| q.capabilities) {
        return Ok(ProbeResult::Features {
            features: &[
                "surface",
                "surfacePick",
                "physicalCuts",
                "gutterPixels",
                "chartTransform",
                "seams",
                "seamAngle",
                "sew",
                "unfold",
                "optimize",
                "pin",
                "autoLayout",
                "autoCoverage",
                "projection",
                "cylinderProjection",
                "arrangement",
                "straighten",
                "pointUV",
                "completeCharts",
                "packPixels",
                "packTranslateMargin",
                "packRegion",
                "packDomain",
                "rectangularPacking",
                "principalStretch",
                "triangleDensity",
                "triangleWitness",
                "triangleSamples",
                "quadLayout",
                "slitPins",
                "projectionRepair",
                "domainCoverage",
                "coverageFaces",
                "tileCoverage",
                "boundaryMate",
                "incomingSide",
                "markedSeam",
                "shellPick",
                "localCorners",
                "localShellFaces",
                "domainSummary",
                "packMirrors",
                "transformMirrors",
                "transformMargin",
                "cut",
                "seamIslands",
            ],
        });
    }
    measure_request(input)
        .map(Box::new)
        .map(ProbeResult::Measurements)
}

fn measure_request(input: &[u8]) -> Result<Probe, String> {
    if input.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
        return Err("Expected a UV probe object".into());
    }
    let request: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let count = request.faces.len();
    if !(3..=20_000).contains(&request.points.len())
        || !(1..=20_000).contains(&count)
        || !(1..=16_384).contains(&request.texture_size)
    {
        return Err("Invalid UV mesh size or texture size".into());
    }
    let corners: usize = request.faces.iter().map(Vec::len).sum();
    if corners > 1_000_000
        || request.uv.len() != corners
        || request.edges.len() != corners
        || request.edges.iter().any(|&flags| flags > 3)
        || !request.uv.iter().flatten().all(|v| v.is_finite())
        || !request.points.iter().flatten().all(|v| v.is_finite())
    {
        return Err("Invalid UV probe coordinates or corner streams".into());
    }
    let mut selected = HashSet::new();
    if request
        .selection
        .iter()
        .any(|&i| i >= count || !selected.insert(i))
    {
        return Err("Expected distinct UV probe face IDs".into());
    }
    let mut mesh = PolyMesh::new();
    mesh.verts = request.points.into_iter().map(Vec3::from_array).collect();
    let mut used = vec![usize::MAX; mesh.verts.len()];
    for (i, face) in request.faces.into_iter().enumerate() {
        if !(3..=256).contains(&face.len()) {
            return Err(format!("Face {i} needs 3–256 corners"));
        }
        for &v in &face {
            if v >= used.len() || used[v] == i {
                return Err(format!("Invalid or repeated point on face {i}"));
            }
            used[v] = i;
        }
        mesh.add_face(smallvec::SmallVec::<[usize; 4]>::from_vec(face), 0, None);
    }

    let report = measure(
        &mesh,
        &request.uv,
        &request.edges,
        request.texture_size,
        request.selection,
    )?;
    let addresses = if let Some([offset, limit]) = request.address_page {
        use crate::uv::layout::SampleAddress::*;
        if offset > report.selected.len() || !(1..=128).contains(&limit) {
            return Err("Invalid UV address page".into());
        }
        let mut rows = Vec::new();
        for &id in report.selected[offset..].iter().take(limit) {
            let (point_uv, texel_center) =
                match report
                    .atlas
                    .sample_address(&request.uv, id, request.texture_size)?
                {
                    Extended => (None, None),
                    Point => (Some(true), None),
                    Center(pixel) => (Some(true), Some(pixel)),
                };
            rows.push(Address {
                id,
                point_uv,
                texel_center,
            });
        }
        Some(rows)
    } else {
        None
    };
    let mut seam_edit = None;
    let mut pin_positions = None;
    let mut picked = None;
    let mut transformed = None;
    let mut coverage = None;
    let mut auto_coverage = None;
    let mut domain_summary = None;
    let surface = if let Some(page) = request.surface {
        if page.offset > report.selected.len() || !(1..=128).contains(&page.limit) {
            return Err("Invalid UV corner page".into());
        }
        let chosen =
            &report.selected[page.offset..(page.offset + page.limit).min(report.selected.len())];
        let flags: Vec<_> = request.edges.iter().map(|f| f & 2 != 0).collect();
        let reference = page.reference_texels_per_meter;
        let centimeters = reference.map(|rate| 100. * f64::from(request.texture_size) / rate);
        if page.triangle_samples && (chosen.len() != 1 || page.surface_pick.is_none())
            || reference.is_some_and(|r| !page.triangle_samples || !r.is_finite() || r <= 0.)
            || centimeters.is_some_and(|size| !size.is_finite() || size <= 0.)
        {
            return Err("Sample one addressed UV face with a positive physical reference".into());
        }
        let mut samples = Vec::new();
        let facets = report.atlas.inspect_with_samples(
            &mesh,
            &request.uv,
            &flags,
            &page.face_ids,
            &page.point_ids,
            chosen,
            128,
            |sample| {
                if page.triangle_samples {
                    samples.push(TriangleRead {
                        point_ids: sample.vertices,
                        signed_uv_area: sample.signed_uv_area,
                        square_meters: sample.surface_area,
                        texels_per_meter: sample.texels_per_unit,
                        anisotropy: sample.anisotropy,
                        density_ratio: sample.texels_per_unit.zip(reference)
                            .map(|(rate, target)| rate / target)
                            .filter(|ratio| ratio.is_finite() && *ratio > 0.),
                    });
                }
            },
        )?;
        if page.domain_summary {
            domain_summary = Some(
                report.atlas.domain_summary(
                    page.domains
                        .as_deref()
                        .ok_or("missing role and slot assignments")?,
                    &page.face_ids,
                    chosen,
                    &facets,
                )?,
            );
        }
        if [
            page.transform.is_some(),
            page.seams.is_some(),
            page.seam_angle.is_some(),
            page.sew.is_some(),
            page.cut.is_some(),
            page.unfold.is_some(),
            page.optimize.is_some(),
            page.pin.is_some(),
            page.surface_pick.is_some(),
            page.auto_layout.is_some(),
            page.projection.is_some(),
            page.pack_pixels.is_some(),
        ]
        .into_iter()
        .filter(|&active| active)
        .count()
            > 1
        {
            return Err("Choose one surface edit".into());
        }
        if let Some(spec) = page.pack_pixels {
            use crate::uv::layout::PackingScale;
            let scale = match spec.translate_only {
                Some(margin_pixels) => {
                    if page.offset != 0 || !chosen.iter().copied().eq(0..count) {
                        return Err("Translation requires the complete ordered UV page".into());
                    }
                    PackingScale::TranslateWithMargin { margin_pixels }
                }
                None => PackingScale::Fit,
            };
            let (uv, atlas) = report.atlas.pack_pixels_with_scale(
                &mesh,
                &request.uv,
                &flags,
                &page.face_ids,
                &page.point_ids,
                request.texture_size,
                crate::uv::layout::PixelPlacement {
                    gap: spec.gutter_pixels,
                    rotate: spec.rotate,
                    region: spec.region_pixels,
                    filter: spec.selection,
                    domains: page.domains.as_deref(),
                    mirrors: &spec.mirror_pairs,
                },
                scale,
            )?;
            transformed = Some(Layout {
                uv,
                report: from_atlas(atlas, report.selected.clone()),
            });
        }
        if let Some(spec) = page.projection {
            let (uv, atlas) = crate::uv::layout::project(
                &mesh,
                &request.uv,
                &flags,
                &page.face_ids,
                &page.point_ids,
                request.texture_size,
                spec.mode,
                spec.gutter_pixels,
                spec.rotate,
                spec.repair,
            )?;
            transformed = Some(Layout {
                uv,
                report: from_atlas(atlas, report.selected.clone()),
            });
        }
        if let Some(spec) = page.auto_layout {
            let (uv, atlas, check) = crate::uv::layout::auto_layout_with_coverage(
                &mesh,
                &flags,
                &page.face_ids,
                request.texture_size,
                spec.angle_degrees,
                spec.gutter_pixels,
            )?;
            auto_coverage = Some(Coverage::from_measurement(check, spec.gutter_pixels));
            transformed = Some(Layout {
                uv,
                report: from_atlas(atlas, report.selected.clone()),
            });
        }
        if let Some(query) = page.surface_pick {
            if chosen != report.selected {
                return Err("Select the complete UV pick scope on one page".into());
            }
            picked = Some(report.atlas.pick_surface(
                &request.uv,
                &page.face_ids,
                chosen,
                &facets,
                query,
            )?);
        }
        if let Some(spec) = page.pin {
            pin_positions = Some(report.atlas.pin_positions(
                &mesh,
                &request.uv,
                &flags,
                &page.face_ids,
                &page.point_ids,
                &spec.face_ids,
                spec.pins,
            )?);
        }
        if let Some(spec) = page.optimize {
            let (uv, atlas) = report.atlas.optimize(
                &mesh,
                &request.uv,
                &flags,
                &page.face_ids,
                &page.point_ids,
                request.texture_size,
                &spec.face_ids,
                spec.pins,
                spec.gutter_pixels,
            )?;
            transformed = Some(Layout {
                uv,
                report: from_atlas(atlas, report.selected.clone()),
            });
        }
        if let Some(spec) = page.unfold {
            let edit = crate::uv::layout::Unfold {
                targets: &spec.face_ids,
                anchors: spec.pins,
                relax: spec.relax,
                clearance: spec.gutter_pixels,
            };
            let (uv, atlas) = report.atlas.unfold(
                &mesh,
                &request.uv,
                &flags,
                &page.face_ids,
                &page.point_ids,
                request.texture_size,
                edit,
            )?;
            transformed = Some(Layout {
                uv,
                report: from_atlas(atlas, report.selected.clone()),
            });
        }
        use crate::uv::layout::{BorderAction, BorderEdit};
        let boundary = page
            .sew
            .as_ref()
            .map(|spec| BorderEdit {
                action: BorderAction::Sew,
                fixed: spec.fixed_edge,
                moving: &spec.face_ids,
                clearance: spec.gutter_pixels,
            })
            .or_else(|| {
                page.cut.as_ref().map(|spec| BorderEdit {
                    action: BorderAction::Separate(spec.translate_pixels),
                    fixed: spec.fixed_edge,
                    moving: &spec.face_ids,
                    clearance: spec.gutter_pixels,
                })
            });
        if let Some(edit) = boundary {
            let (uv, atlas) = report.atlas.edit_border(
                &mesh,
                &request.uv,
                &flags,
                &page.face_ids,
                &page.point_ids,
                request.texture_size,
                edit,
            )?;
            transformed = Some(Layout {
                uv,
                report: from_atlas(atlas, report.selected.clone()),
            });
        }
        let marks = match (page.seams, page.seam_angle) {
            (Some(spec), _) => Some(crate::uv::layout::edit_seams(
                &page.face_ids,
                &page.point_ids,
                &flags,
                &spec.addresses,
                spec.marked,
            )?),
            (_, Some(angle)) => Some(crate::uv::layout::mark_dihedral(&mesh, &flags, angle)?),
            _ => None,
        };
        if let Some(changed) = marks {
            let flags: Vec<_> = request
                .edges
                .iter()
                .zip(changed)
                .map(|(&old, bit)| (old & !2) | (u32::from(bit) << 1))
                .collect();
            let edited = measure(
                &mesh,
                &request.uv,
                &flags,
                request.texture_size,
                report.selected.clone(),
            )?;
            seam_edit = Some(SeamResult {
                flags,
                report: edited,
            });
        }
        if let Some(spec) = page.transform {
            let edit = crate::uv::layout::ChartTransform {
                targets: &spec.face_ids,
                point_ids: &page.point_ids,
                arrangement: spec.arrangement,
                translate: spec.translate_pixels,
                degrees: spec.rotate_degrees,
                scale: spec.scale,
                clearance: spec.gutter_pixels,
            };
            let (uv, atlas) = report.atlas.transform_stack(
                &mesh,
                &request.uv,
                &flags,
                &page.face_ids,
                request.texture_size,
                edit,
                crate::uv::layout::MirrorStack {
                    pairs: &spec.mirror_pairs,
                    domains: page.domains.as_deref(),
                },
            )?;
            let mut next = from_atlas(atlas, report.selected.clone());
            next.margin_preserved = page
                .packed_margin
                .map(|margin| report.atlas.preserves_margin(&next.atlas, margin));
            transformed = Some(Layout { uv, report: next });
        } else if page.packed_margin.is_some() {
            return Err("Missing UV transform for packed margin comparison".into());
        }
        if let Some(minimum) = report
            .atlas
            .coverage_threshold(page.gutter_pixels, page.tile_margin)?
        {
            let c = report.atlas.domain_coverage(
                &mesh,
                &request.uv,
                &page.face_ids,
                &page.mirror_pairs,
                page.domains.as_deref(),
                request.texture_size,
                minimum,
            )?;
            coverage = Some(Coverage::from_measurement(c, minimum));
        } else if !page.mirror_pairs.is_empty() {
            return Err("Specify gutterPixels to inspect shared charts".into());
        }
        Some(
            facets
                .into_iter()
                .map(|item| SurfaceFace {
                    measurement: page.triangle_samples.then(|| FaceRead {
                        tile: tile_address(item.bounds),
                        reference_texels_per_meter: reference,
                        centimeters_per_tile: centimeters,
                        triangles: std::mem::take(&mut samples),
                    }),
                    face_id: item.polygon,
                    point_ids: item.vertices,
                    opposite_face_ids: item.neighbors,
                    cuts: item.cuts,
                    physical_cuts: item.physical_cuts,
                    signed_area: item.signed_area,
                    degenerate: item.degenerate,
                    folded: item.folded,
                    mean_stretch: item.stretch,
                    max_anisotropy: item.max_anisotropy,
                    triangle_witness: item.triangle_witness,
                    local_texels_per_meter: item.local_texels_per_unit,
                    minimum: item.bounds.0,
                    maximum: item.bounds.1,
                })
                .collect(),
        )
    } else {
        None
    };
    Ok(Probe {
        report,
        addresses,
        surface,
        domain_summary,
        coverage,
        auto_coverage,
        transformed,
        seam_edit,
        pin_positions,
        picked,
    })
}

fn measure(
    mesh: &PolyMesh,
    coordinates: &[[f32; 2]],
    edges: &[u32],
    texture: u32,
    selected: Vec<usize>,
) -> Result<Report, String> {
    let seams: Vec<_> = edges.iter().map(|flags| flags & 2 != 0).collect();
    let atlas = Atlas::analyze(mesh, coordinates, &seams, texture)?;
    Ok(from_atlas(atlas, selected))
}

fn from_atlas(atlas: Atlas, selected: Vec<usize>) -> Report {
    Report {
        islands: atlas.groups.len(),
        face_island: atlas.labels.clone(),
        uv_areas: atlas.area.clone(),
        density: atlas.texels_per_unit.clone(),
        mean: atlas.average,
        minimum: atlas.extent.0,
        maximum: atlas.extent.1,
        fits: atlas.in_unit_square(),
        selected,
        packed_mean: None,
        margin_preserved: None,
        atlas,
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Density {
    source: crate::studio_edge_split::Source,
    selection: Vec<usize>,
    texture_size: u32,
    density: f64,
    restore_packed: bool,
    #[serde(default)]
    complete_charts: bool,
    packed_margin: Option<f64>,
}

#[derive(Serialize)]
struct Layout {
    uv: Vec<[f32; 2]>,
    report: Report,
}

fn scale_density(input: &[u8]) -> Result<Layout, String> {
    let Density {
        source,
        selection,
        texture_size,
        density,
        restore_packed,
        complete_charts,
        packed_margin,
    } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(1..=16384).contains(&texture_size)
        || !density.is_finite()
        || density <= 0.
        || (restore_packed
            && (!selection.is_empty() || texture_size != 1 || !(1e-6..=100.).contains(&density)))
    {
        return Err("Invalid UV density target or packed layout parameters".into());
    }
    let goal = if restore_packed {
        DensityGoal::UniformScale(density)
    } else {
        DensityGoal::Charts {
            faces: &selection,
            rate: density,
            complete: complete_charts,
        }
    };
    layout(source, &selection, texture_size, goal, packed_margin)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Average {
    source: crate::studio_edge_split::Source,
}

fn average(input: &[u8]) -> Result<Layout, String> {
    let Average { source } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let selection = (0..source.faces.len()).collect::<Vec<_>>();
    layout(source, &selection, 1, DensityGoal::ConserveArea, None)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PinnedStrip {
    source: crate::studio_edge_split::Source,
    rows: usize,
    pins: Vec<bool>,
}

// A regular grid bent across columns is intrinsically flat. The pinned
// first band fixes the scale along its free boundary and stays untouched.
fn pin_strip(input: &[u8]) -> Result<Layout, String> {
    let PinnedStrip { source, rows, pins } =
        serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = source.checked_mesh()?;
    let (uv, edges) = layers(&source);
    let seams: Vec<_> = edges.iter().map(|flags| flags & 2 != 0).collect();
    let (uv, atlas) = Atlas::develop_columns(&mesh, &uv, &seams, rows, &pins)?;
    Ok(Layout {
        uv,
        report: from_atlas(atlas, (0..mesh.faces.len()).collect()),
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_pin_strip_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_pin_strip_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, pin_strip) }
}

fn planar<const DEVELOP: bool>(input: &[u8]) -> Result<Layout, String> {
    let Average { source } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = source.checked_uv_mesh()?;
    let (_, flags) = layers(&source);
    let seams: Vec<_> = flags.iter().map(|flags| flags & 2 != 0).collect();
    let (uv, atlas) = crate::uv::layout::project_seams(&mesh, &seams, DEVELOP)?;
    let report = from_atlas(atlas, (0..mesh.faces.len()).collect());
    Ok(Layout { uv, report })
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_planar_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_planar_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, planar::<false>) }
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_developable_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_developable_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, planar::<true>) }
}

fn layout(
    source: crate::studio_edge_split::Source,
    selection: &[usize],
    texture_size: u32,
    goal: DensityGoal<'_>,
    packed_margin: Option<f64>,
) -> Result<Layout, String> {
    let mesh = source.checked_uv_mesh()?;
    if packed_margin.is_some() && mesh.faces.len() > 128 {
        return Err("Check the packed margin on at most 128 faces".into());
    }
    let (coordinates, edges) = layers(&source);
    let seams: Vec<_> = edges.iter().map(|flags| flags & 2 != 0).collect();
    let edit = Atlas::normalize_with_margin(
        &mesh,
        &coordinates,
        &seams,
        texture_size,
        goal,
        packed_margin,
    )?;
    let mut report = from_atlas(edit.measurement, selection.to_vec());
    report.margin_preserved = edit.margin_preserved;
    Ok(Layout {
        uv: edit.coordinates,
        report,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pack {
    source: crate::studio_edge_split::Source,
    shell: Option<Shell>,
    selection: Vec<usize>,
    margin: f64,
    #[serde(default)]
    restore_quads: Option<f64>,
    #[serde(default)]
    restore_caps: Option<f64>,
    #[serde(default)]
    restore_panels: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Align {
    source: crate::studio_edge_split::Source,
    selection: Vec<usize>,
}

fn align_rectangles(input: &[u8]) -> Result<Layout, String> {
    let Align { source, selection } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = source.checked_mesh()?;
    let (uv, edges) = layers(&source);
    let seams: Vec<_> = edges.iter().map(|flags| flags & 2 != 0).collect();
    let before = Atlas::analyze(&mesh, &uv, &seams, 1)?;
    let (uv, atlas) = before.straighten(&mesh, &uv, &seams, 1, &selection)?;
    Ok(Layout {
        uv,
        report: from_atlas(atlas, selection),
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_align_rectangles_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_align_rectangles_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, align_rectangles) }
}

fn check_cap(geometry: crate::uv::layout::CapGeometry) -> Result<(), String> {
    use crate::uv::layout::CapGeometry;
    match geometry {
        CapGeometry::Outline(outline) => crate::studio_operations::check_weld_faces(&outline),
        CapGeometry::Panel(patch, normals) => {
            crate::studio_operations::check_weld_component(&patch)?;
            crate::studio_operations::check_weld_faces(&patch)?;
            crate::studio_edge_split::prove_separation(&patch, &normals)
        }
    }
}

#[derive(Deserialize)]
enum Shell {
    Solidify,
    Wireframe,
    SolidifyNonmanifold,
    Screw,
}

#[derive(Serialize)]
struct Packed {
    #[serde(flatten)]
    layout: Layout,
    #[serde(skip_serializing_if = "Option::is_none")]
    shell: Option<ShellReceipt>,
}

#[derive(Serialize)]
struct ShellReceipt {
    flags: Vec<u8>,
    threshold: Option<f64>,
}

fn pack<const ROTATE: bool, const SCALED: bool>(input: &[u8]) -> Result<Packed, String> {
    let Pack {
        mut source,
        shell,
        selection,
        margin,
        restore_quads,
        restore_caps,
        restore_panels,
    } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if let Some(kind) = shell {
        use crate::uv::layout::{QuadProjection::*, layout_quads};
        if !ROTATE
            || SCALED
            || restore_quads.or(restore_caps).or(restore_panels).is_some()
            || source.faces.iter().any(|f| !f.flags.is_empty())
        {
            return Err("select an original shell without edge flags for automatic packing".into());
        }
        let (mode, sizes): (_, &[(usize, usize)]) = match kind {
            Shell::Solidify => (Rectangular, &[(6, 8)]),
            Shell::Wireframe => (Faceted, &[(48, 40)]),
            Shell::SolidifyNonmanifold => (Split, &[(14, 16)]),
            Shell::Screw => (Split, &[(32, 32), (64, 64)]),
        };
        // The source validator needs the declared cuts before checking
        // coincident points on separate sheets.
        for face in &mut source.faces {
            if let Some(cuts) = mode.initial_seams(face.points.len()) {
                face.flags = cuts.into_iter().map(|cut| u8::from(cut) << 1).collect();
            }
        }
        let mesh = source.checked_uv_mesh()?;
        let result = layout_quads(&mesh, &selection, sizes, mode, margin)?;
        return Ok(Packed {
            layout: Layout {
                uv: result.packed.coordinates,
                report: from_atlas(result.packed.measurement, selection),
            },
            shell: Some(ShellReceipt {
                flags: result
                    .seams
                    .into_iter()
                    .map(|cut| u8::from(cut) << 1)
                    .collect(),
                threshold: result.threshold,
            }),
        });
    }
    use crate::uv::layout::{ChartPacking, Restoration::*};
    let restore = match (restore_quads, restore_caps, restore_panels) {
        (None, None, None) => None,
        (Some(rate), None, None) => Some(SeparateQuads(rate)),
        (None, Some(rate), None) => Some(Outlines(rate)),
        (None, None, Some(rate)) => Some(Panels(rate)),
        _ => return Err("specify only one density restoration mode".into()),
    };
    let mesh = source.checked_uv_mesh()?;
    let (uv, edges) = layers(&source);
    let seams: Vec<_> = edges.iter().map(|flags| flags & 2 != 0).collect();
    let result = Atlas::pack_selection(
        &mesh,
        &uv,
        &seams,
        ChartPacking {
            faces: &selection,
            relative: SCALED,
            quarter_turns: ROTATE,
            margin,
            restore,
        },
        check_cap,
    )?;
    let mut report = from_atlas(result.measurement, selection);
    report.packed_mean = restore.map(|_| result.normalized_density);
    Ok(Packed {
        layout: Layout {
            uv: result.coordinates,
            report,
        },
        shell: None,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_pack_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_pack_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, pack::<true, false>) }
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_pack_fixed_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_pack_fixed_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe {
        crate::studio_operations::run_json(input, len, output, capacity, pack::<false, false>)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_pack_scaled_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_pack_scaled_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, pack::<false, true>) }
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_average_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_average_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, average) }
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_density_margin_v1() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_density_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_density_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, scale_density) }
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint, readable input and writable output buffers of the given sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_probe_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, execute) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cylinder {
    source: crate::studio_edge_split::Source,
    selection: Vec<usize>,
    align: String,
}

// The indexed pipe is centred on object Z. A branch crossing belongs
// to the individual side quad, never to the shared point.
fn cylinder(input: &[u8]) -> Result<Layout, String> {
    let Cylinder {
        source,
        selection,
        align,
    } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = source.checked_mesh()?;
    let (mut uv, edges) = layers(&source);
    let quarter_turns = match align.as_str() {
        "POLAR_ZX" => 1,
        "POLAR_ZY" => 2,
        _ => return Err("Unknown polar axis".into()),
    };
    if selection.len() != 12 {
        return Err("Select the twelve pipe sides".into());
    }
    if uv.is_empty() {
        uv.resize(edges.len(), [0.; 2]);
    }
    crate::uv::layout::cylinder_band(
        &mesh,
        &mut uv,
        crate::uv::layout::BandMapping::Unit {
            sides: &selection,
            quarter_turns,
        },
    )?;
    let report = measure(&mesh, &uv, &edges, 1, selection)?;
    Ok(Layout { uv, report })
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_cylinder_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_cylinder_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, cylinder) }
}

fn layers(source: &crate::studio_edge_split::Source) -> (Vec<[f32; 2]>, Vec<u32>) {
    let mut uv = Vec::new();
    let mut edges = Vec::new();
    for face in &source.faces {
        uv.extend_from_slice(&face.uv0);
        if face.flags.is_empty() {
            edges.resize(edges.len() + face.points.len(), 0);
        } else {
            edges.extend(face.flags.iter().copied().map(u32::from));
        }
    }
    (uv, edges)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seams {
    source: crate::studio_edge_split::Source,
    angle: Option<f64>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Charts {
    flags: Vec<u32>,
    face_island: Vec<usize>,
    island_area: Vec<f64>,
}

fn seams(input: &[u8]) -> Result<Charts, String> {
    let Seams { source, angle } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = source.checked_uv_mesh()?;
    let (uv, mut flags) = layers(&source);
    if let Some(limit) = angle {
        let old: Vec<_> = flags.iter().map(|mask| mask & 2 != 0).collect();
        let marks = crate::uv::layout::mark_dihedral(&mesh, &old, limit)?;
        for (mask, seam) in flags.iter_mut().zip(marks) {
            *mask |= u32::from(seam) << 1;
        }
    }
    let metrics = if uv.is_empty() {
        let seams: Vec<_> = flags.iter().map(|mask| mask & 2 != 0).collect();
        from_atlas(Atlas::from_seams(&mesh, &seams)?, vec![])
    } else {
        measure(&mesh, &uv, &flags, 1, vec![])?
    };
    let island_area = metrics
        .face_island
        .iter()
        .map(|&id| metrics.uv_areas[id])
        .collect();
    Ok(Charts {
        flags,
        face_island: metrics.face_island,
        island_area,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_uv_seams_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_uv_seams_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, seams) }
}
