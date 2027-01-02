//! JSON transport for the model paint projector.
fn encoded_bytes(bytes: Vec<u8>) -> Result<String, String> {
    use std::fmt::Write;
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(encoded, "{byte:02x}").map_err(|e| e.to_string())?;
    }
    Ok(encoded)
}

/// Private projection only. The caller must independently verify the saved
/// frame, pivot, selection, draw provenance and current view before tracing.
fn pixel_ray(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::{
        instancing::Trs,
        math::Vec3,
        spatial::pixel_ray::{Depth, RasterView},
    };

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields, rename_all = "camelCase")]
    enum Envelope {
        PixelRay(Raster),
        NativePixelRay(NativeRaster),
    }
    #[derive(serde::Deserialize, serde::Serialize)]
    #[serde(deny_unknown_fields)]
    struct Previous {
        experiment: String,
        source: String,
    }
    #[derive(serde::Deserialize, serde::Serialize)]
    #[serde(deny_unknown_fields, rename_all = "camelCase")]
    struct Sample {
        saved_edit: String,
        previous: Previous,
        binding: String,
        part: String,
        view_token: String,
        left: u32,
        top: u32,
        width: u32,
        height: u32,
    }
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields, rename_all = "camelCase")]
    struct Raster {
        sample: Sample,
        pivot: [f64; 3],
        angles: [f32; 2],
        center: [f32; 3],
        radius: f32,
        fit: [f32; 2],
        pan: [f32; 2],
        use_perspective: bool,
        perspective_scale: f32,
        clip_depth: [f32; 2],
        depth_scale: f32,
        offset: [f32; 3],
        scale: [f32; 3],
        rotation: [f32; 4],
    }

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields, rename_all = "camelCase")]
    struct NativeRaster {
        sample: Sample,
        pivot: [f64; 3],
        clip_columns: [[f32; 4]; 4],
        offset: [f32; 3],
        scale: [f32; 3],
        rotation: [f32; 4],
    }

    let request: Envelope = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let (s, pivot, offset, scale, rotation) = match &request {
        Envelope::PixelRay(r) => (&r.sample, r.pivot, r.offset, r.scale, r.rotation),
        Envelope::NativePixelRay(r) => (&r.sample, r.pivot, r.offset, r.scale, r.rotation),
    };
    if [
        &s.saved_edit,
        &s.previous.experiment,
        &s.previous.source,
        &s.binding,
        &s.part,
        &s.view_token,
    ]
    .iter()
    .any(|key| key.is_empty())
    {
        return Err("Missing saved raster identity or depth scale".into());
    }
    let pose = Trs {
        translation: offset.map(f64::from),
        rotation: rotation.map(f64::from),
        scale: scale.map(f64::from),
    };
    let size = [s.width, s.height];
    let pixel = [s.left, s.top];
    let ray = match &request {
        Envelope::NativePixelRay(r) => {
            crate::spatial::pixel_ray::Segment::from_clip(size, pixel, r.clip_columns, &pose)
        }
        Envelope::PixelRay(r) => {
            if !r.depth_scale.is_finite() || r.depth_scale <= 0. {
                return Err("Missing saved raster identity or depth scale".into());
            }
            let [a, b] = r.clip_depth.map(f64::from);
            let depth = if r.use_perspective {
                Depth::Perspective {
                    inverse_distance: r.perspective_scale.into(),
                    a,
                    b,
                }
            } else if r.perspective_scale == 0. && a == 0. {
                Depth::Parallel {
                    scale: r.depth_scale.into(),
                    bias: b,
                }
            } else {
                return Err("Inconsistent parallel projection".into());
            };
            let view = RasterView {
                size,
                angles: r.angles.map(f64::from),
                center: r.center.map(f64::from),
                radius: r.radius.into(),
                fit: r.fit.map(f64::from),
                pan: r.pan.map(f64::from),
                depth,
            };
            view.segment(pixel, &pose)
        }
    }
    .and_then(|segment| segment.in_frame([1, -3, 2], Vec3::from_array(pivot)))
    .ok_or("Invalid saved projection or part pose")?;
    Ok(serde_json::json!({
        "sample":s, "pivot":pivot, "origin":ray.origin.to_array(),
        "direction":ray.direction.to_array(), "far":ray.far
    }))
}

fn project(input: &[u8]) -> Result<serde_json::Value, String> {
    let value: serde_json::Value = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if value.get("stencil").is_some() {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Placement {
            stencil: crate::model_paint::Stencil,
        }
        let request: Placement = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let points = crate::model_paint::stencil_path(request.stencil)?;
        return Ok(serde_json::json!({"points": points}));
    }
    if value.get("pixelRay").is_some() || value.get("nativePixelRay").is_some() {
        return pixel_ray(input);
    }
    if let Some(tip) = value.get("tip_rgba").and_then(|v| v.as_str()) {
        let mask = crate::model_paint::tip_alpha8(256, tip)?;
        return Ok(serde_json::json!({"alpha8": encoded_bytes(mask)?}));
    }
    if let Some(channels) = value.get("atlas_png") {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Channels<'a> {
            size: usize,
            color: &'a str,
            #[serde(borrow)]
            coverage: Option<&'a str>,
        }
        let data: Channels = serde::Deserialize::deserialize(channels).map_err(|e: serde_json::Error| e.to_string())?;
        let png = crate::model_paint::atlas_png(data.size, data.color, data.coverage)?;
        return Ok(serde_json::json!({"png": encoded_bytes(png)?}));
    }
    if value.get("region").is_some() {
        let request = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let masks = crate::model_paint::region_mask(request)?;
        return Ok(serde_json::json!({"masks": masks}));
    }
    if value.get("recolor").is_some() {
        let request = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let patch = crate::model_paint::recolor(request)?;
        return Ok(serde_json::json!({"palette": patch}));
    }
    if value.get("pixels").is_some() {
        let request = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let samples = crate::model_paint::samples(request)?;
        return Ok(serde_json::json!({"samples": samples}));
    }
    if value.get("pixel").is_some() {
        let request = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let sample = crate::model_paint::sample(request)?;
        return Ok(serde_json::json!({"sample": sample}));
    }
    if value.get("scope").is_some() {
        let request = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let scope = crate::model_paint::paint_scope(request)?;
        return serde_json::to_value(scope).map_err(|e| e.to_string());
    }
    if value.get("atlas").is_some() {
        let request = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let spans = crate::model_paint::atlas_trace(request)?;
        return Ok(serde_json::json!({"spans": spans}));
    }
    if value.get("rays").is_some() {
        let request = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let spans = crate::model_paint::trace(request)?;
        return Ok(serde_json::json!({"spans": spans}));
    }
    if value.get("layers").is_some() {
        let finish = serde_json::from_value(value).map_err(|e| e.to_string())?;
        let passes = crate::model_paint::compose(finish)?;
        return Ok(serde_json::json!({"passes": passes}));
    }
    let request = serde_json::from_value(value).map_err(|e| e.to_string())?;
    let spans = crate::model_paint::project(request)?;
    Ok(serde_json::json!({"spans": spans}))
}

/// # Safety
/// Caller provides disjoint readable input and writable output for the indicated sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_model_paint_v1(
    input: *const u8, len: usize, output: *mut u8, capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, project) }
}
