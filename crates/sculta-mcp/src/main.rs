//! sculta-mcp: Compact stdio JSON-RPC 2.0 MCP server (~1,000 o200k tokens across 4 tools).
//!
//! Tools:
//!   1. `eval`    — Execute transactional Sculta-Pipe code; returns compact state & spatial diff
//!   2. `inspect` — Return scene invariants/tags or a domain topic spec without mutating state
//!   3. `tx`      — Copy-on-write snapshot control (`checkpoint`, `rollback`, `undo`, `reset`)
//!   4. `export`  — Export `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.blend` (via Blender bridge), or inline previews

use sculta_core::invariants::DisplayVolume;
use sculta_core::render::{preview_size, render_view_bytes, PreviewFormat};
use sculta_core::Scene;
use sculta_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE};
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

/// Opt-in file-access roots (`--root DIR`, repeatable, or `SCULTA_MCP_ROOT=DIR[:DIR]`).
/// Empty = unrestricted (previous behaviour).
static ROOTS: OnceLock<Vec<PathBuf>> = OnceLock::new();

use sculta_core::fs_roots::parse_roots_from;

fn check_inside_roots(roots: &[PathBuf], p: &str, what: &str) -> Result<(), String> {
    sculta_core::fs_roots::check_inside_roots(roots, p, what).map_err(|e| format!("ERR: {e}"))
}

fn check_out_paths(paths: &[String]) -> Result<(), String> {
    let roots = ROOTS.get().map(Vec::as_slice).unwrap_or(&[]);
    for p in paths {
        check_inside_roots(roots, p, "output path")?;
    }
    Ok(())
}

struct ExportOptions<'a> {
    part: Option<&'a str>,
    is_scene: bool,
    size: usize,
    view: &'a str,
    mode: sculta_core::RenderMode,
    inline: bool,
}

struct InlineImage {
    format: PreviewFormat,
    bytes: Vec<u8>,
}

struct ToolCallResult {
    is_error: bool,
    text: String,
    images: Vec<InlineImage>,
}

impl ToolCallResult {
    fn ok_with_images(text: impl Into<String>, images: Vec<InlineImage>) -> Self {
        Self {
            is_error: false,
            text: text.into(),
            images,
        }
    }

    fn err(text: impl Into<String>) -> Self {
        Self {
            is_error: true,
            text: text.into(),
            images: Vec::new(),
        }
    }
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// A canned instruction for an agent, with one optional argument placed between two pieces of
/// text. `bin/sculta-mcp.mjs` serves the same prompts and resources; keep the two in step.
struct Prompt {
    name: &'static str,
    description: &'static str,
    argument: &'static str,
    argument_description: &'static str,
    /// Stands in for a missing or blank argument.
    fallback: &'static str,
    before: &'static str,
    after: &'static str,
}

const PROMPTS: [Prompt; 3] = [
    Prompt {
        name: "print-ready-part",
        description: "Model a part in millimetres, prove it is printable, and write a preview and a 3MF file.",
        argument: "part",
        argument_description: "Part to prepare; the whole scene if omitted.",
        fallback: "the whole scene",
        before: "Get ",
        after: " ready for 3D printing with Sculta. Begin the script with units(\"mm\") and send it to eval with strict=true, so a broken solid is rolled back. Next call inspect with part set to each part's name: the solid must be closed (WT=ok NM=0 B=0), its bbox should start at z=0 so that it rests on the print bed, and wall_min and wall_p01 should be at least 1.2 mm, or the minimum the user gave for their printer. Call inspect with lint=true for loose shells and other faults, correct them with eval, and measure again. Once everything passes, call export once with paths=[\"preview.png\", \"print.3mf\"], plus part for a single part or scene=true for all parts. Look at the preview, then report the size, the thinnest wall and the files written.",
    },
    Prompt {
        name: "visual-review",
        description: "Judge the shape and proportions of a part from its measurements, several views and a section.",
        argument: "part",
        argument_description: "Part to review; the whole scene if omitted.",
        fallback: "the whole scene",
        before: "Review how ",
        after: " looks before it is exported from Sculta. Start with the numbers: call inspect with part set to the part's name for size, symmetry and walls (no arguments for the whole scene), then inspect with lint=true for its findings. Then look at it: call export with a .png path and view=\"quad\", again with view=\"iso\" and size=1024, and once more with mode=\"section\" to see the inside; add part for a single part or scene=true for all parts. Compare the pictures with what was asked for: outline, proportions, edge softness, how details sit on the surface, and hollow or solid areas. Name the most visible problem first, change only the lines that cause it with eval, and render the same views again. Export the final model only when both the numbers and the pictures are right.",
    },
    Prompt {
        name: "assembly-check",
        description: "Check that the parts of a scene rest, touch and clear each other as intended, then export it.",
        argument: "parts",
        argument_description: "Parts to check, separated by commas; every part in the scene if omitted.",
        fallback: "every part in the scene",
        before: "Check the fit of ",
        after: " in Sculta. Call inspect without arguments to list the parts with their positions, and inspect with topic=\"scene\" for the assert syntax. Decide for each pair whether it should touch, be joined or keep a gap. Call inspect with lint=true and compare its contacts line and findings with that plan: look for floating parts, overlaps and gaps too small to be meant. State the plan as checks in an eval call, using assert with grounded(part) for what stands on the floor, connected() when all parts must hang together, connected(part) for a part that must be one piece, and clearance(a, b) compared with the gap you want, or with 0.001 for parts that touch. Move or resize the parts that fail and repeat until all checks pass. Finish with export using scene=true and paths=[\"assembly.png\", \"assembly.glb\"], confirm in the picture that no part is missing, and list any contact you left on purpose.",
    },
];

/// A piece of the language specification served as plain text.
struct Resource {
    uri: &'static str,
    name: &'static str,
    description: &'static str,
}

const RESOURCE_MIME: &str = "text/plain";
const SPEC_URI: &str = "sculta://spec";

const RESOURCES: [Resource; 8] = [
    Resource {
        uri: "sculta://spec",
        name: "Sculta-Pipe specification",
        description: "Short specification of the modeling language.",
    },
    Resource {
        uri: "sculta://spec/patterns",
        name: "Modeling patterns",
        description: "Ways to build detailed props from several parts.",
    },
    Resource {
        uri: "sculta://spec/deform",
        name: "Deforming and blending",
        description: "Hollowing, bending, surface mapping and smooth blends.",
    },
    Resource {
        uri: "sculta://spec/curves",
        name: "Sketches and curves",
        description: "2D profiles, splines, extrusions and sweeps.",
    },
    Resource {
        uri: "sculta://spec/uv",
        name: "UVs and vertex colors",
        description: "Unwrapping, tangents, vertex colors and decimation.",
    },
    Resource {
        uri: "sculta://spec/normals",
        name: "Normals and shading",
        description: "Smooth and flat shading, normals and tangents.",
    },
    Resource {
        uri: "sculta://spec/remesh",
        name: "Repair and import",
        description: "Mesh repair, remeshing, plane cuts and file import.",
    },
    Resource {
        uri: "sculta://spec/scene",
        name: "Scenes and assertions",
        description: "Groups, instances and checks between parts.",
    },
];

impl Prompt {
    fn listing(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "arguments": [{
                "name": self.argument,
                "description": self.argument_description,
                "required": false
            }]
        })
    }

    fn message(&self, arguments: Option<&Value>) -> Value {
        let target = arguments
            .and_then(|args| args.get(self.argument))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|given| !given.is_empty())
            .unwrap_or(self.fallback);
        let text = [self.before, target, self.after].concat();
        json!({
            "description": self.description,
            "messages": [{ "role": "user", "content": { "type": "text", "text": text } }]
        })
    }
}

impl Resource {
    fn listing(&self) -> Value {
        json!({
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mimeType": RESOURCE_MIME
        })
    }

    fn contents(&self) -> Result<Value, String> {
        let text = match self.uri.strip_prefix(SPEC_URI).and_then(|rest| rest.strip_prefix('/')) {
            Some(topic) => spec_topic(topic)?,
            None => SPEC_PIPE,
        };
        Ok(json!({
            "contents": [{ "uri": self.uri, "mimeType": RESOURCE_MIME, "text": text }]
        }))
    }
}

fn get_prompt(params: &Value) -> Result<Value, String> {
    let wanted = params.get("name").and_then(Value::as_str);
    match PROMPTS.iter().find(|p| Some(p.name) == wanted) {
        Some(prompt) => Ok(prompt.message(params.get("arguments"))),
        None => Err(format!("unknown prompt; use one of: {}", PROMPTS.each_ref().map(|p| p.name).join(", "))),
    }
}

fn read_resource(params: &Value) -> Result<Value, String> {
    let wanted = params.get("uri").and_then(Value::as_str);
    match RESOURCES.iter().find(|r| Some(r.uri) == wanted) {
        Some(resource) => resource.contents(),
        None => Err(format!("unknown resource; use one of: {}", RESOURCES.each_ref().map(|r| r.uri).join(", "))),
    }
}

// Error codes that JSON-RPC 2.0 defines.
const PARSE_ERROR: i32 = -32700;
const INVALID_REQUEST: i32 = -32600;
const METHOD_NOT_FOUND: i32 = -32601;
const INVALID_PARAMS: i32 = -32602;

/// The JSON-RPC reply to request `id`: its result, or an error as `(code, message)`.
fn rpc_reply(id: &Value, outcome: Result<Value, (i32, String)>) -> Value {
    let mut reply = json!({ "jsonrpc": "2.0", "id": id });
    match outcome {
        Ok(result) => reply["result"] = result,
        Err((code, message)) => reply["error"] = json!({ "code": code, "message": message }),
    }
    reply
}

/// Answer the prompt and resource methods. An `Err` is a message about invalid parameters.
fn guidance(method: &str, params: &Value) -> Result<Value, String> {
    match method {
        "prompts/list" => Ok(json!({ "prompts": PROMPTS.each_ref().map(Prompt::listing) })),
        "prompts/get" => get_prompt(params),
        "resources/list" => Ok(json!({ "resources": RESOURCES.each_ref().map(Resource::listing) })),
        _ => read_resource(params),
    }
}

fn tools_schema() -> Value {
    let previews = if PreviewFormat::JPEG_ENABLED { ".png/.jpg/.jpeg" } else { ".png" };
    json!([
        {
            "name": "eval",
            "description": format!("Run Sculta-Pipe (strict=true auto-rolls back; auto-lints; out[] exports; inline=false skips {previews} embed).\n{SPEC_PIPE}"),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "inline": { "type": "boolean" },
                    "mode": { "type": "string", "enum": ["shaded", "section", "wire", "scale"] },
                    "out": { "type": "array", "items": { "type": "string" }, "description": format!("Export/render paths ({previews} return inline).") },
                    "part": { "type": "string" },
                    "scene": { "type": "boolean", "description": "All parts." },
                    "size": { "type": "integer" },
                    "strict": { "type": "boolean" },
                    "view": { "type": "string", "enum": ["quad", "front", "back", "right", "left", "top", "iso"] }
                },
                "required": ["code"]
            }
        },
        {
            "name": "inspect",
            "description": "Scene invariants, single-part features, full lint/contacts, or topic spec.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "lint": { "type": "boolean" },
                    "part": { "type": "string" },
                    "topic": {
                        "type": "string",
                        "enum": ["patterns", "deform", "curves", "uv", "normals", "remesh", "scene", "stdlib", "limits"],
                        "description": "Spec topic."
                    }
                }
            }
        },
        {
            "name": "tx",
            "description": "CoW snapshot (eval strict=true auto-rolls back errors).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["checkpoint", "rollback", "undo", "reset"] },
                    "tag": { "type": "string" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "export",
            "description": "Export .glb/.step/.3mf/.stl/.obj/.svg/.png (inline=false skips PNG embed).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "inline": { "type": "boolean" },
                    "part": { "type": "string" },
                    "path": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "scene": { "type": "boolean", "description": "All parts." },
                    "mode": { "type": "string", "enum": ["shaded", "section", "wire", "scale"] },
                    "size": { "type": "integer", "description": "Preview px." },
                    "view": { "type": "string", "description": "quad|front|back|right|left|top|iso" }
                }
            }
        }
    ])
}

fn collect_eval_out_paths(args: &Value) -> Result<Vec<String>, String> {
    let Some(val) = args.get("out") else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err("ERR: 'out' path must be non-empty".to_string());
        }
        out.push(trimmed.to_string());
        return Ok(out);
    }
    let Some(arr) = val.as_array() else {
        return Err("ERR: 'out' must be a path string or array of path strings".to_string());
    };
    for item in arr {
        let s = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "ERR: every entry in 'out' must be a non-empty string".to_string())?;
        if !out.iter().any(|existing| existing == s) {
            out.push(s.to_string());
        }
    }
    Ok(out)
}

fn collect_export_paths(args: &Value) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(p) = args.get("path") {
        let s = p
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "ERR: 'path' must be a non-empty string".to_string())?;
        out.push(s.to_string());
    }
    if let Some(arr) = args.get("paths") {
        let items = arr
            .as_array()
            .ok_or_else(|| "ERR: 'paths' must be an array of non-empty strings".to_string())?;
        for item in items {
            let s = item
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "ERR: every entry in 'paths' must be a non-empty string".to_string())?;
            if !out.iter().any(|existing| existing == s) {
                out.push(s.to_string());
            }
        }
    }
    if out.is_empty() {
        return Err("ERR: missing 'path' or non-empty 'paths'".to_string());
    }
    Ok(out)
}

/// An optional argument: absent or `null` is `None`; any other value must be readable by `read`,
/// so `"scene": "true"` is an error instead of quietly meaning the default.
fn opt_arg<'a, T>(
    args: &'a Value,
    key: &str,
    kind: &str,
    read: impl FnOnce(&'a Value) -> Option<T>,
) -> Result<Option<T>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => read(v).map(Some).ok_or_else(|| format!("ERR: '{key}' must be {kind}, got {v}")),
    }
}

fn opt_bool(args: &Value, key: &str) -> Result<Option<bool>, String> {
    opt_arg(args, key, "a boolean", Value::as_bool)
}

/// A non-empty string (part names are exact, other fields trimmed), or `None`.
fn opt_str<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    Ok(opt_arg(args, key, "a string", Value::as_str)?
        .map(|s| if key == "part" { s } else { s.trim() })
        .filter(|s| !s.is_empty()))
}

// Validate even fused export options before eval can change the scene.
fn export_options<'a>(args: &'a Value, paths: &[String]) -> Result<ExportOptions<'a>, String> {
    if paths.iter().any(|p| p.to_ascii_lowercase().ends_with(".blend")) {
        return Err("Unsupported Studio export format".into());
    }
    let part = opt_str(args, "part")?;
    let is_scene = opt_bool(args, "scene")?.unwrap_or(false);
    let inline = opt_bool(args, "inline")?.unwrap_or(true);
    if !paths.is_empty() && part.is_some() && is_scene {
        return Err("ERR: Choose 'part' or 'scene=true' for export, not both".into());
    }
    // JSON numbers like 256.0 are integers too. Only preview output uses the u32 size.
    let size = opt_arg(args, "size", "an integer", |v| v.as_f64().filter(|n| n.fract() == 0.0))?
        .unwrap_or(512.0);
    let view = opt_arg(args, "view", "a string", Value::as_str)?.unwrap_or("quad").trim();
    let mode_raw = opt_arg(args, "mode", "a string", Value::as_str)?.unwrap_or("shaded").trim();
    let mode = sculta_core::RenderMode::parse(mode_raw).map_err(|e| format!("ERR: {e}"))?;
    if !PreviewFormat::JPEG_ENABLED && paths.iter().any(|p| {
        Path::new(p).extension().is_some_and(|e| {
            e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg")
        })
    }) {
        return Err("ERR: JPEG previews require a native build with --features jpeg".into());
    }
    if paths.iter().any(|p| PreviewFormat::from_path(Path::new(p)).is_some()) {
        if !(0.0..=u32::MAX as f64).contains(&size) {
            return Err(format!("ERR: 'size' must be a non-negative 32-bit integer, got {size}"));
        }
        if !matches!(view.to_ascii_lowercase().as_str(),
            "quad" | "all" | "front" | "f" | "back" | "b" | "right" | "r" | "left" | "l" | "top" | "t" | "iso" | "hero"
        ) {
            return Err("ERR: 'view' must name a preview angle: quad, front, back, right, left, top, or iso".into());
        }
    }
    Ok(ExportOptions { part, is_scene, size: size as usize, view, mode, inline })
}

fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        return Some((w, h));
    }
    None
}

fn export_single_path(
    scene: &mut Scene,
    p: &str,
    part: Option<&str>,
    is_scene: bool,
    size: usize,
    view: &str,
    mode: sculta_core::RenderMode,
) -> Result<(String, Option<InlineImage>), String> {
    let path = PathBuf::from(p);
    if let Some(parent) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("ERR: {e}"))?;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();

    if let Some(format) = PreviewFormat::from_path(&path) {
        let t0 = Instant::now();
        let opts = sculta_core::render::PreviewOptions {
            mode,
            unit_label: Some(scene.unit.symbol()),
            ..Default::default()
        };
        let bytes = if format == PreviewFormat::Png && mode == sculta_core::RenderMode::Shaded {
            // Saved Studio views depend on the original lighting and framing.
            let mesh = if is_scene { scene.scene_mesh_view() } else { scene.mesh_view(part) }
                .map_err(|e| format!("ERR: {e}"))?;
            sculta_core::studio_preview::render_view_png_with_options(&mesh, size, view, opts)
                .map_err(|e| format!("ERR: {e}"))?
        } else if is_scene {
            scene
                .render_scene_preview(size, view, opts, format)
                .map_err(|e| format!("ERR: {e}"))?
        } else {
            let mesh = scene.mesh_view(part).map_err(|e| format!("ERR: {e}"))?;
            if format == PreviewFormat::Png {
                sculta_core::render::render_view_png_with_options(&mesh, size, view, opts)
                    .map_err(|e| format!("ERR: {e}"))?
            } else {
                render_view_bytes(&mesh, size, view, format).map_err(|e| format!("ERR: {e}"))?
            }
        };
        std::fs::write(&path, &bytes).map_err(|e| format!("ERR: {e}"))?;
        scene.mark_rendered();
        let side = preview_size(size);
        let scope = if is_scene { "scene " } else { "" };
        let mode_tag = if mode == sculta_core::RenderMode::Shaded {
            String::new()
        } else {
            format!(" [{}]", mode.as_str())
        };
        let parts = if is_scene { format!(" (parts={})", scene.part_names().len()) } else { String::new() };
        let msg = format!(
            "OK rendered {side}x{side} {scope}{view}{mode_tag} preview '{p}'{parts} [{:.2}ms]",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        return Ok((msg, Some(InlineImage { format, bytes })));
    }
    if is_scene {
        if ext == "svg" {
            let t0 = Instant::now();
            scene
                .export_blueprint_svg_scene(&path)
                .map_err(|e| format!("ERR: {e}"))?;
            scene.mark_exported();
            let msg = format!(
                "OK drew scene engineering blueprint '{p}' (parts={}) [{:.2}ms]",
                scene.part_names().len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            Ok((msg, None))
        } else {
            let byte_len = scene
                .export_scene_path(&path)
                .map_err(|e| format!("ERR: {e}"))?;
            scene.mark_exported();
            let msg = format!(
                "OK exported multi-node scene '{p}' ({byte_len} bytes, parts={})",
                scene.part_names().len()
            );
            Ok((msg, None))
        }
    } else if ext == "svg" {
        let t0 = Instant::now();
        scene
            .export_blueprint_svg(&path, part)
            .map_err(|e| format!("ERR: {e}"))?;
        scene.mark_exported();
        let msg = format!(
            "OK drew engineering blueprint '{p}' [{:.2}ms]",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok((msg, None))
    } else {
        let inv = scene.export(&path, part).map_err(|e| format!("ERR: {e}"))?;
        scene.mark_exported();
        let msg = format!(
            "OK exported '{p}' V={} F={} WT={} NM={} vol={}",
            inv.verts,
            inv.faces,
            if inv.watertight { "ok" } else { "BAD" },
            inv.non_manifold_edges,
            DisplayVolume(inv.volume)
        );
        Ok((msg, None))
    }
}

fn format_omitted_list(omitted: &[String], total_omitted: usize) -> String {
    if total_omitted > omitted.len() {
        format!(
            "{}, ... (+{} more)",
            omitted.join(", "),
            total_omitted - omitted.len()
        )
    } else {
        omitted.join(", ")
    }
}

fn multi_part_single_export_note(scene: &Scene, part: Option<&str>, is_scene: bool) -> Option<String> {
    if is_scene || part.is_some() {
        return None;
    }
    let (last, omitted, total_omitted) = scene.implicit_single_export_omitted()?;
    let parts = scene.part_names().len();
    let insts = scene.total_instance_count();
    let omitted_str = format_omitted_list(&omitted, total_omitted);
    if insts == 0 {
        Some(format!(
            "NOTE: exported last part '{last}' only (parts={parts}); pass scene=true for all parts [omitted: {omitted_str}]"
        ))
    } else {
        Some(format!(
            "NOTE: exported last part '{last}' only (parts={parts}, instances={insts}); pass scene=true for all parts [omitted: {omitted_str}]"
        ))
    }
}

fn consumed_helper_export_note(scene: &Scene, is_scene: bool) -> Option<String> {
    if !is_scene {
        return None;
    }
    let helpers = scene.consumed_helper_names();
    if helpers.is_empty() {
        return None;
    }
    Some(format!(
        "note: scene includes {} consumed helper(s) [{}]; prefix with '_' or del() to omit",
        helpers.len(),
        helpers.join(", ")
    ))
}

struct ToolOk {
    text: String,
    images: Vec<InlineImage>,
}

impl ToolOk {
    fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            images: Vec::new(),
        }
    }

    fn with_images(text: impl Into<String>, images: Vec<InlineImage>) -> Self {
        Self {
            text: text.into(),
            images,
        }
    }
}

fn handle_tool_call(scene: &mut Scene, name: &str, args: &Value) -> ToolCallResult {
    match handle_tool_call_result(scene, name, args) {
        Ok(ok) => ToolCallResult::ok_with_images(ok.text, ok.images),
        Err(msg) => ToolCallResult::err(msg),
    }
}

fn export_paths(
    scene: &mut Scene,
    paths: &[String],
    options: ExportOptions<'_>,
    mut lines: Vec<String>,
) -> Result<ToolOk, String> {
    let after_eval = !lines.is_empty();
    let ExportOptions { part, is_scene, size, view, mode, inline } = options;
    let mut images = Vec::new();
    for p in paths {
        match export_single_path(scene, p, part, is_scene, size, view, mode) {
            Ok((msg, maybe_image)) => {
                lines.push(msg);
                if inline {
                    if let Some(image) = maybe_image {
                        images.push(image);
                    }
                }
            }
            Err(e) => {
                let detail = e.strip_prefix("ERR: ").unwrap_or(&e);
                let context = if after_eval {
                    format!(" after eval succeeded (scene at r{})", scene.revision())
                } else {
                    String::new()
                };
                lines.push(format!("ERR: export '{p}' failed{context}: {detail}"));
                return Err(lines.join("\n"));
            }
        }
    }
    if let Some(note) = multi_part_single_export_note(scene, part, is_scene) {
        lines.push(note);
    }
    if let Some(note) = consumed_helper_export_note(scene, is_scene) {
        lines.push(note);
    }
    Ok(ToolOk::with_images(lines.join("\n"), images))
}

/// The argument names of each tool, as in `tools_schema()` (a test keeps the two equal).
const TOOL_ARGUMENTS: &[(&str, &[&str])] = &[
    ("eval", &["code", "inline", "mode", "out", "part", "scene", "size", "strict", "view"]),
    ("inspect", &["lint", "part", "topic", "studioLint", "studioChannels", "studioMeasure", "studioExport"]),
    ("tx", &["action", "tag"]),
    ("export", &["inline", "mode", "part", "path", "paths", "scene", "size", "view"]),
];

/// Refuse an argument the tool does not declare, so a typo (`stirct`) or an option the tool
/// does not have (`camera`) is an error instead of being ignored.
fn check_known_arguments(name: &str, args: &Value) -> Result<(), String> {
    let (Some(given), Some((_, valid))) = (
        args.as_object(),
        TOOL_ARGUMENTS.iter().find(|(tool, _)| *tool == name),
    ) else {
        return Ok(());
    };
    match given.keys().find(|k| !valid.contains(&k.as_str())) {
        Some(unknown) => Err(format!(
            "ERR: {name}: unknown argument '{unknown}' (valid: {})",
            valid.join(", ")
        )),
        None => Ok(()),
    }
}

fn handle_tool_call_result(scene: &mut Scene, name: &str, args: &Value) -> Result<ToolOk, String> {
    if !args.is_object() && !args.is_null() {
        return Err("ERR: tool arguments must be an object".into());
    }
    check_known_arguments(name, args)?;
    match name {
        "eval" => {
            let code = args
                .get("code")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "ERR: missing 'code' string".to_string())?;
            let out_paths = collect_eval_out_paths(args)?;
            check_out_paths(&out_paths)?;
            let options = export_options(args, &out_paths)?;
            scene.strict_manifold = opt_bool(args, "strict")?.unwrap_or(true);
            let obs = eval_script(scene, Dialect::Pipe, code).map_err(|e| format!("ERR: {e}"))?;
            let mut lines = vec![obs.text];
            if let Some(crit) = scene.lint(sculta_core::LintOptions::default()).critique_text() {
                lines.push(crit);
            }
            if out_paths.is_empty() {
                return Ok(ToolOk::text(lines.join("\n")));
            }
            export_paths(scene, &out_paths, options, lines)
        }
        "inspect" => {
            if let Some(query) = args.get("studioMeasure") {
                let name = query.get("part").and_then(Value::as_str).ok_or("Missing measurement part")?;
                let mesh = scene.merged_mesh(Some(name)).map_err(|e| e.to_string())?;
                let report = match query.get("kind").and_then(Value::as_str) {
                    Some("section") => {
                        let z = query.get("height").and_then(Value::as_f64)
                            .filter(|v| v.is_finite()).ok_or("Expected a finite section height")?;
                        serde_json::to_value(sculta_core::spatial::section_z(&mesh, z))
                    }
                    Some("clearance") => {
                        let other = query.get("other").and_then(Value::as_str)
                            .filter(|v| *v != name).ok_or("Expected a different target part")?;
                        let target = scene.merged_mesh(Some(other)).map_err(|e| e.to_string())?;
                        serde_json::to_value(sculta_core::spatial::clearance(&mesh, &target))
                    }
                    _ => return Err("Unknown Studio measurement".into()),
                }.map_err(|e| e.to_string())?;
                return Ok(ToolOk::text(report.to_string()));
            }
            if let Some(mode @ (1 | 2)) = args.get("studioExport").and_then(Value::as_u64) {
                return Ok(ToolOk::text(scene.studio_export(mode == 2)?.to_string()));
            }
            if args.get("studioChannels").and_then(Value::as_u64) == Some(1) {
                let mut records = serde_json::Map::new();
                for entry in scene.placed_nodes() {
                    if records.len() >= 128 {
                        return Err("Studio supports up to 128 named parts and instances".into());
                    }
                    records.insert(entry.name.into(), entry.mesh.studio_channels(entry.group)?);
                }
                return Ok(ToolOk::text(Value::Object(records).to_string()));
            }
            let topic = opt_str(args, "topic")?;
            let lint = opt_bool(args, "lint")?.unwrap_or(false);
            let part = opt_str(args, "part")?;
            if let Some(topic) = topic {
                spec_topic(topic)
                    .map(ToolOk::text)
                    .map_err(|e| format!("ERR: {e}"))
            } else if lint {
                let rep = scene.lint(sculta_core::LintOptions::default());
                if args.get("studioLint").and_then(Value::as_u64) == Some(1) {
                    let complete = !rep.findings.iter().any(|f| f.code.ends_with("_INCOMPLETE"));
                    return Ok(ToolOk::text(json!({
                        "schema": 1, "complete": complete, "report": rep,
                    }).to_string()));
                }
                Ok(ToolOk::text(rep.full_text()))
            } else if let Some(part) = part {
                let mut text = scene.observe_part(part).map_err(|e| format!("ERR: {e}"))?;
                if let Ok((name, feats)) = scene.features_owned(Some(part)) {
                    text.push('\n');
                    text.push_str(&feats.summary(&name, scene.unit));
                }
                Ok(ToolOk::text(text))
            } else {
                let mut text = scene.observe(0.0, None).text;
                // Keep the compact upstream eval response. Studio reads the authoritative
                // member list only on inspect, within its 128-object editing budget.
                let parts = scene.part_names();
                if parts.len() <= 128 {
                    text.push_str("\n@parts ");
                    text.push_str(&json!(parts).to_string());
                }
                if scene.total_instance_count() <= 128 {
                    for (set, member) in scene.instance_members() {
                        // A variable may have been reassigned or deleted. Name equality
                        // alone cannot establish that its current value is the prototype.
                        let source_part = member.source.as_deref().filter(|id| {
                            scene.get_scalar(id).is_none() && scene.get_part(id).is_ok_and(|current| {
                                std::sync::Arc::as_ptr(current) == member.captured.as_ptr()
                            })
                        });
                        text.push_str("\n@instance ");
                        text.push_str(&json!({
                            "name": member.name,
                            "set": set,
                            "source": member.source.as_deref(),
                            "sourcePart": source_part,
                            "setCollision": scene.set_collision(set),
                            "group": member.group,
                            "translation": member.trs.translation,
                            "rotation": member.trs.rotation,
                            "scale": member.trs.scale,
                        }).to_string());
                    }
                }
                if !text.contains("\nsync: ") {
                    if let Some(sync) = scene.sync_status(false) {
                        text.push('\n');
                        text.push_str(&sync);
                    }
                }
                Ok(ToolOk::text(text))
            }
        }
        "tx" => {
            let action = opt_arg(args, "action", "a string", Value::as_str)?.unwrap_or("");
            let tag_opt = opt_str(args, "tag")?;
            let msg = match action {
                "checkpoint" => {
                    let tag = tag_opt.unwrap_or("default");
                    scene.checkpoint(tag);
                    format!(
                        "OK checkpoint '{tag}' saved (parts={}, rev=r{})",
                        scene.part_names().len(),
                        scene.revision()
                    )
                }
                "rollback" => {
                    let rolled = match tag_opt {
                        Some(tag) => scene.rollback(tag).map(|()| tag.to_string()),
                        None => scene.rollback_latest(),
                    };
                    rolled
                        .map(|tag| format!("OK rolled back to '{tag}'\n{}", scene.observe(0.0, None).text))
                        .map_err(|e| format!("ERR: {e}"))?
                }
                "undo" => scene
                    .undo()
                    .map(|_| format!("OK undo\n{}", scene.observe(0.0, None).text))
                    .map_err(|e| format!("ERR: {e}"))?,
                "reset" => {
                    // A fresh scene keeps the --root limit on load()/import().
                    let roots = scene.fs_import_roots().to_vec();
                    let allow = scene.allow_fs_import;
                    *scene = scene.fresh_with_same_cache();
                    scene.set_fs_import_roots(roots);
                    scene.allow_fs_import = allow;
                    "OK scene reset".into()
                }
                _ => {
                    return Err(format!(
                        "ERR: unknown tx action '{action}' (valid: checkpoint, rollback, undo, reset)"
                    ))
                }
            };
            Ok(ToolOk::text(msg))
        }
        "export" => {
            let paths = collect_export_paths(args)?;
            check_out_paths(&paths)?;
            let options = export_options(args, &paths)?;
            export_paths(scene, &paths, options, Vec::new())
        }
        other => Err(format!(
            "ERR: unknown tool '{other}' (valid: eval, inspect, tx, export)"
        )),
    }
}

fn tool_call_content(res: ToolCallResult) -> (Vec<Value>, bool) {
    let mut content = vec![json!({ "type": "text", "text": res.text })];
    if !res.is_error {
        for InlineImage { format, bytes } in res.images {
            if !bytes.is_empty() {
                content.push(json!({
                    "type": "image",
                    "data": base64_encode(&bytes),
                    "mimeType": format.mime_type()
                }));
            }
        }
    }
    (content, res.is_error)
}

fn parse_log_path_from<I, S>(args: I, env_log: Option<String>) -> Option<PathBuf>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_ref();
        if s == "--log" {
            if let Some(val) = iter.next() {
                let trimmed = val.as_ref().trim();
                if !trimmed.is_empty() {
                    return Some(PathBuf::from(trimmed));
                }
            }
        } else if let Some(rest) = s.strip_prefix("--log=") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    env_log
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

struct JournalEntry<'a> {
    rec_seq: u64,
    tool: &'a str,
    args: &'a Value,
    scene: &'a Scene,
    res: &'a ToolCallResult,
    elapsed_ms: f64,
    is_retry: bool,
}

fn append_journal_record(log_path: &Path, rec: &JournalEntry<'_>) -> io::Result<()> {
    if let Some(parent) = log_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let summary = rec.res.text.lines().next().unwrap_or("");
    let args_bytes = serde_json::to_string(rec.args).map(|s| s.len()).unwrap_or(0);
    let code_bytes = rec
        .args
        .get("code")
        .and_then(Value::as_str)
        .map_or(0, str::len);
    let (image_bytes, image_dims): (usize, Vec<[u32; 2]>) = if rec.res.is_error {
        (0, Vec::new())
    } else {
        let mut bytes = 0usize;
        let mut dims = Vec::with_capacity(rec.res.images.len());
        for img in &rec.res.images {
            bytes += img.bytes.len();
            let (w, h) = png_dimensions(&img.bytes).unwrap_or((512, 512));
            dims.push([w, h]);
        }
        (bytes, dims)
    };
    let entry = json!({
        "rec": format!("r{}", rec.rec_seq),
        "tool": rec.tool,
        "rev": rec.scene.revision(),
        "ms": (rec.elapsed_ms * 100.0).round() / 100.0,
        "ok": !rec.res.is_error,
        "stale_render": rec.scene.is_stale_since_render(),
        "stale_export": rec.scene.is_stale_since_export(),
        "images": if rec.res.is_error { 0 } else { rec.res.images.len() },
        "args": rec.args,
        "summary": summary,
        "text": rec.res.text,
        "telemetry": {
            "args_bytes": args_bytes,
            "code_bytes": code_bytes,
            "resp_text_bytes": rec.res.text.len(),
            "image_bytes": image_bytes,
            "image_dims": image_dims,
            "is_retry": rec.is_retry,
        },
    });
    let mut file = OpenOptions::new().create(true).append(true).open(log_path)?;
    writeln!(file, "{entry}")
}

fn write_line(out: &io::Stdout, payload: &Value) -> bool {
    let mut lock = io::BufWriter::new(out.lock());
    writeln!(lock, "{payload}").is_ok() && lock.flush().is_ok()
}

const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024; // matches sculta-server's request cap

enum Frame {
    Line(String),
    TooLong,
    Eof,
}

/// Read one newline-delimited JSON-RPC frame, fenced by `max_bytes`.
/// An oversized frame is drained up to its newline so the next call starts on
/// a fresh request; the caller can report the error and keep the session.
fn read_frame<R: io::BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<Frame> {
    let mut raw: Vec<u8> = Vec::new();
    let mut too_long = false;
    loop {
        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if avail.is_empty() {
            break;
        }
        let nl = avail.iter().position(|&b| b == b'\n');
        let take = nl.map_or(avail.len(), |p| p + 1);
        if !too_long {
            if raw.len() + take > max_bytes {
                too_long = true;
                raw = Vec::new(); // drop the oversized prefix instead of buffering it
            } else {
                raw.extend_from_slice(&avail[..take]);
            }
        }
        reader.consume(take);
        if nl.is_some() {
            return frame_from_bytes(raw, too_long);
        }
    }
    frame_from_bytes(raw, too_long)
}

fn frame_from_bytes(raw: Vec<u8>, too_long: bool) -> io::Result<Frame> {
    if too_long {
        return Ok(Frame::TooLong);
    }
    if raw.is_empty() {
        return Ok(Frame::Eof);
    }
    let line = String::from_utf8(raw)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf-8 in frame"))?;
    Ok(Frame::Line(line))
}

// MCP clients can launch the server from a different folder than the project.
fn start_inside_roots(roots: &[PathBuf], log_path: &mut Option<PathBuf>) -> Result<(), String> {
    let Some(first) = roots.first() else {
        return Ok(());
    };
    let cwd = std::env::current_dir().map_err(|e| format!("cannot resolve launch directory: {e}"))?;
    let real = sculta_core::fs_roots::canonical_path(&cwd)?;
    if roots.iter().any(|root| real.starts_with(root)) {
        return Ok(());
    }
    // Keep operator-specified logs relative to the launch folder.
    if let Some(path) = log_path {
        *path = cwd.join(&*path);
    }
    std::env::set_current_dir(first).map_err(|e| format!("cannot enter --root '{}': {e}", first.display()))
}

/// Memory that finished operations may occupy, so that an edited script only redoes what changed.
const OP_CACHE_BYTES: usize = 32 << 20;

fn apply_mcp_limit_args() -> Result<(), String> {
    sculta_core::import::apply_env_import_limits();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        if let Some(raw) = arg.strip_prefix("--max-faces=") {
            let n = raw
                .parse::<usize>()
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("--max-faces must be a positive integer (got '{raw}')"))?;
            sculta_core::import::set_import_limits(None, Some(n));
        } else if arg == "--max-faces" {
            let raw = it
                .next()
                .ok_or_else(|| "--max-faces requires a positive integer".to_string())?;
            let n = raw
                .parse::<usize>()
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("--max-faces must be a positive integer (got '{raw}')"))?;
            sculta_core::import::set_import_limits(None, Some(n));
        } else if let Some(raw) = arg.strip_prefix("--max-import-bytes=") {
            let n = raw
                .parse::<usize>()
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("--max-import-bytes must be a positive integer (got '{raw}')"))?;
            sculta_core::import::set_import_limits(Some(n), None);
        } else if arg == "--max-import-bytes" {
            let raw = it
                .next()
                .ok_or_else(|| "--max-import-bytes requires a positive integer".to_string())?;
            let n = raw
                .parse::<usize>()
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("--max-import-bytes must be a positive integer (got '{raw}')"))?;
            sculta_core::import::set_import_limits(Some(n), None);
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = apply_mcp_limit_args() {
        eprintln!("ERR: {e}");
        std::process::exit(2);
    }
    let mut log_path = parse_log_path_from(std::env::args().skip(1), std::env::var("SCULTA_MCP_LOG").ok());
    // A blank, bare or missing --root stops the server: dropping it would start with no limit.
    let roots = match parse_roots_from(std::env::args().skip(1), std::env::var("SCULTA_MCP_ROOT").ok()) {
        Ok(roots) => roots,
        Err(e) => {
            eprintln!("ERR: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = start_inside_roots(&roots, &mut log_path) {
        eprintln!("ERR: {e}");
        std::process::exit(2);
    }
    let _ = ROOTS.set(roots.clone());
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut scene = Scene::new();
    // SCULTA_OP_CACHE=0 turns reuse off.
    if std::env::var_os("SCULTA_OP_CACHE").is_none_or(|v| v != "0") {
        scene.enable_op_cache(OP_CACHE_BYTES);
    }
    scene.set_fs_import_roots(roots);
    let mut rec_seq: u64 = 0;
    let mut journal_warning_shown = false;
    let mut prev_call_failed = false;
    // One scoped preview per exclusively leased Studio process. Never evict
    // the original, even if a candidate resets its own scene and history.
    let mut original: Option<Scene> = None;
    let mut fork_id: u64 = 0;

    loop {
        // Lock stdin per frame: no stdin/stdout lock is held across handle_tool_call.
        let frame = {
            let mut reader = stdin.lock();
            match read_frame(&mut reader, MAX_FRAME_BYTES) {
                Ok(frame) => frame,
                Err(_) => break,
            }
        };
        let line = match frame {
            Frame::Eof => break,
            Frame::TooLong => {
                let problem = format!("request exceeds {MAX_FRAME_BYTES}-byte frame limit");
                let err = rpc_reply(&Value::Null, Err((INVALID_REQUEST, problem)));
                if !write_line(&stdout, &err) {
                    break;
                }
                continue;
            }
            Frame::Line(line) => line,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = rpc_reply(&Value::Null, Err((PARSE_ERROR, format!("parse error: {e}"))));
                if !write_line(&stdout, &err) {
                    break;
                }
                continue;
            }
        };

        // Notifications have no id -> no response
        let Some(id) = req.get("id").cloned() else {
            continue;
        };
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "sculta-mcp", "studioOverlay": 1, "studioLint": 1, "studioBinary": 1, "studioShared": cfg!(windows) as u8, "studioOutput": cfg!(windows) as u8, "studioChannels": 1, "studioInstances": 1, "studioMeasure": 1, "studioSnapshot": 1, "studioReplay": 1, "version": env!("CARGO_PKG_VERSION"), "studioForks": 1 }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "studio/replay" => {
                let result = (|| -> Result<usize, String> {
                    let steps = req["params"]["steps"].as_array().ok_or("Missing replacement groups")?;
                    if !(1..=96).contains(&steps.len()) {
                        return Err("Invalid replacement group count".into());
                    }
                    // One atomic publication, one native history frame per original edit.
                    let mut next = scene.clone();
                    next.strict_manifold = true;
                    for (i, step) in steps.iter().enumerate() {
                        next.studio_history = Some(Vec::new());
                        sculta_lang::studio_replay(&mut next, step.as_str().ok_or("Expected Pipe source")?)
                            .map_err(|e| format!("Replacement group {}: {e}", i + 1))?;
                        let trace = next.studio_history.take().unwrap_or_default();
                        if trace.len() != 1 || trace[0].0 != "push" {
                            return Err(format!("Replacement group {} did not commit one edit", i + 1));
                        }
                    }
                    scene = next;
                    Ok(steps.len())
                })();
                match result {
                    Ok(n) => {
                        if original.is_none() { rec_seq += n as u64; }
                        json!({"jsonrpc":"2.0","id":id,"result":{"committed":n}})
                    }
                    Err(e) => json!({"jsonrpc":"2.0","id":id,"result":{"error":e}}),
                }
            }
            "studio/snapshot" if original.is_none() => {
                let path = "studio-state.json";
                let result = match req["params"]["action"].as_str() {
                    Some("save") => scene.studio_save().and_then(|bytes|
                        std::fs::write(path, bytes).map_err(|e| e.to_string())),
                    Some("open") if rec_seq == 0 => std::fs::read(path)
                        .map_err(|e| e.to_string()).and_then(|bytes| scene.studio_open(&bytes)),
                    _ => Err("Invalid snapshot action or non-empty session".to_string()),
                };
                json!({"jsonrpc":"2.0","id":id,"result":{"error":result.err()}})
            }
            "studio/fork" if original.is_none() => {
                let preview = scene.clone();
                original = Some(std::mem::replace(&mut scene, preview));
                fork_id += 1;
                json!({ "jsonrpc": "2.0", "id": id, "result": { "token": fork_id } })
            }
            "studio/restore" if original.is_some()
                && req["params"]["token"].as_u64() == Some(fork_id) => {
                scene = original.take().unwrap();
                json!({ "jsonrpc": "2.0", "id": id, "result": { "restored": fork_id } })
            }
            "studio/fork" | "studio/restore" => json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": -32602, "message": "Out-of-order Studio preview" }
            }),
            "prompts/list" | "prompts/get" | "resources/list" | "resources/read" => {
                let result = guidance(method, req.get("params").unwrap_or(&Value::Null))
                    .map_err(|problem| (INVALID_PARAMS, problem));
                rpc_reply(&id, result)
            }
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tools_schema() }
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(json!({}));
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                if original.is_none() {
                    rec_seq += 1;
                }
                scene.studio_history = (name == "eval").then(Vec::new);
                let t0 = Instant::now();
                // Neither stdin nor stdout lock is held across handle_tool_call (avoids lock-order
                // deadlock with scoped worker threads in boolean.rs), and panics are isolated.
                let call_res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    handle_tool_call(&mut scene, name, &args)
                })) {
                    Ok(res) => res,
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                            .unwrap_or("internal panic");
                        ToolCallResult::err(format!("ERR: internal panic in tool '{name}': {msg}"))
                    }
                };
                let is_retry = prev_call_failed && !call_res.is_error;
                if original.is_none() { prev_call_failed = call_res.is_error; }
                if let Some(lp) = log_path.as_ref().filter(|_| original.is_none()) {
                    if let Err(err) = append_journal_record(
                        lp,
                        &JournalEntry {
                            rec_seq,
                            tool: name,
                            args: &args,
                            scene: &scene,
                            res: &call_res,
                            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            is_retry,
                        },
                    ) {
                        if !journal_warning_shown {
                            journal_warning_shown = true;
                            let _ = writeln!(
                                io::stderr(),
                                "WARN: Sculta could not write the MCP journal '{}': {err}",
                                lp.display()
                            );
                        }
                    }
                }
                let (content, is_err) = tool_call_content(call_res);
                let mut reply = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": content,
                        "isError": is_err
                    }
                });
                if let Some(trace) = scene.studio_history.take().filter(|_| !is_err) {
                    reply["result"]["_meta"]["studioHistory"] = json!(trace);
                }
                reply
            }
            _ => rpc_reply(&id, Err((METHOD_NOT_FOUND, format!("method not found: {method}")))),
        };

        if !write_line(&stdout, &resp) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guidance(method: &str, params: Value) -> Value {
        let outcome = super::guidance(method, &params).map_err(|problem| (INVALID_PARAMS, problem));
        let reply = rpc_reply(&json!(7), outcome);
        assert_eq!((&reply["jsonrpc"], &reply["id"]), (&json!("2.0"), &json!(7)), "{method}");
        reply
    }

    fn strings<'a>(entries: &'a Value, key: &str) -> Vec<&'a str> {
        let entries = entries.as_array().expect("a list");
        entries.iter().map(|e| e[key].as_str().expect("a string")).collect()
    }

    fn assert_rejected(method: &str, params: Value, expected: &str) {
        let reply = guidance(method, params.clone());
        assert_eq!(reply["error"]["code"], -32602, "{method} {params}");
        assert_eq!(reply["error"]["message"], expected, "{method} {params}");
        assert!(reply.get("result").is_none(), "{method} {params}");
    }

    #[test]
    fn prompts_are_listed_and_filled_in() {
        assert_eq!(strings(&tools_schema(), "name"), ["eval", "inspect", "tx", "export"]);

        let listed = guidance("prompts/list", Value::Null);
        let prompts = &listed["result"]["prompts"];
        let names = strings(prompts, "name");
        assert_eq!(names, ["print-ready-part", "visual-review", "assembly-check"]);
        for (prompt, argument) in prompts.as_array().unwrap().iter().zip(["part", "part", "parts"]) {
            assert!(!prompt["description"].as_str().unwrap().is_empty());
            assert_eq!(strings(&prompt["arguments"], "name"), [argument]);
            assert_eq!(prompt["arguments"][0]["required"], false);

            let name = &prompt["name"];
            let text = |arguments: Value| {
                let reply = guidance("prompts/get", json!({ "name": name, "arguments": arguments }));
                let result = &reply["result"];
                assert_eq!(result["description"], prompt["description"]);
                assert_eq!(result["messages"].as_array().map(Vec::len), Some(1));
                assert_eq!(result["messages"][0]["role"], "user");
                assert_eq!(result["messages"][0]["content"]["type"], "text");
                result["messages"][0]["content"]["text"].as_str().unwrap().to_string()
            };
            let named = text(json!({ argument: "  bracket\n" }));
            assert!(named.contains(" bracket "), "{named}");
            // The caller's text is inserted as it is, even when it looks like a placeholder.
            assert!(text(json!({ argument: "{target}" })).contains(" {target} "));

            let general = text(Value::Null);
            assert!(general.contains("the whole scene") || general.contains("every part in the scene"));
            for vague in [json!({}), json!([]), json!({ argument: " \t" }), json!({ argument: 5 }), json!({ "other": "x" })] {
                assert_eq!(text(vague.clone()), general, "{name} {vague}");
            }
        }

        let valid = format!("unknown prompt; use one of: {}", names.join(", "));
        for params in [Value::Null, json!([]), json!("visual-review"), json!({}), json!({ "name": 3 }),
            json!({ "name": "Visual-Review" }), json!({ "name": "no-such-prompt" })] {
            assert_rejected("prompts/get", params, &valid);
        }
    }

    #[test]
    fn resources_are_listed_and_readable() {
        let listed = guidance("resources/list", Value::Null);
        let resources = &listed["result"]["resources"];
        let uris = strings(resources, "uri");
        let topics = ["patterns", "deform", "curves", "uv", "normals", "remesh", "scene"];
        let expected: Vec<String> = std::iter::once(SPEC_URI.to_string())
            .chain(topics.iter().map(|t| format!("{SPEC_URI}/{t}")))
            .collect();
        assert_eq!(uris, expected);
        assert!(strings(resources, "mimeType").iter().all(|m| *m == "text/plain"));
        for key in ["name", "description"] {
            assert!(strings(resources, key).iter().all(|s| !s.is_empty()), "{key}");
        }

        for (i, uri) in uris.iter().enumerate() {
            let reply = guidance("resources/read", json!({ "uri": uri }));
            let contents = &reply["result"]["contents"];
            let text = if i == 0 { SPEC_PIPE } else { spec_topic(topics[i - 1]).unwrap() };
            assert!(!text.is_empty(), "{uri}");
            assert_eq!(contents, &json!([{ "uri": uri, "mimeType": "text/plain", "text": text }]));
        }

        let valid = format!("unknown resource; use one of: {}", uris.join(", "));
        for params in [Value::Null, json!([SPEC_URI]), json!({}), json!({ "uri": 1 }), json!({ "uri": "" }),
            json!({ "uri": "sculta://spec/" }), json!({ "uri": "sculta://spec/limits" }),
            json!({ "uri": "sculta://spec/stdlib" }), json!({ "uri": "sculta://spec/nowhere" })] {
            assert_rejected("resources/read", params, &valid);
        }
    }

    #[test]
    fn shifted_booleans_are_refused_or_reported() {
        let code = "p=box(2,2,2)|add(box(1,1,1)|rot(0,0,0.0000001),at=(1.499999,1,1.5))";
        let marker = "SCULTA_BOOLEAN_APPROXIMATE";
        let mut scene = Scene::new();
        let strict = handle_tool_call(&mut scene, "eval", &json!({"code":code}));
        assert!(strict.is_error && strict.text.contains(marker), "{}", strict.text);
        assert!(scene.part_names().is_empty());
        let permissive = handle_tool_call(&mut scene, "eval", &json!({"code":code,"strict":false}));
        assert!(!permissive.is_error && permissive.text.contains(marker), "{}", permissive.text);
        let next = handle_tool_call(&mut scene, "eval", &json!({"code":"q=box(1,1,1,at=(9,0,0))"}));
        assert!(next.is_error && next.text.contains(marker), "{}", next.text);
        assert!(scene.get_part("q").is_err());
        scene.undo().expect("undo permissive edit");
        let exact = handle_tool_call(
            &mut scene,
            "eval",
            &json!({"code":"p=box(2,2,2)|add(box(2,2,2),at=(1,0,0))","strict":true}),
        );
        assert!(
            !exact.is_error && !exact.text.contains("SCULTA_BOOLEAN_APPROXIMATE"),
            "{}",
            exact.text
        );
    }

    use std::io::{BufReader, Cursor};

    #[test]
    fn root_confinement_refuses_outside_paths() {
        let base = std::env::temp_dir().join(format!("sculta_mcp_root_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("root");
        let outside = base.join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let roots = parse_roots_from(["--root", root.to_str().unwrap()], None).unwrap();
        assert_eq!(roots.len(), 1);
        let inside = root.join("nested").join("a.stl");
        assert!(check_inside_roots(&roots, inside.to_str().unwrap(), "output path").is_ok());
        let dotdot = root.join("..").join("outside").join("b.stl");
        assert!(check_inside_roots(&roots, dotdot.to_str().unwrap(), "output path").is_err());
        let abs_out = outside.join("c.stl");
        let err = check_inside_roots(&roots, abs_out.to_str().unwrap(), "output path").unwrap_err();
        assert!(err.contains("outside the allowed --root"), "{err}");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
            let via_link = root.join("link").join("d.stl");
            assert!(check_inside_roots(&roots, via_link.to_str().unwrap(), "output path").is_err());
            // Dangling symlink pointing to a not-yet-existing file outside --root must also be refused.
            let dangling = root.join("dangling.stl");
            std::os::unix::fs::symlink(outside.join("new_outside.stl"), &dangling).unwrap();
            assert!(check_inside_roots(&roots, dangling.to_str().unwrap(), "output path").is_err());
        }
        // Native Scene::fs_import_roots confines load() inside eval as well.
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
        let inside_obj = root.join("in.obj");
        let outside_obj = outside.join("out.obj");
        std::fs::write(&inside_obj, obj).unwrap();
        std::fs::write(&outside_obj, obj).unwrap();
        let mut scene = Scene::new();
        scene.set_fs_import_roots(roots);
        let blocked = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": format!("p = load({:?})", outside_obj.to_string_lossy()) }),
        );
        assert!(blocked.is_error, "outside load() must fail: {}", blocked.text);
        assert!(blocked.text.contains("outside the allowed --root"), "{}", blocked.text);
        let allowed = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": format!("p = load({:?})", inside_obj.to_string_lossy()) }),
        );
        assert!(!allowed.is_error, "inside load() must succeed: {}", allowed.text);
        // tx reset keeps the limit: a fresh scene must not read outside --root.
        let reset = handle_tool_call(&mut scene, "tx", &json!({ "action": "reset" }));
        assert!(!reset.is_error, "{}", reset.text);
        let after_reset = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": format!("p = load({:?})", outside_obj.to_string_lossy()) }),
        );
        assert!(after_reset.is_error, "outside load() after tx reset must fail: {}", after_reset.text);
        assert!(after_reset.text.contains("outside the allowed --root"), "{}", after_reset.text);

        assert!(check_inside_roots(&[], abs_out.to_str().unwrap(), "output path").is_ok());
        assert!(parse_roots_from(Vec::<String>::new(), None).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode(&[0x89, 0x50, 0x4e, 0x47]), "iVBORw==");
    }

    #[test]
    fn normals_topic_is_advertised_and_served() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let inspect = tools.iter().find(|t| t["name"] == "inspect").unwrap();
        let topics = inspect["inputSchema"]["properties"]["topic"]["enum"]
            .as_array()
            .unwrap();
        assert!(
            topics.iter().any(|t| t == "normals"),
            "inspect topic enum must advertise `normals`: {topics:?}"
        );

        let mut scene = Scene::new();
        let served = handle_tool_call(&mut scene, "inspect", &json!({ "topic": "normals" }));
        assert!(!served.is_error, "{}", served.text);
        assert!(served.text.contains("Smooth Normals"), "{}", served.text);
    }

    #[test]
    fn jpeg_previews_validate_before_eval_and_preserve_batch_order() {
        let dir = std::env::temp_dir().join(format!("sculta-mcp-jpeg-{}", std::process::id()));
        let jpg = dir.join("part.JpG");
        let png = dir.join("part.png");
        let jpeg = dir.join("scene.jpeg");
        let mut scene = Scene::new();
        let code = "a = box(1, 1, 1)\nb = box(2, 1, 1, at=(3, 0, 0))";
        let bad = handle_tool_call(&mut scene, "eval", &json!({
            "code": code, "out": [jpg], "view": "invalid"
        }));
        assert!(bad.is_error);
        assert!(scene.part_names().is_empty());
        assert_eq!(tools_schema().to_string().contains(".jpg"), PreviewFormat::JPEG_ENABLED);
        if !PreviewFormat::JPEG_ENABLED {
            assert!(bad.text.contains("--features jpeg"));
            return;
        }
        assert!(bad.text.contains("view"));
        let r = handle_tool_call(&mut scene, "eval", &json!({
            "code": code, "out": [jpg, png], "part": "a", "size": 32, "view": "iso"
        }));
        assert!(!r.is_error, "{}", r.text);
        assert!(r.text.contains("128x128 iso preview"));
        let (blocks, _) = tool_call_content(r);
        assert_eq!(blocks.len(), 3);
        let bytes = std::fs::read(&jpg).unwrap();
        assert!(bytes.starts_with(&[0xff, 0xd8]) && bytes.ends_with(&[0xff, 0xd9]));
        assert!(bytes.windows(9).any(|w| w == [0xff, 0xc0, 0, 17, 8, 0, 128, 0, 128]));
        assert_eq!(blocks[1]["mimeType"], "image/jpeg");
        assert_eq!(blocks[1]["data"], base64_encode(&bytes));
        assert_eq!(blocks[2]["mimeType"], "image/png");
        assert_eq!(blocks[2]["data"], base64_encode(&std::fs::read(png).unwrap()));

        let r = handle_tool_call(&mut scene, "export", &json!({
            "path": jpeg, "scene": true, "size": 193
        }));
        assert!(!r.is_error, "{}", r.text);
        assert!(r.text.contains("193x193 scene quad preview"));
        let (blocks, _) = tool_call_content(r);
        let bytes = std::fs::read(jpeg).unwrap();
        assert!(bytes.windows(9).any(|w| w == [0xff, 0xc0, 0, 17, 8, 0, 193, 0, 193]));
        assert_eq!(blocks[1]["mimeType"], "image/jpeg");
        assert_eq!(blocks[1]["data"], base64_encode(&bytes));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn schema_and_tool_parity() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let inspect = tools.iter().find(|t| t["name"] == "inspect").unwrap();
        let topic_prop = &inspect["inputSchema"]["properties"]["topic"];
        assert_eq!(
            topic_prop["enum"],
            json!(["patterns", "deform", "curves", "uv", "normals", "remesh", "scene", "stdlib", "limits"])
        );
        assert!(topic_prop["description"].as_str().is_some());

        let export = tools.iter().find(|t| t["name"] == "export").unwrap();
        assert!(export["inputSchema"]["properties"]["scene"]["description"].as_str().is_some());
        assert!(export["inputSchema"]["properties"]["size"]["description"].as_str().is_some());
        assert_eq!(
            export["inputSchema"]["properties"]["mode"]["enum"],
            json!(["shaded", "section", "wire", "scale"])
        );

        let mut scene = Scene::new();
        let stdlib = handle_tool_call(&mut scene, "inspect", &json!({ "topic": "stdlib" }));
        assert!(!stdlib.is_error, "{}", stdlib.text);
        assert!(stdlib.text.contains("def cbore_hole("), "{}", stdlib.text);
        assert!(stdlib.text.contains("def heatset_boss("), "{}", stdlib.text);
        assert!(stdlib.text.contains("def d_shaft("), "{}", stdlib.text);
        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": "a = box(2,2,2)" }));
        assert!(!r.is_error);

        // Whitespace-only topic behaves like absent topic (inspects scene).
        let insp = handle_tool_call(&mut scene, "inspect", &json!({ "topic": "   " }));
        assert!(!insp.is_error, "{}", insp.text);
        assert!(insp.text.contains("parts=1"), "{}", insp.text);

        // inspect(part="a") compiles and returns compact geometric facts.
        let feats = handle_tool_call(&mut scene, "inspect", &json!({ "part": "a" }));
        assert!(!feats.is_error, "{}", feats.text);
        assert!(feats.text.contains("features(a):"), "{}", feats.text);
        assert!(feats.text.contains("planes(6):"), "{}", feats.text);
        assert!(feats.text.contains("sym=XYZ"), "{}", feats.text);

        // Unknown tool lists valid tool names.
        let bad = handle_tool_call(&mut scene, "nope", &json!({}));
        assert!(bad.is_error);
        assert!(bad.text.contains("eval, inspect, tx, export"), "{}", bad.text);

        // PNG export (single & scene) includes inline image/png base64 block.
        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        for (fname, is_scene) in [("part.png", false), ("scene.png", true)] {
            let p = tmp_dir.join(fname);
            let res = handle_tool_call(
                &mut scene,
                "export",
                &json!({ "path": p.to_str().unwrap(), "size": 128, "scene": is_scene }),
            );
            let (content, is_err) = tool_call_content(res);
            assert!(!is_err, "{content:?}");
            assert_eq!(content.len(), 2, "expected text + image content blocks");
            assert_eq!(content[1]["type"], "image");
            assert_eq!(content[1]["mimeType"], "image/png");
            assert!(
                content[1]["data"].as_str().unwrap().starts_with("iVBORw"),
                "inline base64 must start with PNG magic"
            );
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn preview_preflight_and_partial_export_receipts() {
        let dir = std::env::temp_dir().join(format!("sculta-mcp-partial-{}", std::process::id()));
        let first = dir.join("first.glb");
        let blocked = dir.join("blocked.stl");
        let last = dir.join("last.PNG");
        std::fs::create_dir_all(&blocked).unwrap();
        let mut scene = Scene::new();
        let rev = scene.revision();
        scene.strict_manifold = true;
        for mut args in [
            json!({"view":"sideways"}),
            json!({"size":-1}),
            json!({"size":1.5}),
            json!({"size":4294967296_u64}),
        ] {
            args["code"] = json!("extra = box(2,2,2)");
            args["strict"] = json!(false);
            args["out"] = json!([first, last]);
            let result = handle_tool_call(&mut scene, "eval", &args);
            assert!(result.is_error, "{}", result.text);
            assert_eq!(scene.revision(), rev);
            assert!(scene.strict_manifold && !first.exists() && !last.exists());
        }
        let init = handle_tool_call(&mut scene, "eval", &json!({"code":"a = box(1,1,1)"}));
        assert!(!init.is_error, "{}", init.text);
        let bad = handle_tool_call(
            &mut scene,
            "export",
            &json!({"paths":[first,last],"view":false}),
        );
        assert!(bad.is_error && !first.exists());
        let partial = handle_tool_call(
            &mut scene,
            "export",
            &json!({"paths":[first,blocked,last],"view":" HERO "}),
        );
        assert!(
            partial.is_error && first.exists() && !last.exists(),
            "{}",
            partial.text
        );
        assert!(partial
            .text
            .contains(&format!("OK exported '{}'", first.display())));
        assert!(partial
            .text
            .contains(&format!("ERR: export '{}' failed", blocked.display())));
        let mesh = handle_tool_call(
            &mut scene,
            "export",
            &json!({"path":first,"view":"unused","size":-1}),
        );
        assert!(!mesh.is_error, "{}", mesh.text);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unknown_tool_arguments_are_refused_with_the_valid_names() {
        let tmp = std::env::temp_dir().join(format!("sculta-mcp-unknown-args-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let mut scene = Scene::new();
        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": "b = box(1, 1, 1)" }));
        assert!(!r.is_error, "{}", r.text);

        // A camera the tool does not take must not render the default view and answer OK.
        let cam = tmp.join("cam.png");
        let r = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": cam, "scene": true, "camera": { "eye": [3, -4, 2], "target": [0, 0, 0] } }),
        );
        assert!(r.is_error, "{}", r.text);
        assert_eq!(
            r.text,
            "ERR: export: unknown argument 'camera' (valid: inline, mode, part, path, paths, scene, size, view)"
        );
        assert!(!cam.exists());

        // A typo is refused before the code runs.
        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": "c = box(1, 1, 1)", "stirct": false }));
        assert_eq!(
            r.text,
            "ERR: eval: unknown argument 'stirct' (valid: code, inline, mode, out, part, scene, size, strict, view)"
        );
        assert_eq!(scene.part_names().len(), 1);
        let r = handle_tool_call(&mut scene, "inspect", &json!({ "lnit": true }));
        assert_eq!(r.text, "ERR: inspect: unknown argument 'lnit' (valid: lint, part, topic)");
        let r = handle_tool_call(&mut scene, "tx", &json!({ "action": "checkpoint", "name": "v1" }));
        assert_eq!(r.text, "ERR: tx: unknown argument 'name' (valid: action, tag)");
        assert!(scene.rollback_latest().is_err(), "the refused call must not save a checkpoint");

        // The table the check reads is the schema clients see.
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        assert_eq!(tools.len(), TOOL_ARGUMENTS.len());
        for (tool, names) in TOOL_ARGUMENTS {
            let props = tools.iter().find(|t| t["name"] == *tool).unwrap()["inputSchema"]["properties"]
                .as_object()
                .unwrap();
            let declared: Vec<&str> = props.keys().map(String::as_str).collect();
            assert_eq!(declared, *names, "{tool}");
        }

        // Every declared argument is still accepted (including inline=false skipping PNG attachment).
        let png = tmp.join("all.png");
        for (tool, args) in [
            ("eval", json!({ "code": "d = box(1, 1, 1, at=(3, 0, 0))", "strict": true, "out": [png], "part": "d", "scene": false, "size": 64, "view": "iso", "inline": false })),
            ("export", json!({ "path": png, "paths": [png], "part": "d", "scene": false, "size": 64, "view": "top", "inline": false })),
            ("inspect", json!({ "part": "d", "lint": false })),
            ("inspect", json!({ "topic": "uv" })),
            ("tx", json!({ "action": "checkpoint", "tag": "t" })),
        ] {
            let r = handle_tool_call(&mut scene, tool, &args);
            assert!(!r.is_error, "{tool} {args}: {}", r.text);
            if matches!(tool, "eval" | "export") {
                assert!(r.images.is_empty(), "{tool} with inline=false must omit base64 PNG block");
            }
        }
        assert!(png.exists(), "inline=false must still write the PNG file to disk");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn batch_export_view_inspect_part_and_staleness_lifecycle() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let export = tools.iter().find(|t| t["name"] == "export").unwrap();
        assert!(
            export["inputSchema"]["properties"]["view"]["description"]
                .as_str()
                .is_some_and(|d| d.contains("quad") && d.contains("iso"))
        );
        assert_eq!(export["inputSchema"]["properties"]["paths"]["type"], json!("array"));

        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-batch-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut scene = Scene::new();
        let r1 = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = box(2, 2, 1, z0=0)\ntop = cyl(0.5, 1, z0=1)" }),
        );
        assert!(!r1.is_error, "{}", r1.text);
        assert!(!r1.text.contains("sync:"), "fresh unrendered eval should stay silent: {}", r1.text);
        assert_eq!(scene.revision(), 1);

        // On-demand single-part inspect drill-down omits unrelated parts and reports sync status
        let insp_part = handle_tool_call(&mut scene, "inspect", &json!({ "part": "top" }));
        assert!(!insp_part.is_error, "{}", insp_part.text);
        assert!(insp_part.text.contains("- top:"), "{}", insp_part.text);
        assert!(!insp_part.text.contains("- base:"), "{}", insp_part.text);
        assert!(insp_part.text.contains("sync: rev=r1 render=none export=none"), "{}", insp_part.text);

        let bad_part = handle_tool_call(&mut scene, "inspect", &json!({ "part": "missing" }));
        assert!(bad_part.is_error);

        // Single batch export call: PNG (iso view) + GLB + SVG for the whole scene
        let p_png = tmp_dir.join("iso.png");
        let p_glb = tmp_dir.join("assembly.glb");
        let p_svg = tmp_dir.join("blueprint.svg");
        let batch = handle_tool_call(
            &mut scene,
            "export",
            &json!({
                "paths": [
                    p_png.to_str().unwrap(),
                    p_glb.to_str().unwrap(),
                    p_svg.to_str().unwrap()
                ],
                "scene": true,
                "size": 128,
                "view": "iso"
            }),
        );
        let (content, is_err) = tool_call_content(batch);
        assert!(!is_err, "{content:?}");
        let text = content[0]["text"].as_str().unwrap();
        assert!(text.contains("scene iso preview"), "{text}");
        assert!(text.contains("exported multi-node scene"), "{text}");
        assert!(text.contains("drew scene engineering blueprint"), "{text}");
        assert_eq!(content.len(), 2, "expected 1 text + 1 inline PNG image block");
        assert_eq!(content[1]["type"], "image");
        assert!(p_png.exists() && p_glb.exists() && p_svg.exists());
        assert!(!scene.is_stale_since_render());
        assert!(!scene.is_stale_since_export());

        // Read-only spatial query does NOT mark rendered/exported scene stale
        let q = handle_tool_call(&mut scene, "eval", &json!({ "code": "clearance(base, top)" }));
        assert!(!q.is_error, "{}", q.text);
        assert_eq!(scene.revision(), 1);
        assert!(!q.text.contains("stale"), "{}", q.text);

        // Failed strict eval rolls back and does NOT mark scene stale
        let bad_eval = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = base | cut(box(10, 10, 10))", "strict": true }),
        );
        assert!(bad_eval.is_error);
        assert_eq!(scene.revision(), 1);
        assert!(!scene.is_stale_since_render());
        assert!(!scene.is_stale_since_export());

        // Mutating eval advances revision and flags stale render/export
        let r2 = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = base | cut(cyl(0.3, 2, z0=-0.5))" }),
        );
        assert!(!r2.is_error, "{}", r2.text);
        assert_eq!(scene.revision(), 2);
        assert!(scene.is_stale_since_render());
        assert!(scene.is_stale_since_export());
        assert!(
            r2.text.contains("sync: rev=r2 render=r1(stale) export=r1(stale)"),
            "{}",
            r2.text
        );

        // Invalid view is rejected cleanly
        let bad_view = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": tmp_dir.join("bad.png").to_str().unwrap(), "view": "bottom_diagonal" }),
        );
        assert!(bad_view.is_error, "{}", bad_view.text);

        // Missing path & paths is rejected cleanly
        let no_path = handle_tool_call(&mut scene, "export", &json!({}));
        assert!(no_path.is_error);

        // Journal logging writes structured JSONL records with rec IDs and staleness flags
        let log_file = tmp_dir.join("session.jsonl");
        assert_eq!(
            parse_log_path_from(["--log", log_file.to_str().unwrap()], None),
            Some(log_file.clone())
        );
        assert_eq!(
            parse_log_path_from(Vec::<String>::new(), Some(log_file.to_str().unwrap().into())),
            Some(log_file.clone())
        );
        append_journal_record(
            &log_file,
            &JournalEntry {
                rec_seq: 7,
                tool: "eval",
                args: &json!({ "code": "base = box(2,2,1)" }),
                scene: &scene,
                res: &r2,
                elapsed_ms: 3.25,
                is_retry: false,
            },
        )
        .unwrap();
        let logged: Value =
            serde_json::from_str(std::fs::read_to_string(&log_file).unwrap().trim()).unwrap();
        assert_eq!(logged["rec"], "r7");
        assert_eq!(logged["tool"], "eval");
        assert_eq!(logged["rev"], 2);
        assert_eq!(logged["ok"], true);
        assert_eq!(logged["stale_render"], true);
        assert_eq!(logged["stale_export"], true);
        assert_eq!(logged["images"], 0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn delta_first_eval_and_fused_eval_out_one_turn_workflow() {
        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-fused-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let p_png = tmp_dir.join("fused_iso.png");
        let p_glb = tmp_dir.join("fused.glb");
        let p_svg = tmp_dir.join("fused.svg");

        let mut scene = Scene::new();
        // 1-turn fused eval + scene render (iso) + GLB + SVG for a 5-part assembly
        let code = "\
p0 = box(1, 1, 1, at=(0, 0, 0))
p1 = box(1, 1, 1, at=(3, 0, 0))
p2 = box(1, 1, 1, at=(6, 0, 0))
p3 = box(1, 1, 1, at=(9, 0, 0))
p4 = cyl(0.5, 1, at=(12, 0, 0))";
        let res = handle_tool_call(
            &mut scene,
            "eval",
            &json!({
                "code": code,
                "strict": true,
                "out": [p_png.to_str().unwrap(), p_glb.to_str().unwrap(), p_svg.to_str().unwrap()],
                "scene": true,
                "size": 128,
                "view": "iso"
            }),
        );
        let (content, is_err) = tool_call_content(res);
        assert!(!is_err, "{content:?}");
        let txt = content[0]["text"].as_str().unwrap();
        // Initial creation prints all 5 newly added parts
        for i in 0..5 {
            assert!(txt.contains(&format!("- p{i}:")), "{txt}");
        }
        assert!(txt.contains("scene iso preview"), "{txt}");
        assert!(txt.contains("exported multi-node scene"), "{txt}");
        assert!(txt.contains("drew scene engineering blueprint"), "{txt}");
        assert_eq!(content.len(), 2, "expected inline PNG from fused eval");
        assert!(p_png.exists() && p_glb.exists() && p_svg.exists());
        assert!(!scene.is_stale_since_render());
        assert!(!scene.is_stale_since_export());

        // Incremental edit to p2 collapses the 4 unchanged parts into 1 compact line
        let inc = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "p2 = p2 | bevel(vertical, 0.1, segs=1)" }),
        );
        assert!(!inc.is_error, "{}", inc.text);
        assert!(inc.text.contains("- p2:"), "{}", inc.text);
        assert!(!inc.text.contains("- p0:"), "unchanged p0 should be collapsed:\n{}", inc.text);
        assert!(!inc.text.contains("- p4:"), "unchanged p4 should be collapsed:\n{}", inc.text);
        assert!(inc.text.contains("unchanged(4): p0, p1, p3, p4 (all WT=ok)"), "{}", inc.text);
        assert!(inc.text.contains("sync: rev=r2 render=r1(stale) export=r1(stale)"), "{}", inc.text);

        // Read-only query collapses all 5 unchanged parts
        let q = handle_tool_call(&mut scene, "eval", &json!({ "code": "clearance(p0, p1)" }));
        assert!(!q.is_error, "{}", q.text);
        assert!(q.text.contains("unchanged(5): p0, p1, p2, p3, p4 (all WT=ok)"), "{}", q.text);
        assert!(q.text.contains("query: clearance(p0, p1):"), "{}", q.text);

        // Bad 'out' argument fails BEFORE mutating scene
        let rev_before = scene.revision();
        let bad_out = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "p5 = box(1,1,1)", "out": [""] }),
        );
        assert!(bad_out.is_error);
        assert_eq!(scene.revision(), rev_before);
        assert!(scene.get_part("p5").is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn fuzz_250_mcp_session_state_machine_invariants() {
        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-fuzz-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let log_file = tmp_dir.join("fuzz_session.jsonl");
        let views = ["quad", "front", "back", "right", "left", "top", "iso"];
        let topics = ["patterns", "deform", "curves", "uv", "remesh", "scene"];

        let mut rng: u64 = 0x5A6E_4721_CAFE_BEEF;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut scene = Scene::new();
        let mut checkpoints: Vec<String> = Vec::new();

        for step in 0..250u64 {
            let op = next_u64() % 11;
            let rev_before = scene.revision();
            let stale_r_before = scene.is_stale_since_render();
            let stale_e_before = scene.is_stale_since_export();
            let parts_before = scene.part_names();

            let (tool, args, kind) = match op {
                0 | 1 => {
                    // Add or mutate a valid part
                    let pid = next_u64() % 5;
                    let x = (pid as f64) * 3.0;
                    let sx = 1.0 + ((next_u64() % 10) as f64) * 0.1;
                    let code = if next_u64() % 2 == 0 {
                        format!("p{pid} = box({sx:.2}, 1.2, 1.0, at=({x:.1}, 0, 0)) | bevel(vertical, 0.08, segs=1)")
                    } else {
                        format!("p{pid} = cyl(0.55, 1.2, segs=16, at=({x:.1}, 0, 0)) | cut(cyl(0.2, 2.0, segs=12, at=({x:.1}, 0, 0)))")
                    };
                    ("eval", json!({ "code": code, "strict": true }), "mut_eval")
                }
                2 => {
                    // Fused eval + render + export in one call
                    let pid = next_u64() % 4;
                    let x = (pid as f64) * 3.0;
                    let view = views[(next_u64() as usize) % views.len()];
                    let p_png = tmp_dir.join(format!("s{step}.png"));
                    let p_glb = tmp_dir.join(format!("s{step}.glb"));
                    let code = format!("p{pid} = box(1.2, 1.2, 1.0, at=({x:.1}, 0, 0))");
                    (
                        "eval",
                        json!({
                            "code": code,
                            "strict": true,
                            "out": [p_png.to_str().unwrap(), p_glb.to_str().unwrap()],
                            "scene": true,
                            "size": 64,
                            "view": view
                        }),
                        "fused_eval",
                    )
                }
                3 => {
                    // Intentionally failing strict eval (empty cut) -> must auto-rollback with zero state drift
                    if let Some(p) = parts_before.first() {
                        (
                            "eval",
                            json!({ "code": format!("{p} = {p} | cut(box(100, 100, 100))"), "strict": true }),
                            "fail_eval",
                        )
                    } else {
                        ("eval", json!({ "code": "p0 = box(-1, 1, 1)", "strict": true }), "fail_eval")
                    }
                }
                4 => {
                    // Read-only spatial query (must NOT advance rev or mark stale)
                    if parts_before.len() >= 2 {
                        (
                            "eval",
                            json!({ "code": format!("clearance({}, {})", parts_before[0], parts_before[1]) }),
                            "readonly_eval",
                        )
                    } else if let Some(p) = parts_before.first() {
                        ("eval", json!({ "code": format!("section({p}, 0.0)") }), "readonly_eval")
                    } else {
                        ("inspect", json!({}), "inspect")
                    }
                }
                5 => {
                    // Single-part or full or topic inspect
                    let mode = next_u64() % 3;
                    if mode == 0 && !parts_before.is_empty() {
                        let p = &parts_before[(next_u64() as usize) % parts_before.len()];
                        ("inspect", json!({ "part": p }), "inspect")
                    } else if mode == 1 {
                        let t = topics[(next_u64() as usize) % topics.len()];
                        ("inspect", json!({ "topic": t }), "inspect")
                    } else {
                        ("inspect", json!({}), "inspect")
                    }
                }
                6 => {
                    // Checkpoint
                    let tag = format!("cp{}", step % 6);
                    if !checkpoints.contains(&tag) {
                        checkpoints.push(tag.clone());
                    }
                    ("tx", json!({ "action": "checkpoint", "tag": tag }), "checkpoint")
                }
                7 => {
                    // Rollback or undo
                    if !checkpoints.is_empty() && next_u64() % 2 == 0 {
                        let tag = checkpoints[(next_u64() as usize) % checkpoints.len()].clone();
                        ("tx", json!({ "action": "rollback", "tag": tag }), "rollback")
                    } else {
                        ("tx", json!({ "action": "undo" }), "undo")
                    }
                }
                8 | 9 => {
                    // Batch export (PNG view + GLB or SVG)
                    let view = views[(next_u64() as usize) % views.len()];
                    let p_png = tmp_dir.join(format!("e{step}.png"));
                    let p_out = if next_u64() % 2 == 0 {
                        tmp_dir.join(format!("e{step}.glb"))
                    } else {
                        tmp_dir.join(format!("e{step}.svg"))
                    };
                    (
                        "export",
                        json!({
                            "paths": [p_png.to_str().unwrap(), p_out.to_str().unwrap()],
                            "scene": !parts_before.is_empty(),
                            "size": 64,
                            "view": view
                        }),
                        "batch_export",
                    )
                }
                _ => {
                    // Reset occasionally
                    if step > 0 && step % 60 == 0 {
                        checkpoints.clear();
                        ("tx", json!({ "action": "reset" }), "reset")
                    } else {
                        ("export", json!({ "path": tmp_dir.join(format!("only{step}.stl")).to_str().unwrap() }), "stl_export")
                    }
                }
            };

            let rec_seq = step + 1;
            let res = handle_tool_call(&mut scene, tool, &args);
            append_journal_record(
                &log_file,
                &JournalEntry {
                    rec_seq,
                    tool,
                    args: &args,
                    scene: &scene,
                    res: &res,
                    elapsed_ms: 0.5,
                    is_retry: false,
                },
            )
            .unwrap();

            match kind {
                "mut_eval" => {
                    assert!(!res.is_error, "step {step} mut_eval failed: {}", res.text);
                    assert_eq!(scene.revision(), rev_before + 1);
                }
                "fused_eval" => {
                    assert!(!res.is_error, "step {step} fused_eval failed: {}", res.text);
                    assert_eq!(scene.revision(), rev_before + 1);
                    assert!(!scene.is_stale_since_render());
                    assert!(!scene.is_stale_since_export());
                    assert_eq!(res.images.len(), 1);
                }
                "fail_eval" => {
                    assert!(res.is_error, "step {step} fail_eval unexpectedly succeeded");
                    assert_eq!(scene.revision(), rev_before);
                    assert_eq!(scene.is_stale_since_render(), stale_r_before);
                    assert_eq!(scene.is_stale_since_export(), stale_e_before);
                    assert_eq!(scene.part_names(), parts_before);
                }
                "readonly_eval" | "inspect" | "checkpoint" => {
                    assert!(!res.is_error, "step {step} {kind} failed: {}", res.text);
                    assert_eq!(scene.revision(), rev_before);
                    assert_eq!(scene.is_stale_since_render(), stale_r_before);
                    assert_eq!(scene.is_stale_since_export(), stale_e_before);
                }
                "batch_export" => {
                    if parts_before.is_empty() {
                        assert!(res.is_error);
                    } else {
                        assert!(!res.is_error, "step {step} batch_export failed: {}", res.text);
                        assert!(!scene.is_stale_since_render());
                        assert!(!scene.is_stale_since_export());
                    }
                }
                "stl_export" => {
                    if parts_before.is_empty() {
                        assert!(res.is_error);
                    } else {
                        assert!(!res.is_error, "step {step} stl_export failed: {}", res.text);
                        assert!(!scene.is_stale_since_export());
                    }
                }
                "reset" => {
                    assert!(!res.is_error);
                    assert_eq!(scene.revision(), 0);
                    assert!(scene.part_names().is_empty());
                }
                _ => {
                    if !res.is_error {
                        assert!(scene.revision() > rev_before);
                    }
                }
            }

            // Every surviving part in strict mode must remain watertight & manifold
            for name in scene.part_names() {
                let inv = scene.get_invariants(&name).unwrap();
                assert!(inv.watertight && inv.non_manifold_edges == 0, "step {step} part {name} invalid");
            }
        }

        // Verify full 250-record JSONL journal integrity
        let log_text = std::fs::read_to_string(&log_file).unwrap();
        let records: Vec<Value> = log_text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(records.len(), 250);
        assert_eq!(records[0]["rec"], "r1");
        assert_eq!(records[249]["rec"], "r250");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn inspect_lint_on_an_empty_scene_is_not_a_pass() {
        let mut scene = Scene::new();
        let empty = handle_tool_call(&mut scene, "inspect", &json!({ "lint": true }));
        assert!(!empty.is_error, "{}", empty.text);
        assert!(!empty.text.contains("OK lint"), "{}", empty.text);
        assert!(empty.text.contains("EMPTY_SCENE"), "{}", empty.text);

        // A scalar-only eval still costs 0 lint tokens.
        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": "w = 5" }));
        assert!(!r.is_error, "{}", r.text);
        assert!(!r.text.contains("lint"), "{}", r.text);

        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": "b = box(w, 1, 1)" }));
        assert!(!r.is_error, "{}", r.text);
        let clean = handle_tool_call(&mut scene, "inspect", &json!({ "lint": true }));
        assert_eq!(clean.text, "OK lint: 0 findings");
    }

    #[test]
    fn inspect_lint_reports_contacts_and_defects() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let inspect = tools.iter().find(|t| t["name"] == "inspect").unwrap();
        assert_eq!(inspect["inputSchema"]["properties"]["lint"]["type"], json!("boolean"));

        let mut scene = Scene::new();
        let r = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = box(3, 3, 1, z0=0) | bevel(vertical, 0.2)\ntop = cyl(0.6, 1.5, segs=24) | on(base)" }),
        );
        assert!(!r.is_error, "{}", r.text);
        let clean = handle_tool_call(&mut scene, "inspect", &json!({ "lint": true }));
        assert!(!clean.is_error, "{}", clean.text);
        assert!(clean.text.contains("OK lint: 0 findings"), "{}", clean.text);
        assert!(clean.text.contains("base<->top=CONTACT"), "{}", clean.text);

        // Introduce interpenetration + grazing gap
        let r2 = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "clash = box(2, 2, 2, at=(0.5, 0, 0.5))\nfloat = box(1, 1, 1, z0=2.5004)" }),
        );
        assert!(!r2.is_error, "{}", r2.text);
        let bad = handle_tool_call(&mut scene, "inspect", &json!({ "lint": true }));
        assert!(!bad.is_error, "{}", bad.text);
        assert!(bad.text.contains("PART_INTERSECTION"), "{}", bad.text);
        assert!(bad.text.contains("GRAZING_GAP"), "{}", bad.text);
    }

    #[test]
    fn mcp_ax_auto_lint_nested_dirs_partial_out_and_multipart_note() {
        let schema = tools_schema();
        let tools = schema.as_array().unwrap();
        let eval_tool = tools.iter().find(|t| t["name"] == "eval").unwrap();
        assert_eq!(eval_tool["inputSchema"]["properties"]["part"]["type"], json!("string"));
        assert!(eval_tool["inputSchema"]["properties"]["out"]["description"].as_str().is_some());
        assert_eq!(
            eval_tool["inputSchema"]["properties"]["view"]["enum"],
            json!(["quad", "front", "back", "right", "left", "top", "iso"])
        );

        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-ax-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let mut scene = Scene::new();
        // Clean build emits 0 lint lines
        let clean = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "base = box(3, 3, 1, z0=0) | bevel(vertical, 0.2)\ntop = cyl(0.6, 1.5, segs=24) | on(base)" }),
        );
        assert!(!clean.is_error, "{}", clean.text);
        assert!(!clean.text.contains("lint["), "clean eval must emit 0 lint tokens:\n{}", clean.text);

        // Multi-part single export without scene=true or part emits NOTE + auto-creates nested parent dirs
        let nested_png = tmp_dir.join("nested/dir/preview.png");
        let single_exp = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": nested_png.to_str().unwrap(), "size": 64, "view": "iso" }),
        );
        assert!(!single_exp.is_error, "{}", single_exp.text);
        assert!(nested_png.exists(), "nested parent dirs should be auto-created");
        assert!(
            single_exp.text.contains("NOTE: exported last part 'top' only (parts=2); pass scene=true for all parts"),
            "{}",
            single_exp.text
        );

        // Explicit part suppresses the multi-part NOTE
        let explicit_png = tmp_dir.join("nested/dir/base.png");
        let explicit_exp = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": explicit_png.to_str().unwrap(), "part": "base", "size": 64 }),
        );
        assert!(!explicit_exp.is_error, "{}", explicit_exp.text);
        assert!(!explicit_exp.text.contains("NOTE: exported last part"), "{}", explicit_exp.text);

        // Defective eval auto-appends compact critique lines directly on eval
        let dirty = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "clash = box(2, 2, 2, at=(0.5, 0, 0.5))\nfloat = box(1, 1, 1, z0=2.5004)" }),
        );
        assert!(!dirty.is_error, "{}", dirty.text);
        assert!(dirty.text.contains("lint[WARN|PART_INTERSECTION]"), "{}", dirty.text);
        assert!(dirty.text.contains("lint[WARN|GRAZING_GAP]"), "{}", dirty.text);

        // Partial eval(out=[...]) failure preserves obs.text and reports committed revision
        let ok_png = tmp_dir.join("partial/ok.png");
        let bad_ext = tmp_dir.join("partial/bad.xyz");
        let partial = handle_tool_call(
            &mut scene,
            "eval",
            &json!({
                "code": "extra = box(1, 1, 1, at=(10, 0, 0))",
                "out": [ok_png.to_str().unwrap(), bad_ext.to_str().unwrap()],
                "scene": true,
                "size": 64
            }),
        );
        assert!(partial.is_error, "{}", partial.text);
        assert!(ok_png.exists());
        assert!(partial.text.contains("- extra:"), "obs.text should be preserved:\n{}", partial.text);
        assert!(
            partial.text.contains(&format!("failed after eval succeeded (scene at r{})", scene.revision())),
            "{}",
            partial.text
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn conflicting_export_targets_do_not_change_the_scene() {
        let mut scene = Scene::new();
        let rev = scene.revision();
        let args = json!({"part":"a", "scene":true, "code":"a = box(1,1,1)", "out":["ignored.glb"]});
        let eval = handle_tool_call(&mut scene, "eval", &args);
        let export = handle_tool_call(&mut scene, "export", &json!({"part":"a", "scene":true, "path":"ignored.glb"}));
        for result in [eval, export] {
            assert!(result.is_error && result.text.contains("Choose 'part' or 'scene=true'"), "{}", result.text);
        }
        assert_eq!(scene.revision(), rev);
    }

    #[test]
    fn wrong_typed_arguments_are_refused_not_defaulted() {
        let tmp = std::env::temp_dir().join(format!("sculta-mcp-arg-types-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("temp dir");
        let mut scene = Scene::new();
        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": "a = box(1, 1, 1)\nb = sphere(0.5, at=(3, 0, 0))" }));
        assert!(!r.is_error, "{}", r.text);
        let png = tmp.join("t.png");

        // A string where the schema says boolean or integer must not fall back to the default.
        for (tool, args, expected) in [
            ("export", json!({ "path": png, "scene": "true" }), r#"ERR: 'scene' must be a boolean, got "true""#),
            ("export", json!({ "path": png, "size": "64" }), r#"ERR: 'size' must be an integer, got "64""#),
            ("export", json!({ "path": png, "size": -64 }), "ERR: 'size' must be a non-negative 32-bit integer, got -64"),
            ("export", json!({ "path": png, "part": ["a"] }), r#"ERR: 'part' must be a string, got ["a"]"#),
            ("export", json!({ "path": png, "view": 1 }), "ERR: 'view' must be a string, got 1"),
            ("inspect", json!({ "lint": "true" }), r#"ERR: 'lint' must be a boolean, got "true""#),
            ("inspect", json!({ "topic": true }), "ERR: 'topic' must be a string, got true"),
            ("tx", json!({ "action": "checkpoint", "tag": 7 }), "ERR: 'tag' must be a string, got 7"),
        ] {
            let r = handle_tool_call(&mut scene, tool, &args);
            assert!(r.is_error, "{tool} {args}: {}", r.text);
            assert_eq!(r.text, expected, "{tool} {args}");
        }
        assert!(!png.exists(), "a refused export must not write");
        assert!(scene.rollback_latest().is_err(), "the refused tx must not save a checkpoint");

        // eval refuses before the code runs, for strict and for the fused export options alike.
        let rattle = "r = box(4, 4, 4) | cut(box(3, 3, 3)) | add(sphere(0.5))";
        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": rattle, "strict": "false" }));
        assert_eq!(r.text, r#"ERR: 'strict' must be a boolean, got "false""#);
        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": "c = box(1, 1, 1)", "out": [png], "scene": "true" }));
        assert_eq!(r.text, r#"ERR: 'scene' must be a boolean, got "true""#);
        assert_eq!(scene.part_names().len(), 2, "a refused eval must not run");
        assert!(!png.exists());

        // null is the same as leaving the argument out, and a whole-number float is a size.
        let r = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": png, "scene": null, "size": null, "view": null, "part": null }),
        );
        assert!(!r.is_error, "{}", r.text);
        assert!(r.text.contains("512x512"), "{}", r.text);
        let r = handle_tool_call(&mut scene, "export", &json!({ "path": png, "scene": true, "size": 256.0 }));
        assert!(r.text.starts_with("OK rendered 256x256 scene"), "{}", r.text);
        let r = handle_tool_call(&mut scene, "eval", &json!({ "code": rattle, "strict": false }));
        assert!(!r.text.contains("invariant violation"), "{}", r.text);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue_144_tx_rollback_without_tag_restores_latest_checkpoint() {
        let mut scene = Scene::new();
        let empty = handle_tool_call(&mut scene, "tx", &json!({ "action": "rollback" }));
        assert!(empty.is_error, "rollback with no checkpoints must error");
        assert!(empty.text.contains("no checkpoints saved"), "{}", empty.text);

        let r1 = handle_tool_call(&mut scene, "eval", &json!({ "code": "p = box(1,1,1)" }));
        assert!(!r1.is_error, "{}", r1.text);
        let ckpt = handle_tool_call(
            &mut scene,
            "tx",
            &json!({ "action": "checkpoint", "tag": "before" }),
        );
        assert!(!ckpt.is_error, "{}", ckpt.text);

        let r2 = handle_tool_call(&mut scene, "eval", &json!({ "code": "q = sphere(3)" }));
        assert!(!r2.is_error, "{}", r2.text);
        assert_eq!(scene.part_names().len(), 2);

        let rb = handle_tool_call(&mut scene, "tx", &json!({ "action": "rollback" }));
        assert!(!rb.is_error, "{}", rb.text);
        assert!(rb.text.contains("OK rolled back to 'before'"), "{}", rb.text);
        assert!(rb.text.contains("parts=1"), "{}", rb.text);
        assert_eq!(scene.part_names(), vec!["p".to_string()]);
    }

    #[test]
    fn issue_171_preview_success_text_reports_clamped_png_dimensions() {
        let tmp_dir = std::env::temp_dir().join(format!("sculta-mcp-size-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut scene = Scene::new();
        let fused = tmp_dir.join("fused.png");
        let r1 = handle_tool_call(
            &mut scene,
            "eval",
            &json!({
                "code": "units(\"mm\")\nplate = box(26, 9, 4, z0=0)",
                "strict": true,
                "out": [fused.to_str().unwrap()],
                "scene": true,
                "view": "top",
                "size": 96
            }),
        );
        assert!(!r1.is_error, "{}", r1.text);
        let fused_bytes = std::fs::read(&fused).unwrap();
        assert_eq!(png_dimensions(&fused_bytes), Some((128, 128)));
        assert!(r1.text.contains("OK rendered 128x128 scene top preview"), "{}", r1.text);

        let batch = tmp_dir.join("batch.png");
        let r2 = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "paths": [batch.to_str().unwrap()], "scene": true, "view": "top", "size": 96 }),
        );
        assert!(!r2.is_error, "{}", r2.text);
        let batch_bytes = std::fs::read(&batch).unwrap();
        assert_eq!(png_dimensions(&batch_bytes), Some((128, 128)));
        assert!(r2.text.contains("OK rendered 128x128 scene top preview"), "{}", r2.text);

        let single_hi = tmp_dir.join("single_hi.png");
        let r3 = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "path": single_hi.to_str().unwrap(), "view": "iso", "size": 4096 }),
        );
        assert!(!r3.is_error, "{}", r3.text);
        let hi_bytes = std::fs::read(&single_hi).unwrap();
        assert_eq!(png_dimensions(&hi_bytes), Some((2048, 2048)));
        assert!(r3.text.contains("OK rendered 2048x2048 iso preview"), "{}", r3.text);

        let control = tmp_dir.join("control.png");
        let r4 = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "paths": [control.to_str().unwrap()], "scene": true, "view": "top", "size": 192 }),
        );
        assert!(!r4.is_error, "{}", r4.text);
        let ctrl_bytes = std::fs::read(&control).unwrap();
        assert_eq!(png_dimensions(&ctrl_bytes), Some((192, 192)));
        assert!(r4.text.contains("OK rendered 192x192 scene top preview"), "{}", r4.text);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    fn reader(input: &[u8], cap: usize) -> BufReader<Cursor<Vec<u8>>> {
        BufReader::with_capacity(cap, Cursor::new(input.to_vec()))
    }

    fn read<R: io::BufRead>(reader: &mut R, max: usize) -> Frame {
        read_frame(reader, max).expect("frame read")
    }

    fn assert_line(frame: Frame, expected: &str) {
        match frame {
            Frame::Line(line) => assert_eq!(line, expected),
            Frame::TooLong => panic!("expected a line, got an oversized frame"),
            Frame::Eof => panic!("expected a line, got eof"),
        }
    }

    #[test]
    fn frames_within_limit_and_eof() {
        let mut r = reader(b"{\"a\":1}\n{\"b\":2}\n", 3);
        assert_line(read(&mut r, 64), "{\"a\":1}\n");
        assert_line(read(&mut r, 64), "{\"b\":2}\n");
        assert!(matches!(read(&mut r, 64), Frame::Eof));
    }

    #[test]
    fn frame_limit_includes_the_newline() {
        let mut r = reader(b"abcd\n", 16);
        assert_line(read(&mut r, 5), "abcd\n");
        let mut r = reader(b"abcd\n", 16);
        assert!(matches!(read(&mut r, 4), Frame::TooLong));
    }

    #[test]
    fn oversized_frame_is_drained_and_the_session_recovers() {
        let mut input = vec![b'x'; 128];
        input.push(b'\n');
        input.extend_from_slice(b"{\"ok\":true}\n");
        let mut r = reader(&input, 7);
        assert!(matches!(read(&mut r, 64), Frame::TooLong));
        assert_line(read(&mut r, 64), "{\"ok\":true}\n");
        assert!(matches!(read(&mut r, 64), Frame::Eof));
    }

    #[test]
    fn unterminated_final_frame_behaves_like_read_line() {
        let mut r = reader(b"last", 2);
        assert_line(read(&mut r, 16), "last");
        assert!(matches!(read(&mut r, 16), Frame::Eof));

        let mut r = reader(b"0123456789", 4);
        assert!(matches!(read(&mut r, 8), Frame::TooLong));
        assert!(matches!(read(&mut r, 8), Frame::Eof));
    }

    #[test]
    fn issue_809_inspect_and_export_address_lint_instance_names() {
        let dir = std::env::temp_dir().join(format!("sculta-mcp-809-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out_glb = dir.join("plank_1.glb");

        let mut scene = Scene::new();
        let ev = handle_tool_call(
            &mut scene,
            "eval",
            // Two copies of a hidden helper, side by side along X and sharing the face at x = 1.5.
            &json!({ "code": "_plank = box(2.5, 1, 0.5)\ninst(_plank, at=[(0.25, 0, 1), (2.75, 0, 1)])" }),
        );
        assert!(!ev.is_error, "{}", ev.text);

        let lint = handle_tool_call(&mut scene, "inspect", &json!({ "lint": true }));
        assert!(!lint.is_error, "{}", lint.text);
        assert!(lint.text.contains("plank_0<->plank_1=CONTACT"), "{}", lint.text);

        let insp = handle_tool_call(&mut scene, "inspect", &json!({ "part": "plank_0" }));
        assert!(!insp.is_error, "{}", insp.text);
        assert!(insp.text.contains("bbox=[-1.00,-0.50,0.75]..[1.50,0.50,1.25]"), "{}", insp.text);
        assert!(insp.text.contains("features(plank_0):"), "{}", insp.text);

        let exp = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "part": "plank_1", "path": out_glb.to_str().unwrap() }),
        );
        assert!(!exp.is_error, "{}", exp.text);
        let bytes = std::fs::read(&out_glb).unwrap();
        let loaded = sculta_core::import::read_glb_bytes(&bytes).unwrap();
        let bb = loaded.aabb();
        assert!((bb.min.x - 1.5).abs() < 1e-4 && (bb.max.x - 4.0).abs() < 1e-4, "{bb:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn issue_808_single_export_note_lists_omitted_parts_and_instances() {
        let dir = std::env::temp_dir().join(format!("sculta-mcp-808-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("one.glb");
        let p2 = dir.join("two.glb");
        let p3 = dir.join("three.glb");

        // Mixed scene: 1 named part + 2 instances -> implicit export omits s_0, s_1.
        let mut scene = Scene::new();
        let ev = handle_tool_call(
            &mut scene,
            "eval",
            &json!({ "code": "a = box(1, 1, 1)\n_s = box(0.5, 0.5, 0.5)\ninst(_s, at=[(2, 0, 0), (4, 0, 0)])" }),
        );
        assert!(!ev.is_error, "{}", ev.text);
        let implicit = handle_tool_call(&mut scene, "export", &json!({ "path": p1.to_str().unwrap() }));
        assert!(!implicit.is_error, "{}", implicit.text);
        assert!(
            implicit.text.contains("NOTE: exported last part 'a' only")
                && implicit.text.contains("omitted: s_0, s_1")
                && implicit.text.contains("pass scene=true"),
            "{}",
            implicit.text
        );

        // Explicit part or scene=true stays quiet.
        let explicit = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "part": "a", "path": p2.to_str().unwrap() }),
        );
        assert!(!explicit.is_error && !explicit.text.contains("NOTE:"), "{}", explicit.text);

        let whole = handle_tool_call(
            &mut scene,
            "export",
            &json!({ "scene": true, "path": p3.to_str().unwrap() }),
        );
        assert!(!whole.is_error && !whole.text.contains("NOTE:"), "{}", whole.text);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
