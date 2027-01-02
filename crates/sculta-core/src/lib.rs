//! sculta-core: Headless, transactional, agent-native 3D polyhedral modeling kernel.
//!
//! Designed around:
//! - Double-precision polyhedral meshes with persistent topological lineage/tags
//! - Semantic & geometric selectors (zero reliance on fragile integer indices)
//! - Tolerance-guided BVH-localized CSG booleans with coplanar tie-breaking, repair, and perturbation retry
//! - Catmull-Clark subdivision, polyhedral bevel, extrude, inset, revolve, sweep, shell, solidify, deformers
//! - Copy-on-write (Arc) transactional snapshots/rollback and automatic topological invariants
//! - Compact (~100-token) spatial/topological observation & delta channel
//! - Native binary GLB (glTF 2.0 Y-up), analytic B-Rep STEP AP214, 3MF, OBJ, and binary STL export
//! - A model length unit per scene (default metre) that the 3MF, STEP and GLB exporters honour

pub mod analytic;
pub mod bevel;
mod bevel_pro;
pub mod boolean;
pub mod boundary;
pub mod box_grid;
#[doc(hidden)]
pub mod bvh4;
mod cdt;
pub(crate) mod codecs;
pub mod convert;
pub mod curves;
pub mod deform;
pub mod edge_split;
pub mod export;
pub mod export_opts;
pub mod face_fit;
mod fasthash;
pub mod features;
pub(crate) mod formats;
pub mod fs_roots;
pub mod import;
pub mod instancing;
pub mod invariants;
pub mod math;
pub mod influence;
pub mod mesh;
#[doc(hidden)]
pub mod op_cache;
pub mod ops;
pub mod primitives;
pub mod packed_placement;
pub mod packed_region;
pub mod packed_revision;
pub mod packed_topology;
pub mod packed_transform;
pub mod print_facets;
pub mod quad_refine;
pub mod quad_ring;
pub mod unsubdivide;
pub mod bridge;
pub mod remesh;
pub mod render;
pub mod studio_preview;
pub mod repair;
pub mod scene;
pub mod sdf_blend;
pub mod selector;
pub(crate) mod simd;
pub mod sketch2d;
pub mod packed_decimal;
pub mod spatial;
pub mod step_brep;
pub mod ttf;
pub mod units;
pub mod model_paint;
pub mod uv;
pub mod uv_policy;
pub mod vertex_cache;

pub use analytic::{AnalyticSurface, SurfaceRef, MIN_ANALYTIC_CURVED_SEGS};
pub use codecs::base64_encode;
pub use convert::{
    convert_bytes, convert_file, ConvertError, ConvertOptions, ConvertReport, Encoding, Format,
    PartMode, UpAxis,
};
pub use export_opts::{ExportSettings, GlbOptions};
pub use features::{CylindricalFeature, MeshFeatures, PlanarRegion, WallThicknessReport};
pub use invariants::{
    LintFinding, LintOptions, LintProfile, LintReport, LintSeverity, MeshInvariants,
};
pub use mesh::{
    DecalAnchor, Face, LineageId, Material, Pivot, PlanarTriangleJoin, PolyMesh, Tag, TangentMode,
    Texture,
};
pub use ops::{grid_on_faces, FaceGridOptions};
pub use render::{BlueprintOptions, FitCalloutSpec, PreviewOptions, RenderMode};
pub use repair::{repair_mesh, RepairOptions, RepairReport};
pub use scene::{
    Observation, Scene, SceneCamera, SceneError, SceneLight, SceneLightKind, SectionObservation,
};
pub use sdf_blend::{smooth_boolean, SmoothBoolOp};
pub use selector::{EdgeSelector, FaceSelector};
pub use sketch2d::{
    boolean_2d, chamfer_2d, circle_2d, clip_grid_on_region_2d, ellipse_2d, extrude_region_2d,
    fillet_2d, offset_2d, rect_2d, regpoly_2d, slot_2d, BoolOp2d, JoinStyle2d, Pt2,
};
pub use spatial::{
    is_assembly_connected, slide_clearance, swing_clearance, AnalyticClearanceReport,
    ClearanceReport, ClearanceSource, ContactKind, PartContact, SectionReport,
    SweepClearanceReport,
};
pub use units::Unit;

mod studio_draw_cache;

mod studio_weld;
pub mod studio_deform;

pub const STUDIO_INWARD_CORNER: bool = true;

pub const STUDIO_SQUARE_CORNER: bool = true;

pub const STUDIO_CONCAVE_BEVEL: bool = true;

pub const STUDIO_EDGE_SEGMENT_MAX: usize = 1000;

pub use studio_operations::studio_vertex_grid;

mod studio_operations;
pub use studio_operations::studio_chamfer_replay;
mod studio_fill;
pub use studio_fill::studio_cap_indices;
mod studio_edge_split;
mod studio_fill_mesh;
mod studio_footprint;
mod studio_solidify;
mod studio_winding;
mod studio_walls;
pub mod studio_rim;
mod studio_outline;
mod studio_quad_fill;
mod studio_uv;
mod studio_paint;
