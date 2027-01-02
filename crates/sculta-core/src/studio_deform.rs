//! Buffer adapters for directed point correspondence.
use std::{panic::catch_unwind, slice};

pub fn recover(
    old: &[&[usize]],
    new: &[&[usize]],
    src: &[[f32; 3]],
    dst: &[[f32; 3]],
    anchors: &[Option<usize>],
) -> Option<Vec<usize>> {
    crate::spatial::deformed_sources(old, new, src, dst, anchors, 1e5)
}

/// # Safety
/// Caller owns 2*nv XYZ points, 2*nf sizes, nc local corner indices and
/// a disjoint mutable nv array of anchors (u32::MAX for unknown).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_deform_v1(
    nv: usize,
    nf: usize,
    nc: usize,
    xyz: *const [f32; 3],
    sizes: *const u32,
    corners: *const u32,
    ids: *mut u32,
) -> i32 {
    unsafe { buffers(nv, nf, nc, xyz, sizes, corners, ids, |pts, loops, ids| {
        let anchors = ids.iter().map(|&v| (v != u32::MAX).then_some(v as usize)).collect::<Vec<_>>();
        recover(&loops[..nf], &loops[nf..], &pts[..nv], &pts[nv..], &anchors)
    }) }
}

/// # Safety
/// Caller owns 2*nv XYZ points, 2*nf sizes, nc local corner indices and
/// a disjoint mutable nv array of output IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_correspond_v1(
    nv: usize,
    nf: usize,
    nc: usize,
    xyz: *const [f64; 3],
    sizes: *const u32,
    corners: *const u32,
    ids: *mut u32,
) -> i32 {
    unsafe { buffers(nv, nf, nc, xyz, sizes, corners, ids, |pts, loops, _| {
        crate::spatial::corresponding_sources(
            &pts[..nv], &pts[nv..], &loops[..nf], &loops[nf..], 1e-6, 1e-8,
        )
    }) }
}

unsafe fn buffers<T: Copy + Into<f64> + std::panic::RefUnwindSafe>(
    nv: usize, nf: usize, nc: usize, xyz: *const [T;3], sizes: *const u32,
    corners: *const u32, ids: *mut u32,
    query: impl FnOnce(&[[T;3]], &[&[usize]], &[u32]) -> Option<Vec<usize>> + std::panic::UnwindSafe,
) -> i32 {
    if nv == 0
        || nv > 1_000_000
        || nc > 1_000_000
        || nf == 0
        || nf > nc / 6
        || xyz.is_null()
        || sizes.is_null()
        || corners.is_null()
        || ids.is_null()
        || !xyz.is_aligned()
        || !sizes.is_aligned()
        || !corners.is_aligned()
        || !ids.is_aligned()
    {
        return -1;
    }
    catch_unwind(|| {
        let pts = unsafe { slice::from_raw_parts(xyz, 2 * nv) };
        let sizes = unsafe { slice::from_raw_parts(sizes, 2 * nf) };
        let corners = unsafe { slice::from_raw_parts(corners, nc) };
        let ids = unsafe { slice::from_raw_parts_mut(ids, nv) };
        if !sizes.iter().all(|n| (3..=256).contains(n))
            || sizes.iter().map(|&n| n as usize).sum::<usize>() != nc
            || !pts.iter().flatten().all(|&x| x.into().is_finite())
            || corners.iter().any(|&v| v as usize >= nv)
        {
            return -1;
        }
        let points: Vec<_> = corners.iter().map(|&v| v as usize).collect();
        let mut offset = 0;
        let loops: Vec<_> = sizes
            .iter()
            .map(|&n| {
                let from = offset;
                offset += n as usize;
                &points[from..offset]
            })
            .collect();
        let Some(map) = query(pts, &loops, ids) else {
            return 0;
        };
        for (v, i) in ids.iter_mut().zip(map) {
            *v = i as u32;
        }
        1
    })
    .unwrap_or(-1)
}
