//! Studio-only authoring geometry. All lengths are little-endian u32 counts.
//! The parent import module owns the same weld and winding rules as OBJ.
use super::{ensure_outward_winding_if_closed, exact_position_key, PolyMesh, Vec3};
use smallvec::SmallVec;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Read;

pub(crate) const LIMIT: usize = 16 << 20;
const INVALID: &str = "Invalid Studio binary geometry or budget exceeded";

fn read<const N: usize>(data: &mut &[u8]) -> Result<[u8; N], String> {
    let mut buffer = [0; N];
    data.read_exact(&mut buffer).map_err(|_| INVALID)?;
    Ok(buffer)
}

fn count(data: &mut &[u8]) -> Result<usize, String> {
    Ok(u32::from_le_bytes(read(data)?) as usize)
}

#[path = "studio_import.rs"] mod studio_import;
pub(crate) fn decode(mut data: &[u8]) -> Result<PolyMesh, String> {
    if data.starts_with(b"SPI1") { return studio_import::decode(data); }
    decode_geometry(data, false)
}

fn decode_geometry(mut data: &[u8], preserve_winding: bool) -> Result<PolyMesh, String> {
    if data.len() > LIMIT
        || read::<4>(&mut data)? != *b"SPM1"
        || count(&mut data)? != 1
        || count(&mut data)? != 0
    {
        return Err(INVALID.into());
    }
    let nv = count(&mut data)?;
    let nf = count(&mut data)?;
    let nc = count(&mut data)?;
    if !(1..=20000).contains(&nv)
        || !(1..=20000).contains(&nf)
        || !(3 * nf..=256 * nf).contains(&nc)
        || data.len() != 24 * nv + 4 * (nf + nc)
    {
        return Err(INVALID.into());
    }
    let mut points = Vec::with_capacity(nv);
    for _ in 0..nv {
        let mut p = [0.0; 3];
        for v in &mut p {
            *v = f64::from_le_bytes(read(&mut data)?);
            if !v.is_finite() || v.abs() > 3.4e38 {
                return Err(INVALID.into());
            }
        }
        points.push(Vec3::from_array(p));
    }

    let (mut sizes, mut corners) = data.split_at(nf * 4);
    let mut mesh = PolyMesh::new();
    let mut weld = HashMap::new();
    let mut seen = HashSet::new();
    for _ in 0..nf {
        let n = count(&mut sizes)?;
        if !(3..=256).contains(&n) {
            return Err(INVALID.into());
        }
        seen.clear();
        let mut face = SmallVec::<[usize; 4]>::with_capacity(n);
        for _ in 0..n {
            let index = count(&mut corners)?;
            if !seen.insert(index) {
                return Err(INVALID.into());
            }
            let p = *points.get(index).ok_or(INVALID)?;
            let id = *weld
                .entry(exact_position_key(p))
                .or_insert_with(|| mesh.add_vert(p));
            if face.last() != Some(&id) {
                face.push(id);
            }
        }
        if face.len() >= 3 && face.first() == face.last() {
            face.pop();
        }
        if face.len() >= 3 {
            mesh.add_face(face, 0, Some("imported"));
        }
    }
    if !corners.is_empty() || mesh.faces.is_empty() {
        return Err(INVALID.into());
    }
    if !preserve_winding {
        ensure_outward_winding_if_closed(&mut mesh);
    }
    Ok(mesh)
}

pub(crate) fn encode<'a>(
    parts: impl Iterator<Item = (&'a str, Cow<'a, PolyMesh>)>,
) -> Result<Vec<u8>, String> {
    let mut data = b"SPM1\0\0\0\0".to_vec();
    let (mut count, mut points, mut faces) = (0u32, 0, 0);
    for (name, mesh) in parts {
        count += 1;
        let nv = mesh.verts.len();
        let nf = mesh.faces.len();
        points += nv;
        faces += nf;
        if count > 128
            || !(1..=1024).contains(&name.len())
            || nv == 0
            || nf == 0
            || points > 20000
            || faces > 20000
        {
            return Err(INVALID.into());
        }
        let mut nc = 0;
        for face in &mesh.faces {
            if !(3..=256).contains(&face.verts.len()) {
                return Err(INVALID.into());
            }
            nc += face.verts.len();
        }
        if data.len() + 16 + name.len() + 24 * nv + 4 * (nf + nc) > LIMIT {
            return Err(INVALID.into());
        }
        for n in [name.len(), nv, nf, nc] {
            data.extend_from_slice(&(n as u32).to_le_bytes());
        }
        data.extend_from_slice(name.as_bytes());
        for v in &mesh.verts {
            if v.to_array().iter().any(|x| !x.is_finite() || x.abs() > 3.4e38) {
                return Err(INVALID.into());
            }
            for value in crate::quad_ring::obj_position(*v) {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        for f in &mesh.faces {
            data.extend_from_slice(&(f.verts.len() as u32).to_le_bytes());
        }
        for f in &mesh.faces {
            for &i in &f.verts {
                if i >= nv {
                    return Err(INVALID.into());
                }
                data.extend_from_slice(&(i as u32).to_le_bytes());
            }
        }
    }
    if count == 0 {
        return Err(INVALID.into());
    }
    data[4..8].copy_from_slice(&count.to_le_bytes());
    Ok(data)
}

// Studio keeps the mapping alive and immutable until strict eval returns.
// Only this worker's one-shot, random session-local names are accepted.
#[cfg(windows)]
pub(crate) fn load_shared(key: &str) -> Result<PolyMesh, String> {
    let mut fields = key.strip_prefix("studio-spm-").ok_or(INVALID)?.split('-');
    let nonce = fields.next().ok_or(INVALID)?;
    let offset = fields.next().and_then(|v| v.parse::<usize>().ok()).ok_or(INVALID)?;
    let size = fields.next().and_then(|v| v.parse::<usize>().ok()).ok_or(INVALID)?;
    if fields.next().is_some() || size == 0 || size > LIMIT || offset > LIMIT - size {
        return Err(INVALID.into());
    }
    mapped(nonce, offset + size, false, |ptr| {
        // The parent holds the immutable input through the complete eval.
        decode(unsafe { std::slice::from_raw_parts(ptr.add(offset), size) })
    })
}

pub(crate) fn write(path: &std::path::Path, data: &[u8]) -> Result<(), String> {
    #[cfg(windows)]
    if let Some(nonce) = path.file_stem().and_then(|s| s.to_str())
        .and_then(|s| s.strip_prefix("studio-out-")) {
        if data.is_empty() || data.len() > LIMIT {
            return Err(INVALID.into());
        }
        return mapped(nonce, data.len() + 4, true, |ptr| {
            // Publish length last. Studio only reads after the RPC succeeds.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(4), data.len());
                ptr.cast::<u32>().write_unaligned((data.len() as u32).to_le());
            }
            Ok(())
        });
    }
    std::fs::write(path, data).map_err(|e| e.to_string())
}

#[cfg(windows)]
fn mapped<T>(nonce: &str, length: usize, output: bool,
             use_view: impl FnOnce(*mut u8) -> Result<T, String>) -> Result<T, String> {
    use std::ffi::c_void;
    type Handle = *mut c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenFileMappingW(access: u32, inherit: i32, name: *const u16) -> Handle;
        fn MapViewOfFile(handle: Handle, access: u32, high: u32, low: u32, size: usize) -> Handle;
        fn UnmapViewOfFile(ptr: Handle) -> i32;
        fn CloseHandle(handle: Handle) -> i32;
    }
    struct View(Handle);
    impl Drop for View {
        fn drop(&mut self) {
            unsafe { UnmapViewOfFile(self.0); }
        }
    }

    if nonce.len() != 32 || !nonce.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(INVALID.into());
    }
    let direction = if output { "out" } else { "spm" };
    let name: Vec<u16> = format!("Local\\propc-{direction}-{}-{nonce}\0", std::process::id())
        .encode_utf16().collect();
    let access = if output { 2 } else { 4 }; // FILE_MAP_WRITE / FILE_MAP_READ
    // Map exactly through the last requested byte. Windows rejects a view
    // larger than the backing section. The decoded mesh owns all its data.
    unsafe {
        let handle = OpenFileMappingW(access, 0, name.as_ptr());
        if handle.is_null() {
            return Err("Missing Studio mesh mapping".into());
        }
        let ptr = MapViewOfFile(handle, access, 0, 0, length);
        CloseHandle(handle);
        if ptr.is_null() {
            return Err("Invalid Studio mesh mapping".into());
        }
        let view = View(ptr);
        use_view(view.0.cast::<u8>())
    }
}
