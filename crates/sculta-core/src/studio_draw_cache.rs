/// # Safety
/// Caller provides n immutable decoded index words and one exclusive
/// triple for FIFO32 misses, misses per triangle and per referenced vertex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_draw_cache_v1(
    n: usize, vertex_count: usize, indices: *const u32, out: *mut [f64; 3],
) -> i32 {
    if !(3..=12_000_000).contains(&n) || indices.is_null() || out.is_null()
        || !indices.is_aligned() || !out.is_aligned()
    {
        return 0;
    }
    let indices = unsafe { std::slice::from_raw_parts(indices, n) };
    match crate::vertex_cache::delivery_cache(indices, vertex_count) {
        Ok(stats) => {
            unsafe { *out = [stats.cache_misses as f64, stats.acmr, stats.atvr] };
            1
        }
        Err(_) => 0,
    }
}
