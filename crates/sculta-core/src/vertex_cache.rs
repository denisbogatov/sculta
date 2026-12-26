//! Per-draw triangle scheduling with source triangle correspondence.
//! Adapted from wrong-nebula/sculta 2c80f1ea45c5f2fd6c9bb28c34c60af01e1800f9,
//! crates/forma-gamedev/src/vcache.rs (GPL-3.0-or-later).
//! The cache simulation measures FIFO misses, not wall-clock rendering time.
//! References:
//! - Tom Forsyth, *Linear-Speed Vertex Cache Optimisation*, 2006 (cache size 32,
//!   `CacheDecayPower = 1.5`, `LastTriScore = 0.75`, `ValenceBoostScale = 2.0`,
//!   `ValenceBoostPower = 0.5`).
//! - Arseny Kapoulkine (`zeux/meshoptimizer`): compute normals/tangents BEFORE reordering
//!   indices and vertices.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MAX_VERTEX_CACHE_SIZE: usize = 32;
const CACHE_DECAY_POWER: f32 = 1.5;
const LAST_TRI_SCORE: f32 = 0.75;
const VALENCE_BOOST_SCALE: f32 = 2.0;
const VALENCE_BOOST_POWER: f32 = 0.5;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VertexCacheStats {
    pub triangle_count: usize,
    pub vertex_count: usize,
    pub cache_size: usize,
    pub cache_misses: usize,
    /// Average Cache Miss Ratio (`cache_misses / triangle_count`, ideal ~0.5–0.75 on closed meshes).
    pub acmr: f64,
    /// Average Transform to Vertex Ratio (`cache_misses / unique_referenced_vertices`, ideal ~1.0).
    pub atvr: f64,
}

/// Simulate a post-transform FIFO vertex cache of size `cache_size`
/// and return ACMR / ATVR metrics.
#[must_use]
fn analyze_vertex_cache(
    indices: &[u32],
    vertex_count: usize,
    cache_size: usize,
) -> VertexCacheStats {
    let tri_count = indices.len() / 3;
    let cap = cache_size.max(3);
    if tri_count == 0 {
        return VertexCacheStats {
            triangle_count: 0,
            vertex_count,
            cache_size: cap,
            cache_misses: 0,
            acmr: 0.0,
            atvr: 0.0,
        };
    }

    let mut fifo: VecDeque<u32> = VecDeque::with_capacity(cap);
    let mut used = vec![false; vertex_count.max(1)];
    let mut unique_used = 0usize;
    let mut misses = 0usize;

    for &idx in &indices[..tri_count * 3] {
        let ui = idx as usize;
        if ui < used.len() && !used[ui] {
            used[ui] = true;
            unique_used += 1;
        }
        if !fifo.contains(&idx) {
            misses += 1;
            if fifo.len() >= cap {
                fifo.pop_front();
            }
            fifo.push_back(idx);
        }
    }

    let acmr = misses as f64 / tri_count as f64;
    let atvr = if unique_used > 0 {
        misses as f64 / unique_used as f64
    } else {
        0.0
    };

    VertexCacheStats {
        triangle_count: tri_count,
        vertex_count,
        cache_size: cap,
        cache_misses: misses,
        acmr,
        atvr,
    }
}

#[inline]
fn find_vertex_score(cache_pos: i32, active_tris: u32) -> f32 {
    if active_tris == 0 {
        return -1.0;
    }
    let mut score = if cache_pos < 0 {
        0.0
    } else if cache_pos < 3 {
        LAST_TRI_SCORE
    } else {
        let scaler = 1.0 / (MAX_VERTEX_CACHE_SIZE - 3) as f32;
        let s = 1.0 - (cache_pos - 3) as f32 * scaler;
        s.max(0.0).powf(CACHE_DECAY_POWER)
    };
    let valence_boost = (active_tris as f32).powf(-VALENCE_BOOST_POWER);
    score += VALENCE_BOOST_SCALE * valence_boost;
    score
}

/// Measure a bounded delivery index stream without generating a new schedule.
pub fn delivery_cache(indices: &[u32], vertex_count: usize) -> Result<VertexCacheStats, String> {
    if !(1..=4_000_000).contains(&vertex_count)
        || !(3..=12_000_000).contains(&indices.len())
        || indices.len() % 3 != 0
        || indices.iter().any(|&i| i as usize >= vertex_count)
    {
        return Err("Invalid delivery draw buffer".into());
    }
    Ok(analyze_vertex_cache(indices, vertex_count, MAX_VERTEX_CACHE_SIZE))
}

/// Triangle order and cache measurements for one opaque indexed draw.
#[derive(Debug)]
pub struct DrawOrder {
    /// Index into the original triangle array for each output triangle.
    pub source_triangles: Vec<usize>,
    /// Original vertex indices in draw order. Vertex buffers stay unchanged.
    pub indices: Vec<u32>,
    pub before: VertexCacheStats,
    pub after: VertexCacheStats,
}

/// Schedule one triangle list. Split batches before calling and preserve the
/// original order for translucent or otherwise order-dependent rendering.
/// Equal or worse FIFO-32 results and excessive adjacency work on high-valence
/// meshes keep the original order. Use the permutation
/// to carry triangle data, even when two input triples have identical indices.
///
/// ```
/// use sculta_core::vertex_cache::schedule_triangles;
/// let draw = schedule_triangles(&[0, 1, 2, 0, 2, 3], 4).unwrap();
/// assert_eq!(draw.source_triangles, [0, 1]);
/// assert_eq!(draw.after.cache_misses, 4);
/// ```
pub fn schedule_triangles(indices: &[u32], vertex_count: usize) -> Result<DrawOrder, String> {
    if indices.len() % 3 != 0 || indices.len() > u32::MAX as usize {
        return Err("Expected complete triangles with a 32-bit index count".into());
    }
    // Compact sparse index domains before allocating any per-vertex tables.
    let mut ids = std::collections::HashMap::new();
    let mut dense = Vec::with_capacity(indices.len());
    for &index in indices {
        if index as usize >= vertex_count {
            return Err("Vertex index outside the draw buffer".into());
        }
        let next = ids.len() as u32;
        dense.push(*ids.entry(index).or_insert(next));
    }
    let count = ids.len();
    let measure = |stream: &[u32]| VertexCacheStats {
        vertex_count,
        ..analyze_vertex_cache(stream, count, MAX_VERTEX_CACHE_SIZE)
    };
    let before = measure(&dense);
    let unchanged = || DrawOrder {
        source_triangles: (0..indices.len() / 3).collect(),
        indices: indices.to_vec(),
        before,
        after: before,
    };
    if before.cache_misses == count {
        return Ok(unchanged());
    }
    let Some(order) = schedule(&dense, count) else {
        return Ok(unchanged());
    };
    let gather = |buffer: &[u32]| -> Vec<u32> {
        order
            .iter()
            .flat_map(|&t| buffer[3 * t..3 * t + 3].iter().copied())
            .collect()
    };
    let after = measure(&gather(&dense));
    if after.cache_misses >= before.cache_misses {
        return Ok(unchanged());
    }
    Ok(DrawOrder {
        indices: gather(indices),
        source_triangles: order,
        before,
        after,
    })
}

fn schedule(indices: &[u32], vertex_count: usize) -> Option<Vec<usize>> {
    // Bound the total adjacency scans, even for large fans and repeated triangles.
    let mut remaining = indices.len().saturating_mul(128);
    let tri_count = indices.len() / 3;
    let mut vert_valence = vec![0_u32; vertex_count];
    for &idx in indices {
        vert_valence[idx as usize] += 1;
    }

    // Build flat adjacency list: vertex -> incident triangles
    let mut vert_offsets = vec![0_usize; vertex_count + 1];
    for v in 0..vertex_count {
        vert_offsets[v + 1] = vert_offsets[v] + vert_valence[v] as usize;
    }
    let mut adj_tris = vec![0_usize; vert_offsets[vertex_count]];
    let mut cursor = vert_offsets[..vertex_count].to_vec();
    for t in 0..tri_count {
        for k in 0..3 {
            let v = indices[t * 3 + k] as usize;
            adj_tris[cursor[v]] = t;
            cursor[v] += 1;
        }
    }

    let mut cache_pos = vec![-1_i32; vertex_count];
    let mut active_tris = vert_valence;
    let mut vert_score = vec![0.0_f32; vertex_count];
    for v in 0..vertex_count {
        vert_score[v] = find_vertex_score(-1, active_tris[v]);
    }

    let mut tri_added = vec![false; tri_count];
    let mut cache: Vec<usize> = Vec::with_capacity(MAX_VERTEX_CACHE_SIZE + 3);
    let mut out = Vec::with_capacity(tri_count);
    let mut scan_cursor = 0usize;
    let mut best_tri: Option<usize> = None;

    for _ in 0..tri_count {
        // Start disconnected components in input order without rescanning the tail.
        let chosen = match best_tri {
            Some(t) if !tri_added[t] => t,
            _ => {
                while tri_added[scan_cursor] {
                    scan_cursor += 1;
                }
                scan_cursor
            }
        };

        tri_added[chosen] = true;
        let tv = [
            indices[chosen * 3] as usize,
            indices[chosen * 3 + 1] as usize,
            indices[chosen * 3 + 2] as usize,
        ];
        out.push(chosen);

        // Decrement active valence and move triangle vertices to the front of the LRU cache
        for &v in &tv {
            active_tris[v] -= 1;
            if let Some(pos) = cache.iter().position(|&c| c == v) {
                cache.remove(pos);
            }
            cache.insert(0, v);
        }

        // Collect all vertices in the updated cache (including up to 3 evicted tail entries)
        let mut evicted: [Option<usize>; 3] = [None; 3];
        let mut evict_count = 0usize;
        while cache.len() > MAX_VERTEX_CACHE_SIZE {
            if let Some(ev) = cache.pop() {
                cache_pos[ev] = -1;
                if evict_count < 3 {
                    evicted[evict_count] = Some(ev);
                    evict_count += 1;
                }
            }
        }
        for (pos, &v) in cache.iter().enumerate() {
            cache_pos[v] = pos as i32;
        }

        // Recompute scores for cached + evicted vertices and track best adjacent triangle
        let mut next_best: Option<usize> = None;
        let mut next_best_score = f32::NEG_INFINITY;

        for v in cache.iter().copied().chain(evicted.into_iter().flatten()) {
            vert_score[v] = find_vertex_score(cache_pos[v], active_tris[v]);
        }
        for &v in &cache {
            let adjacent = &adj_tris[vert_offsets[v]..vert_offsets[v + 1]];
            remaining = remaining.checked_sub(adjacent.len())?;
            for &t in adjacent {
                if tri_added[t] {
                    continue;
                }
                let score: f32 = indices[t * 3..t * 3 + 3]
                    .iter()
                    .map(|&i| vert_score[i as usize])
                    .sum();
                if score > next_best_score {
                    next_best_score = score;
                    next_best = Some(t);
                }
            }
        }
        best_tri = next_best;
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_quads_keep_triangle_identity() {
        let mut input = Vec::new();
        for row in [[0, 1, 2], [0, 2, 3]] {
            for quad in 0..12 {
                input.extend(row.map(|v| v + quad * 4));
            }
        }
        input.extend([0, 1, 2]);
        let result = schedule_triangles(&input, 48).unwrap();
        assert!(result.after.cache_misses < result.before.cache_misses);
        let mut ids = result.source_triangles.clone();
        ids.sort_unstable();
        assert_eq!(ids, (0..25).collect::<Vec<_>>());
        for (tri, id) in result.indices.chunks_exact(3).zip(result.source_triangles) {
            assert_eq!(tri, &input[id * 3..id * 3 + 3]);
        }
        assert!(schedule_triangles(&input, 47).is_err());
    }
}
