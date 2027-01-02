// SPDX-License-Identifier: GPL-2.0-or-later
//! Sculta profile settings for boundary-only partitions.

pub fn studio_cap_indices(points: &[[f64; 2]]) -> Result<Vec<Vec<usize>>, String> {
    crate::boundary::planar_cells(points, cap_metric())
}

pub(crate) fn cap_metric() -> crate::boundary::CellMetric {
    crate::boundary::CellMetric {
        minimum_angle: 10.,
        mean_weight: 2.,
        worst_quad_weight: 6.,
        parallel_weight: 1.5,
        aspect_weight: 0.5,
        relative_turn: 1e-6,
    }
}
