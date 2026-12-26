//! Fixed decimal reporting for binary64 measurements.
//! SPDX-License-Identifier: GPL-3.0-or-later

/// How to break an exact tie between decimal neighbours.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecimalTie {
    Even,
    Away,
}

/// Round a finite binary64 value without multiplying it by an approximate
/// decimal scale. Both modes retain the sign of a negative zero.
pub fn decimal_value(value: f64, places: usize, tie: DecimalTie) -> Option<f64> {
    if !value.is_finite() || places > 16 {
        return None;
    }
    let mut fixed = format!("{value:.places$}");
    if tie == DecimalTie::Away && lower_even_half(value, places) {
        // Standard fixed formatting chose the lower even magnitude. Its
        // final digit is even, so incrementing it cannot propagate a carry.
        let digit = fixed.pop()?.to_digit(10)?;
        fixed.push(char::from_digit(digit + 1, 10)?);
    }
    fixed.parse().ok()
}

fn lower_even_half(value: f64, places: usize) -> bool {
    let bits = value.abs().to_bits();
    let exponent = (bits >> 52) as i32;
    if exponent == 0 {
        // Zero and subnormals lie below half a tick at supported precisions.
        return false;
    }
    let significand = (bits & ((1_u64 << 52) - 1)) | (1_u64 << 52);
    let shift = significand.trailing_zeros();
    // Reduce to odd * 2^e. Scaling by 10^p gives an exact half iff e+p=-1.
    // 5^p is 1 modulo 4, so the low two odd bits determine the even side.
    exponent - 1023 - 52 + shift as i32 + places as i32 == -1
        && (significand >> shift) & 3 == 1
}
