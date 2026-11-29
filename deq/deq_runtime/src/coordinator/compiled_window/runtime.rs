use crate::misc::bit_vector;
use crate::util::BitVector;
use std::sync::atomic::{AtomicU8, Ordering};

pub(super) struct Syndrome {
    pub bits: Vec<u8>,
    pub count: u64,
}

#[derive(Default)]
pub(super) struct Correction {
    pub residual: u128,
    pub readouts: u128,
    pub flips: Vec<(usize, usize)>,
    pub count: u64,
    pub weight: f64,
    pub required_input: usize,
}

pub(super) struct Frame {
    pub residual: u128,
    pub readouts: u128,
    pub required_input: usize,
    /// When the frame was published.
    #[cfg(feature = "cli")]
    pub ready: std::time::Instant,
}

/// The first `count` bits of a frame's packed `readouts` as a bit vector.
pub(super) fn readout_bits(count: usize, readouts: u128) -> BitVector {
    let mut bits = BitVector {
        size: u64::try_from(count).unwrap(),
        data: vec![0; count.div_ceil(8)],
    };
    for bit in 0..count {
        bit_vector::set_bit(&mut bits, u64::try_from(bit).unwrap(), readouts & (1_u128 << bit) != 0);
    }
    bits
}

pub(super) fn diagnostics_enabled() -> bool {
    #[cfg(feature = "cli")]
    return crate::misc::fastrace::system_diagnostics_enabled();
    #[cfg(not(feature = "cli"))]
    false
}

/// Store MSB-first `outcomes` into `raw` from bit `start` on.
///
/// Bits from `start` on must still be zero; earlier bits sharing its byte are kept.
pub(super) fn publish_bits(raw: &[AtomicU8], start: usize, outcomes: &BitVector) {
    let length = usize::try_from(outcomes.size).unwrap();
    if length == 0 {
        return;
    }
    let source = &outcomes.data[..length.div_ceil(8)];
    let last = source.len() - 1;
    let tail = if length.is_multiple_of(8) {
        source[last]
    } else {
        source[last] & (u8::MAX << (8 - length % 8))
    };
    let target = &raw[start / 8..];
    let shift = start % 8;
    if shift == 0 {
        for (byte, &value) in target.iter().zip(&source[..last]) {
            byte.store(value, Ordering::Relaxed);
        }
        target[last].store(tail, Ordering::Relaxed);
        return;
    }
    let head = if last == 0 { tail } else { source[0] };
    target[0].fetch_or(head >> shift, Ordering::Relaxed);
    if last > 0 {
        for (byte, pair) in target[1..last].iter().zip(source[..last].windows(2)) {
            byte.store((pair[0] << (8 - shift)) | (pair[1] >> shift), Ordering::Relaxed);
        }
        target[last].store((source[last - 1] << (8 - shift)) | (tail >> shift), Ordering::Relaxed);
    }
    if (start + length).div_ceil(8) - start / 8 > source.len() {
        target[source.len()].store(tail << (8 - shift), Ordering::Relaxed);
    }
}
