//! Sequential wire layouts for loading, saving, and Python authoring.

use super::{Block, Wire};
use std::collections::TryReserveError;

pub(crate) enum WidthError {
    ZeroBlockWidth,
    PartialBlock { operand: usize, width: usize },
    Overflow,
}

/// A block cannot straddle two operands, even if their combined width fits.
pub(crate) fn count(block: &Block, widths: impl Iterator<Item = usize>) -> Result<usize, WidthError> {
    if block.encodes == 0 {
        return Err(WidthError::ZeroBlockWidth);
    }
    let mut count = 0usize;
    for (operand, width) in widths.enumerate() {
        if !width.is_multiple_of(block.encodes) {
            return Err(WidthError::PartialBlock { operand, width });
        }
        count = count.checked_add(width / block.encodes).ok_or(WidthError::Overflow)?;
    }
    Ok(count)
}

pub(crate) fn sequential(block: &Block, count: usize) -> Result<Vec<Wire>, TryReserveError> {
    let mut wires = Vec::new();
    wires.try_reserve(count)?;
    wires.extend((0..count).map(|index| Wire {
        label: index.to_string(),
        block: block.name.clone(),
    }));
    Ok(wires)
}
