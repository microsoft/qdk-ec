//! Infer sequential wire layouts and group declared wires by operand.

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

/// Each operand must consume whole wires, even when the total width matches.
pub(crate) fn partition<'a>(
    side: &str,
    operands: usize,
    widths: impl ExactSizeIterator<Item = usize>,
    wires: &'a [Wire],
    blocks: &[Block],
) -> Result<Vec<&'a [Wire]>, String> {
    if widths.len() != operands {
        return Err(format!("{} {side} codes for {operands} operands", widths.len()));
    }
    let mut supports = Vec::with_capacity(operands);
    let mut next = 0;
    for (index, mut remaining) in widths.enumerate() {
        let start = next;
        while remaining > 0 {
            let wire = wires
                .get(next)
                .ok_or_else(|| format!("not enough circuit {side} wires for operand {index}"))?;
            let block = blocks.iter().find(|block| block.name == wire.block).ok_or_else(|| {
                format!(
                    "circuit {side} wire '{}' uses undeclared block type '{}'",
                    wire.label, wire.block
                )
            })?;
            let width = block.encodes;
            if width == 0 || width > remaining {
                return Err(format!(
                    "circuit {side} wire '{}' has width {width}, but operand {index} has remaining width {remaining}",
                    wire.label
                ));
            }
            remaining -= width;
            next += 1;
        }
        supports.push(&wires[start..next]);
    }
    if let Some(extra) = wires.get(next) {
        return Err(format!("unused circuit {side} wire '{}'", extra.label));
    }
    Ok(supports)
}
