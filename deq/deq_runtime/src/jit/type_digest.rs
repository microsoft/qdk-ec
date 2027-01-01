//! Identity of a gadget type, independent of where it was compiled.

use super::sampler::mix;
use super::{JitGadgetType, JitPortType};
use crate::bin::GadgetType;
use hashbrown::HashMap;
use prost::Message;

/// Combine `value` with the digest `state` of what precedes it.
pub(crate) fn extend(state: u64, value: u64) -> u64 {
    mix(mix(state) ^ value)
}

/// Combine `message` with the digest `state` of what precedes it.
pub(crate) fn extend_with_message(state: u64, message: &impl Message) -> u64 {
    let bytes = message.encode_to_vec();
    let (words, rest) = bytes.as_chunks::<8>();
    let mut last = [0; 8];
    last[..rest.len()].copy_from_slice(rest);
    let words = words.iter().chain([&last]).map(|word| u64::from_le_bytes(*word));
    words.fold(extend(state, bytes.len() as u64), extend)
}

/// The digests of `port_types`, by their number.
pub(crate) fn port_digests<'a>(port_types: impl IntoIterator<Item = &'a JitPortType>) -> HashMap<u64, u64> {
    let digest = |port_type: &JitPortType| {
        let mut port_type = port_type.clone();
        let base = port_type.base.get_or_insert_default();
        let ptype = std::mem::take(&mut base.ptype);
        (base.description, base.mesh, base.positions, base.metadata) = Default::default();
        base.observables.fill_with(Default::default);
        port_type.stabilizers.fill_with(Default::default);
        (ptype, extend_with_message(0, &port_type))
    };
    port_types.into_iter().map(digest).collect()
}

/// A digest of everything that defines the gadget type, with its checks, its noise and the types of its ports.
///
/// Annotations do not count, because some of them name source files. Neither do the numbers of types, which depend
/// on the other types of the library.
pub(crate) fn digest(gadget_type: &JitGadgetType, port_digests: &HashMap<u64, u64>) -> u64 {
    let mut gadget_type = gadget_type.clone();
    if let Some(base) = &mut gadget_type.base {
        strip(base, port_digests);
    }
    for check in gadget_type
        .finished_checks
        .iter_mut()
        .chain(&mut gadget_type.unfinished_checks)
    {
        if let Some(base) = &mut check.base {
            (base.tag, base.relative, base.color, base.metadata) = Default::default();
        }
    }
    for base in gadget_type.errors.iter_mut().filter_map(|error| error.base.as_mut()) {
        (base.tag, base.relative, base.color, base.metadata) = Default::default();
    }
    extend_with_message(0, &gadget_type)
}

fn strip(base: &mut GadgetType, port_digests: &HashMap<u64, u64>) {
    (base.gtype, base.digest) = (0, None);
    (base.description, base.mesh, base.realization, base.metadata) = Default::default();
    for measurement in &mut base.measurements {
        *measurement = Default::default();
    }
    for port in base.inputs.iter_mut().chain(&mut base.outputs) {
        (port.tag, port.relative, port.metadata) = Default::default();
        port.ptype = port_digests.get(&port.ptype).copied().unwrap_or_default();
    }
    for readout in &mut base.readouts {
        (readout.tag, readout.relative, readout.metadata) = Default::default();
    }
    if let Some(model) = &mut base.loss_model {
        model.metadata = None;
        model.losses.iter_mut().for_each(|loss| loss.metadata = None);
        model.input_losses.iter_mut().for_each(|loss| loss.metadata = None);
    }
}

/// The gadget type without its checks and its noise, with its digest.
pub(crate) fn with_digest(gadget_type: &JitGadgetType, port_digests: &HashMap<u64, u64>) -> Option<GadgetType> {
    let base = gadget_type.base.clone()?;
    Some(GadgetType {
        digest: Some(digest(gadget_type, port_digests)),
        ..base
    })
}

#[cfg(test)]
#[path = "../../tests/unit/type_digest_test.rs"]
mod tests;
