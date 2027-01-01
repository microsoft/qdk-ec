//! Sample gadgets on ports that the caller keeps, for the threads of [`crate::live`].

use super::session::Applied;
use super::word_plan::Assumed;
use super::{Call, PortState, Result, SamplerLibrary, Scratch, gadget_seed, invalid};
use crate::jit::JitLibrary;

/// A patch: the state of an output port that no gadget has taken yet.
#[derive(Debug)]
pub struct Patch(PortState);

/// Buffers that a thread reuses.
#[derive(Default)]
pub(crate) struct Buffers(Scratch);

/// Compiled gadget types, and a seed. It does not change as gadgets are sampled.
pub(crate) struct PortSampler {
    library: SamplerLibrary,
    seed: u64,
}

impl Patch {
    /// The true values of its stabilizers, then for each of its observables whether errors have flipped it. There are 64 per word,
    /// with the first in the least significant bit, and no gap between the two.
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.0.bits
    }
}

impl PortSampler {
    pub(crate) fn new(library: &JitLibrary, seed: u64) -> Result<Self> {
        let library = SamplerLibrary::new(&library.gadget_types, &library.port_types)?;
        Ok(Self { library, seed })
    }

    /// Sample a gadget of type `gtype` at `position` in the program, which selects its random numbers, and add its output ports
    /// to `outputs`. `readouts` has assumed values as for [`super::session::JitSamplerSession::apply_assuming`], or none.
    pub(crate) fn sample<'a>(
        &self,
        gtype: u64,
        position: u64,
        inputs: &[Patch],
        readouts: &[Option<bool>],
        outputs: &mut Vec<Patch>,
        buffers: &'a mut Buffers,
    ) -> Result<Applied<'a>> {
        let Some(plan) = self.library.types.get(&gtype) else {
            return invalid(format!("unknown gadget type {gtype}"));
        };
        let gid = position + 1;
        let call = Call {
            seed: gadget_seed(self.seed, position),
            ..Call::default()
        };
        let assumed = Assumed::given(readouts);
        let sampled = plan
            .sample(&call, inputs.iter().map(|patch| &patch.0), &assumed, &mut buffers.0)
            .or_else(|error| invalid(format!("gid {gid} ({}): {error}", plan.name)))?;
        outputs.extend(buffers.0.outputs.drain(..).map(Patch));
        Ok(plan.applied(gid, &sampled, &buffers.0))
    }
}
