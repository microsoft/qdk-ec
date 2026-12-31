//! Resolved model objects — cross-references followed.
//!
//! Loading a qodec produces these: a [`Layer`] pairs an instruction set with the gadgets
//! that lower it, and a resolved gadget holds the actual [`Code`] and
//! [`Instruction`] values its raw form referenced by name or path. Shared
//! artifacts are held behind `Arc`, so slicing a qodec is cheap.

use crate::Code;
use crate::Instruction;
use crate::InstructionSet;
use crate::ParityEquation;
use crate::ResolveError;
use std::collections::BTreeMap;
use std::sync::Arc;

/// A layer in a `Qodec`'s lowering chain: an instruction set together with the gadget
/// set that lowers it to the next (more concrete) layer below it.
///
/// `gadgets` are keyed by the source instruction's mnemonic; each gadget
/// realizes that instruction in the instruction set of the layer below. The most
/// concrete (bottom) layer has no layer beneath it and therefore carries
/// an empty `gadgets` map.
#[derive(Debug, Clone)]
pub struct Layer {
    /// The instructions available at this layer, shared with every gadget that
    /// implements one of them.
    pub instruction_set: Arc<InstructionSet>,
    /// Code bindings keyed by this layer's block type, not code name.
    /// Every gadget operand needs a binding. Unused block types may omit one.
    pub codes: BTreeMap<String, Arc<Code>>,
    /// The gadgets lowering this layer's instructions, keyed by the mnemonic
    /// each one implements. Empty on the bottom layer.
    pub gadgets: BTreeMap<String, Gadget>,
}

impl Layer {
    pub(crate) fn code_bindings(&self) -> impl Iterator<Item = (&String, &Arc<Code>)> {
        self.codes
            .iter()
            .filter(|(name, _)| self.instruction_set.declares_block(name))
    }
}

impl PartialEq for Layer {
    fn eq(&self, other: &Self) -> bool {
        self.instruction_set == other.instruction_set
            && self.gadgets == other.gadgets
            && self.code_bindings().eq(other.code_bindings())
    }
}

/// An input or output wire of a circuit.
///
/// A wire can carry a multi-qubit block. Its block type is explicit even when
/// the declaration omits it and the circuit's instruction set supplies it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wire {
    /// Circuit operand label, unique among inputs or among outputs.
    pub label: String,
    /// Name of the block type in the circuit's instruction set.
    pub block: String,
}

/// Circuit source, the instruction set it calls into, and its ordered input and output wires.
///
/// [`std::fmt::Display`] emits a layer-relative YAML snippet with verbatim source,
/// an explicit effective format, and any declared `in`/`out` wires. It does not
/// parse or validate the circuit and omits the parent-owned instruction-set reference.
#[derive(Debug, Clone, PartialEq)]
pub struct Circuit {
    /// The target instruction set the circuit source calls into.
    pub instruction_set: Arc<InstructionSet>,
    /// Circuit source text. Loading replaces source-file paths with their contents.
    pub source: String,
    /// Source format, such as `stim` or `openqasm`. If absent, methods infer it
    /// from the source text.
    pub format: Option<String>,
    /// Input wires in the order consumed by the input operand codes.
    pub inputs: Vec<Wire>,
    /// Output wires in the order consumed by the output operand codes.
    pub outputs: Vec<Wire>,
}

impl Circuit {
    /// The format the source is actually read as: the declared `format:` tag
    /// when there is one, otherwise the one inferred from the source itself.
    #[must_use]
    pub fn effective_format(&self) -> &str {
        self.format
            .as_deref()
            .unwrap_or_else(|| crate::ParserRegistry::infer_format(&self.source))
    }

    /// The calls this circuit's source makes, in program order.
    ///
    /// The source is parsed and checked against the target instruction set on each call, so
    /// a circuit in a format qodec has no parser for fails here rather than at load.
    ///
    /// # Errors
    ///
    /// Returns a description when the source cannot be parsed in its format,
    /// or a call names an instruction outside the target instruction set.
    pub fn calls(&self) -> Result<Vec<crate::InstructionCall>, String> {
        crate::ParserRegistry::calls(self.effective_format(), &self.source, &self.instruction_set)
    }

    /// Interpret this source with an explicit parser without changing registration.
    ///
    /// # Errors
    ///
    /// Returns the parser error or an error for calls outside the target instruction set.
    pub fn calls_with(
        &self,
        parser: impl FnOnce(&str, &InstructionSet) -> Result<Vec<crate::InstructionCall>, String>,
    ) -> Result<Vec<crate::InstructionCall>, String> {
        let calls = parser(&self.source, &self.instruction_set)?;
        crate::require_declared_mnemonics(&calls, &self.instruction_set).map_err(|error| error.to_string())?;
        Ok(calls)
    }

    /// Distinct block labels the calls name, in first-appearance order.
    ///
    /// Multi-qubit blocks are not expanded into individual qubits.
    ///
    /// # Errors
    ///
    /// As [`Circuit::calls`].
    pub fn blocks(&self) -> Result<Vec<String>, String> {
        Ok(crate::circuit_blocks(&self.calls()?))
    }

    /// Derive block labels using an explicit parser without registering it.
    ///
    /// # Errors
    ///
    /// As [`Circuit::calls_with`].
    pub fn blocks_with(
        &self,
        parser: impl FnOnce(&str, &InstructionSet) -> Result<Vec<crate::InstructionCall>, String>,
    ) -> Result<Vec<String>, String> {
        Ok(crate::circuit_blocks(&self.calls_with(parser)?))
    }

    /// One entry per measurement-record bit, in record order.
    ///
    /// The index is the `i` of a `circuit.readouts[i]` reference.
    ///
    /// # Errors
    ///
    /// As [`Circuit::calls`], plus conditional observations without a fixed record size.
    pub fn readouts(&self) -> Result<Vec<crate::CircuitReadout>, String> {
        crate::circuit_readouts(&self.calls()?, &self.instruction_set)
    }

    /// Derive the readout record using an explicit parser without registering it.
    ///
    /// # Errors
    ///
    /// As [`Circuit::calls_with`], plus conditional observations without a fixed record size.
    pub fn readouts_with(
        &self,
        parser: impl FnOnce(&str, &InstructionSet) -> Result<Vec<crate::InstructionCall>, String>,
    ) -> Result<Vec<crate::CircuitReadout>, String> {
        crate::circuit_readouts(&self.calls_with(parser)?, &self.instruction_set)
    }
}

/// An instruction implementation with resolved codes and instruction sets.
///
/// Parity equations retain parsed [`crate::Reference`] expressions and their
/// original spelling. Empty checks or readouts do not assert any missing relations
/// or imply that stabilizer signs pass through the circuit unchanged.
///
/// [`std::fmt::Display`] emits a layer-relative YAML snippet, not a bundle.
/// It includes the circuit and declared equations without validation. The parent
/// supplies instruction-set references and code bindings.
#[derive(Debug, Clone, PartialEq)]
pub struct Gadget {
    /// The instruction this gadget realizes, resolved from the layer above.
    pub implements: Instruction,
    /// Circuit source, target instruction set, format, and ordered wire bindings.
    pub circuit: Circuit,
    /// Input operand codes, aligned positionally with `implements.inputs`.
    pub inputs: Vec<Arc<Code>>,
    /// Output operand codes, aligned positionally with `implements.outputs`.
    pub outputs: Vec<Arc<Code>>,
    /// Bindings from implemented-instruction parameter names to the source
    /// parameters they forward into (plain source parameter names, with the
    /// on-disk `circuit.source.` prefix stripped).
    pub parameter_bindings: BTreeMap<String, String>,
    /// Deterministic syndrome bits, as property-path parity equations.
    pub checks: Vec<ParityEquation>,
    /// Terminal readouts the gadget exposes, as one positional list in
    /// declaration order: the implemented instruction's `observe` outcomes
    /// first (the observables), then its `flags:` flags (each a single
    /// parity). Each carries its own position and whether it is a flag.
    pub readouts: Vec<crate::Readout>,
    /// Sparse additional output logical-sign corrections, keyed by a parsed
    /// reference. Missing entries and
    /// empty equations apply no correction; incoming frame transport is unchanged.
    /// Values may use circuit readouts, literal bits, and readout aliases
    /// resolving only to those terms, never input or output encoding signs.
    pub frames: BTreeMap<crate::Reference, ParityEquation>,
    /// Annotations preserved without interpretation; see [`crate::Metadata`].
    pub metadata: crate::Metadata,
}

impl Gadget {
    /// The ordered circuit wires carrying each input code, in operand order.
    /// This does not parse the circuit or infer missing wires.
    ///
    /// # Errors
    /// Fails if the input codes are unbound or the wires cannot be partitioned
    /// into whole blocks matching the width of each code.
    pub fn input_supports(&self) -> Result<Vec<&[Wire]>, String> {
        crate::wires::partition(
            "input",
            self.implements.inputs.len(),
            self.inputs.iter().map(|code| code.physical_qubit_count()),
            &self.circuit.inputs,
            &self.circuit.instruction_set.blocks,
        )
    }

    /// The ordered circuit wires carrying each output code, in operand order.
    /// This does not parse the circuit or infer missing wires.
    ///
    /// # Errors
    /// Fails if the output codes are unbound or the wires cannot be partitioned
    /// into whole blocks matching the width of each code.
    pub fn output_supports(&self) -> Result<Vec<&[Wire]>, String> {
        crate::wires::partition(
            "output",
            self.implements.outputs.len(),
            self.outputs.iter().map(|code| code.physical_qubit_count()),
            &self.circuit.outputs,
            &self.circuit.instruction_set.blocks,
        )
    }
}

impl InstructionSet {
    pub(crate) fn declares_block(&self, name: &str) -> bool {
        self.blocks.iter().any(|block| block.name == name)
    }

    /// Look up the [`Instruction`] a mnemonic names, such as a gadget's
    /// `implements`.
    ///
    /// Returns a copy of the declaration, not a model-path node. A gadget's
    /// circuit and codes are assembled by the caller.
    ///
    /// # Errors
    ///
    /// Returns [`ResolveError`] when this instruction set does not declare `mnemonic`.
    pub fn instruction(&self, mnemonic: &str) -> Result<Instruction, ResolveError> {
        self.instructions
            .iter()
            .find(|instr| instr.mnemonic == mnemonic)
            .cloned()
            .ok_or_else(|| ResolveError::InstructionNotFound {
                mnemonic: mnemonic.to_owned(),
                instruction_set: self.name.clone(),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::ResolveError;
    use crate::Instruction;
    use crate::InstructionSet;

    fn instruction_set() -> InstructionSet {
        InstructionSet {
            name: "probe".to_owned(),
            description: String::new(),
            blocks: Vec::new(),
            instructions: vec![Instruction {
                mnemonic: "idle".to_owned(),
                map: false,
                description: String::new(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                flags: Vec::new(),
                parameters: Vec::new(),
                action: Vec::new(),
                metadata: crate::Metadata::default(),
            }],
            metadata: crate::Metadata::default(),
        }
    }

    #[test]
    fn a_declared_mnemonic_resolves() {
        let instruction = instruction_set().instruction("idle").expect("idle is declared");
        assert_eq!(instruction.mnemonic, "idle");
    }

    #[test]
    fn circuit_equality_is_order_sensitive_on_wires() {
        let mut isa = instruction_set();
        isa.blocks.push(crate::Block {
            name: "qubit".to_owned(),
            encodes: 1,
        });
        let isa = std::sync::Arc::new(isa);
        let first = super::Circuit {
            instruction_set: isa.clone(),
            source: String::new(),
            format: Some("stim".to_owned()),
            inputs: ["0", "1"]
                .into_iter()
                .map(|label| super::Wire {
                    label: label.to_owned(),
                    block: "qubit".to_owned(),
                })
                .collect(),
            outputs: Vec::new(),
        };
        let mut reordered = first.clone();
        reordered.inputs.reverse();
        assert_ne!(first, reordered);
        first.validate_wires().expect("declared block type");
    }

    #[test]
    fn an_undeclared_mnemonic_names_the_mnemonic_and_instruction_set() {
        let error = instruction_set()
            .instruction("absent")
            .expect_err("absent is not declared");
        let ResolveError::InstructionNotFound {
            mnemonic,
            instruction_set,
        } = error;
        assert_eq!(mnemonic, "absent");
        assert_eq!(instruction_set, "probe");
    }
}
