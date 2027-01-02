//! Parsed circuit sources and concrete instruction calls.
//!
//! Parsers produce [`InstructionCall`] values. [`require_declared_mnemonics`]
//! checks them against the target instruction set without changing them.

use std::collections::{BTreeMap, BTreeSet};

/// A concrete invocation of an instruction set instruction.
///
/// Binds an [`Instruction`](crate::Instruction)'s operands to blocks and its
/// parameters to values. [`Self::select`] can request postselection on flags.
#[derive(Debug, Clone, PartialEq)]
pub struct InstructionCall {
    /// The instruction invoked, by mnemonic.
    pub mnemonic: String,
    /// Circuit block labels bound to the instruction's positional operands.
    pub operands: Vec<Operand>,
    /// Map from parameter names to argument values; contains only supplied bindings.
    pub arguments: BTreeMap<String, Argument>,
    /// Requested postselection on this call's flags, matching any listed choice.
    /// Keys are the called instruction's declared flag names. An empty list
    /// imposes no selection constraint.
    pub select: Vec<SelectChoice>,
}

/// A sparse map from declared flag names to expected bits (`0` or `1`).
///
/// It matches when all its constraints hold; omitted flags are unconstrained.
pub type SelectPattern = BTreeMap<String, u8>;

/// One alternative in [`InstructionCall::select`].
///
/// [`crate::Circuit::readouts`] checks the shape and flag names against the
/// called instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectChoice {
    /// One pattern over an unmapped call's flags.
    Pattern(SelectPattern),
    /// One pattern per stripe of a mapped call, in stripe order. It matches
    /// when every stripe's flags match its pattern.
    PerStripe(Vec<SelectPattern>),
}

/// A positional call operand, either one block or one group of labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand {
    /// One block in a flat call.
    Block(BlockLabel),
    /// One list of blocks in a mapped call, one label per stripe.
    Group(Vec<BlockLabel>),
}

/// One circuit block identifier, preserving its spelling in a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockLabel {
    /// A numeric block label, not a position in the list of circuit blocks.
    Index(usize),
    /// A text block label.
    Name(String),
}

impl BlockLabel {
    /// The numeric index as decimal text, or the name unchanged.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Index(index) => index.to_string(),
            Self::Name(name) => name.clone(),
        }
    }
}

impl Operand {
    fn labels(&self) -> &[BlockLabel] {
        match self {
            Self::Block(label) => std::slice::from_ref(label),
            Self::Group(group) => group,
        }
    }
}

impl From<usize> for Operand {
    fn from(index: usize) -> Self {
        Self::Block(BlockLabel::Index(index))
    }
}

impl From<String> for Operand {
    fn from(name: String) -> Self {
        Self::Block(BlockLabel::Name(name))
    }
}

impl InstructionCall {
    /// Return the block labels for each application of the action, in order.
    /// A stripe contains the labels at the same position in each operand group.
    /// An unmapped call has one stripe containing its flat operands. Indices
    /// in the action start at zero in each stripe. Parameters belong to the
    /// call; each application raises its own flags.
    ///
    /// # Errors
    ///
    /// Rejects unknown instructions, invalid map declarations, and incompatible
    /// operand group shapes. Selection and block-reuse validation is performed
    /// when deriving circuit readouts. Unmapped calls retain their flat order.
    pub fn stripes(&self, isa: &crate::InstructionSet) -> Result<Vec<Vec<&BlockLabel>>, String> {
        let instruction = declaration_of(isa, &self.mnemonic).map_err(|error| error.to_string())?;
        let stripe_count = self.stripe_count(instruction, isa)?;
        Ok((0..stripe_count)
            .map(|stripe| self.operands.iter().map(|operand| &operand.labels()[stripe]).collect())
            .collect())
    }

    fn stripe_count(&self, instruction: &crate::Instruction, isa: &crate::InstructionSet) -> Result<usize, String> {
        if !instruction.map {
            if self.operands.iter().any(|op| matches!(op, Operand::Group(_))) {
                return Err(format!("call '{}': operand groups require map: true", self.mnemonic));
            }
            return Ok(1);
        }
        isa.validate_map(instruction)?;
        let arity = instruction.inputs.len().max(instruction.outputs.len());
        if self.operands.len() != arity {
            return Err(format!(
                "call '{}': expected {arity} operand groups, got {}",
                self.mnemonic,
                self.operands.len()
            ));
        }
        if let Some(i) = self.operands.iter().position(|op| matches!(op, Operand::Block(_))) {
            return Err(format!("call '{}': operand {i} must be a group", self.mnemonic));
        }
        let stripes = self.operands[0].labels().len();
        if self.operands.iter().any(|op| op.labels().len() != stripes) {
            return Err(format!(
                "call '{}': mapped groups must have equal lengths",
                self.mnemonic
            ));
        }
        Ok(stripes)
    }

    fn validate_call_constraints(&self, instruction: &crate::Instruction, stripes: usize) -> Result<(), String> {
        if instruction.map {
            self.check_mapped_labels(instruction, stripes)?;
        }
        for (i, choice) in self.select.iter().enumerate() {
            let patterns = match choice {
                SelectChoice::Pattern(pattern) if !instruction.map => std::slice::from_ref(pattern),
                SelectChoice::Pattern(_) => {
                    return Err(format!(
                        "call '{}': select entry {i} must list one pattern per stripe",
                        self.mnemonic
                    ));
                }
                SelectChoice::PerStripe(_) if !instruction.map => {
                    return Err(format!(
                        "call '{}': per-stripe select lists require map: true",
                        self.mnemonic
                    ));
                }
                SelectChoice::PerStripe(patterns) if patterns.len() != stripes => {
                    return Err(format!(
                        "call '{}': select entry {i}: expected {stripes} stripe patterns, got {}",
                        self.mnemonic,
                        patterns.len()
                    ));
                }
                SelectChoice::PerStripe(patterns) => patterns,
            };
            for name in patterns.iter().flat_map(SelectPattern::keys) {
                if !instruction.flags.contains(name) {
                    return Err(format!(
                        "call '{}': select entry {i}: unknown flag '{name}'",
                        self.mnemonic
                    ));
                }
            }
        }
        Ok(())
    }

    fn check_mapped_labels(&self, instruction: &crate::Instruction, stripes: usize) -> Result<(), String> {
        let mut seen = BTreeMap::new();
        for stripe in 0..stripes {
            for (position, operand) in self.operands.iter().enumerate() {
                let retained = instruction
                    .inputs
                    .get(position)
                    .filter(|input| Some(*input) == instruction.outputs.get(position));
                let label = &operand.labels()[stripe];
                if let Some((previous_stripe, previous_retained_type)) = seen.insert(label.label(), (stripe, retained))
                {
                    let can_reuse =
                        stripe != previous_stripe && retained.is_some() && previous_retained_type == retained;
                    if !can_reuse {
                        return Err(format!(
                            "call '{}': block '{}' cannot be reused at stripe {stripe}, operand {position}",
                            self.mnemonic,
                            label.label()
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// A value supplied by a call: an argument for one of the instruction's declared
/// [`crate::Parameter`]s, or a positional operand.
///
/// [`Self::Qubit`] and [`Self::QubitList`] carry circuit-qubit identifiers and so
/// appear only in the operand role; no [`crate::ParameterKind`] names them.
#[derive(Debug, Clone, PartialEq)]
pub enum Argument {
    /// One circuit-qubit identifier.
    Qubit(usize),
    /// A list of circuit-qubit identifiers.
    QubitList(Vec<usize>),
    /// An integer literal.
    Integer(i64),
    /// A real literal.
    Number(f64),
    /// A boolean literal.
    Boolean(bool),
    /// A block label carried as text, or a string-valued argument.
    Text(String),
    /// A list of string literals.
    StringList(Vec<String>),
    /// A zero-based index into the circuit's readout record, written
    /// `circuit.readouts[i]` in inline YAML. Binds a prior call's readout to a
    /// `bit` parameter. The record includes both outcomes and flags and is
    /// cumulative across calls.
    Readout(usize),
}

impl Argument {
    /// Interpret a string as a circuit-readout reference or unchanged text.
    ///
    /// `circuit.readouts[i]` denotes one non-negative index. A slice selecting
    /// exactly one position denotes that same index. Other strings remain text.
    /// Record bounds are not checked.
    ///
    /// ```
    /// use qodec::Argument;
    /// assert_eq!(Argument::parse_text("circuit.readouts[3]")?, Argument::Readout(3));
    /// assert_eq!(Argument::parse_text("circuit.readouts[3:4]")?, Argument::Readout(3));
    /// assert_eq!(Argument::parse_text("label")?, Argument::Text("label".into()));
    /// # Ok::<(), String>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects malformed `circuit.readouts[...]` references and gadget-local
    /// `readouts[...]` references, which use a different index space.
    pub fn parse_text(text: &str) -> Result<Self, String> {
        if !text.starts_with("circuit.readouts[") {
            if text.starts_with("readouts[") {
                return Err(format!(
                    "argument {text:?} names the gadget's own readout space; \
                     to thread a record bit use `circuit.{text}`"
                ));
            }
            return Ok(Self::Text(text.to_owned()));
        }
        let reference =
            crate::Reference::parse(text).map_err(|error| format!("malformed readout reference {text:?}: {error}"))?;
        let [
            crate::ReferenceSegment::Field(circuit),
            crate::ReferenceSegment::Field(readouts),
            selector,
        ] = reference.segments()
        else {
            return Err(format!(
                "malformed readout reference {text:?}: expected `circuit.readouts[<i>]`"
            ));
        };
        if circuit != "circuit" || readouts != "readouts" {
            return Err(format!(
                "malformed readout reference {text:?}: expected `circuit.readouts[<i>]`"
            ));
        }
        let mut selected = crate::node::path::indices(selector);
        match (selected.next(), selected.next()) {
            (Some(index), None) => Ok(Self::Readout(index)),
            _ => Err(format!("readout reference {text:?} must select exactly one position")),
        }
    }
}

/// A call naming an instruction the target instruction set does not declare.
#[derive(Debug, PartialEq, Eq, derive_more::Display, derive_more::Error)]
#[display("call to unknown instruction {mnemonic:?} in instruction set {instruction_set:?}")]
pub struct UndeclaredMnemonic {
    pub mnemonic: String,
    pub instruction_set: String,
}

/// Check that every call names an instruction the target set declares.
///
/// Leaves the calls untouched: operands, arguments and selection
/// patterns are not inspected.
///
/// # Errors
///
/// Returns [`UndeclaredMnemonic`] for the first call the set does not declare.
pub fn require_declared_mnemonics(
    calls: &[InstructionCall],
    instruction_set: &crate::InstructionSet,
) -> Result<(), UndeclaredMnemonic> {
    for call in calls {
        declaration_of(instruction_set, &call.mnemonic)?;
    }
    Ok(())
}

/// The distinct block labels `calls` name, in first-appearance order.
///
/// Collects only [`InstructionCall::operands`], visiting groups in operand order.
/// Arguments are not included. These are block labels, not physical addresses.
pub fn circuit_blocks(calls: &[InstructionCall]) -> Vec<String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut blocks = Vec::new();
    for call in calls {
        for operand in call.operands.iter().flat_map(Operand::labels) {
            let label = operand.label();
            if seen.insert(label.clone()) {
                blocks.push(label);
            }
        }
    }
    blocks
}

/// A readout declared by a circuit call.
///
/// Identifies the producing call and its outcome or flag. A gadget's
/// [`Readout`](crate::Readout) instead gives the parity equation defining a bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CircuitReadout {
    /// A bit produced by an `observe:` action.
    Outcome {
        /// Zero-based index into the calls returned by [`crate::Circuit::calls`].
        instruction: usize,
        /// Observable as declared, using the instruction's flat logical qubit
        /// indexes (`Z_0`), not the circuit's block labels.
        observable: crate::PauliString,
    },
    /// A bit that is one of the called instruction's declared flags.
    Flag {
        /// Zero-based index into the calls returned by [`crate::Circuit::calls`].
        instruction: usize,
        /// The flag's declared name.
        name: String,
    },
}

/// The readout record declared by `calls`, in record order.
///
/// For each stripe, a call contributes its `Observe` outcomes in action order,
/// then its flags in declaration order. An unmapped call has one stripe; a
/// mapped call with no stripes contributes nothing. Conditional observations
/// are rejected because their record size depends on execution. Position `i`
/// is the zero-based index used by `circuit.readouts[i]`, cumulative across calls.
///
/// # Errors
///
/// Returns an error for an unknown instruction, invalid group binding,
/// incompatible block reuse or selection shape, an undeclared flag, or a conditional observation
/// whose record size cannot be determined.
pub fn circuit_readouts(
    calls: &[InstructionCall],
    instruction_set: &crate::InstructionSet,
) -> Result<Vec<CircuitReadout>, String> {
    let mut readouts = Vec::new();
    for (instruction, call) in calls.iter().enumerate() {
        let declaration = declaration_of(instruction_set, &call.mnemonic).map_err(|error| error.to_string())?;
        let stripes = call.stripe_count(declaration, instruction_set)?;
        call.validate_call_constraints(declaration, stripes)?;
        for _ in 0..stripes {
            for step in &declaration.action {
                if let crate::Action::Observe(observables) = &step.action {
                    if step.condition.is_some() {
                        return Err(format!(
                            "call '{}': conditional observe has no statically sized readout record",
                            call.mnemonic
                        ));
                    }
                    readouts.extend(observables.iter().map(|observable| CircuitReadout::Outcome {
                        instruction,
                        observable: observable.pauli.clone(),
                    }));
                }
            }
            readouts.extend(declaration.flags.iter().map(|name| CircuitReadout::Flag {
                instruction,
                name: name.clone(),
            }));
        }
    }
    Ok(readouts)
}

fn declaration_of<'a>(
    instruction_set: &'a crate::InstructionSet,
    mnemonic: &str,
) -> Result<&'a crate::Instruction, UndeclaredMnemonic> {
    instruction_set
        .instructions
        .iter()
        .find(|instruction| instruction.mnemonic == mnemonic)
        .ok_or_else(|| UndeclaredMnemonic {
            mnemonic: mnemonic.to_string(),
            instruction_set: instruction_set.name.clone(),
        })
}

#[cfg(test)]
mod tests {
    use super::{
        Argument, CircuitReadout, InstructionCall, Operand, SelectChoice, UndeclaredMnemonic, circuit_readouts,
        require_declared_mnemonics,
    };
    use crate::InstructionSet;
    use crate::Metadata;
    use crate::PauliString;
    use crate::{Action, ActionStep, Instruction, Parameter, ParameterKind};
    use std::collections::BTreeMap;

    fn declaring_instruction_set() -> InstructionSet {
        InstructionSet {
            name: "test".to_owned(),
            description: String::new(),
            blocks: Vec::new(),
            instructions: vec![
                Instruction {
                    mnemonic: "h".to_owned(),
                    map: false,
                    description: String::new(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    flags: Vec::new(),
                    parameters: Vec::new(),
                    action: Vec::new(),
                    metadata: Metadata::default(),
                },
                Instruction {
                    mnemonic: "measure".to_owned(),
                    map: false,
                    description: String::new(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    flags: Vec::new(),
                    parameters: Vec::new(),
                    action: Vec::new(),
                    metadata: Metadata::default(),
                },
                Instruction {
                    mnemonic: "z".to_owned(),
                    map: false,
                    description: String::new(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    flags: Vec::new(),
                    parameters: vec![Parameter {
                        name: "flag".to_owned(),
                        kind: ParameterKind::Bit,
                    }],
                    action: vec![ActionStep {
                        action: Action::Pauli(PauliString("Z_0".to_owned())),
                        condition: None,
                    }],
                    metadata: Metadata::default(),
                },
            ],
            metadata: Metadata::default(),
        }
    }

    fn call(mnemonic: &str, operands: &[Operand]) -> InstructionCall {
        InstructionCall {
            mnemonic: mnemonic.to_owned(),
            operands: operands.to_vec(),
            arguments: BTreeMap::new(),
            select: Vec::new(),
        }
    }

    #[test]
    fn straight_line_passes_through() {
        let calls = vec![call("h", &[Operand::from(4)]), call("measure", &[Operand::from(4)])];
        assert_eq!(require_declared_mnemonics(&calls, &declaring_instruction_set()), Ok(()));
    }

    #[test]
    fn call_values_pass_through_without_binding_parameters() {
        for mnemonic in ["h", "z"] {
            let supplied = InstructionCall {
                arguments: BTreeMap::from([("flag".to_owned(), Argument::Boolean(true))]),
                select: vec![SelectChoice::Pattern(BTreeMap::from([("reject".to_owned(), 1)]))],
                ..call(mnemonic, &[Operand::from("data".to_owned())])
            };
            let calls = vec![call("measure", &[Operand::from(4)]), supplied];
            assert_eq!(require_declared_mnemonics(&calls, &declaring_instruction_set()), Ok(()));
        }
    }

    #[test]
    fn unmapped_call_accepts_select_by_declared_flag_name() {
        let mut isa = declaring_instruction_set();
        isa.instructions[0].flags.push("reject".to_owned());
        let supplied = InstructionCall {
            select: vec![SelectChoice::Pattern(BTreeMap::from([("reject".to_owned(), 0)]))],
            ..call("h", &[])
        };
        assert_eq!(
            circuit_readouts(&[supplied], &isa).unwrap(),
            [CircuitReadout::Flag {
                instruction: 0,
                name: "reject".to_owned(),
            }]
        );
    }

    #[test]
    fn per_stripe_select_requires_a_mapped_instruction() {
        let supplied = InstructionCall {
            select: vec![SelectChoice::PerStripe(Vec::new())],
            ..call("h", &[])
        };
        let isa = declaring_instruction_set();
        assert_eq!(supplied.stripes(&isa).unwrap().len(), 1);
        let error = circuit_readouts(&[supplied], &isa).unwrap_err();
        assert!(error.contains("per-stripe select lists require map: true"), "{error}");
    }

    #[test]
    fn unmapped_call_has_one_stripe_of_its_operands() {
        let isa: InstructionSet = serde_yaml::from_str(
            "name: example\nblocks: {q: 1}\ninstructions:\n\
             - {mnemonic: pair, description: Test instruction, in: [q, q], out: [q, q]}",
        )
        .unwrap();
        let supplied = call("pair", &[Operand::from(1), Operand::from("data".to_owned())]);
        let stripes = supplied.stripes(&isa).unwrap();
        assert_eq!(stripes.len(), 1);
        assert_eq!(
            stripes[0].iter().map(|label| label.label()).collect::<Vec<_>>(),
            ["1", "data"]
        );
    }

    #[test]
    fn call_outside_the_instruction_set_fails() {
        let calls = vec![call("not_an_instruction", &[Operand::from(0)])];

        let result = require_declared_mnemonics(&calls, &declaring_instruction_set());
        assert_eq!(
            result,
            Err(UndeclaredMnemonic {
                mnemonic: "not_an_instruction".to_owned(),
                instruction_set: "test".to_owned(),
            })
        );
    }
}
