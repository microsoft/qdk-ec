//! Cross-file reference resolution: walks the raw artifact maps a loader
//! has materialized, ties gadgets to their source instruction set, realization
//! target, and supporting check / flag / observable files, and produces the
//! [`Layer`] chain held by a fully-resolved [`Qodec`].
//!
//! Also owns the path-normalization helpers (`resolve_relative`,
//! `normalize_relative`, `normalize_path`) used by both the loader and
//! artifact resolution.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::LoadError;
use crate::Code;
use crate::GadgetSpec;
use crate::InstructionSet;
use crate::Sourced;
use crate::Wire;
use crate::WireSpec;
use crate::resolved::{self, Layer};
use crate::wires::{self, WidthError};
use crate::{LayerSpec, Manifest};
use crate::{ParityEquation, ReadoutsList};

/// Referenced artifacts used to resolve a lowering chain.
#[derive(Clone, Copy)]
pub(super) struct LoaderArtifacts<'a> {
    pub instruction_sets_by_path: &'a BTreeMap<PathBuf, Arc<InstructionSet>>,
    pub gadgets: &'a BTreeMap<PathBuf, GadgetSpec>,
    pub check_lists: &'a BTreeMap<PathBuf, Vec<ParityEquation>>,
    pub readout_lists: &'a BTreeMap<PathBuf, ReadoutsList>,
    pub codes_by_path: &'a BTreeMap<PathBuf, Arc<Code>>,
    pub source_files: &'a BTreeMap<PathBuf, String>,
}

pub(super) fn build_layers(
    manifest: &Manifest,
    manifest_path: &Path,
    artifacts: &LoaderArtifacts<'_>,
) -> Result<Vec<Layer>, LoadError> {
    let layer_paths: Vec<PathBuf> = manifest
        .layers
        .iter()
        .map(|layer| PathBuf::from(normalize_relative(&layer.instruction_set)))
        .collect();
    let instruction_sets: Vec<Arc<InstructionSet>> = layer_paths
        .iter()
        .map(|path| {
            artifacts
                .instruction_sets_by_path
                .get(path)
                .cloned()
                .ok_or_else(|| LoadError::MissingArtifact {
                    referenced_from: manifest_path.to_path_buf(),
                    path: path.clone(),
                })
        })
        .collect::<Result<_, _>>()?;

    let mut layers: Vec<Layer> = Vec::with_capacity(instruction_sets.len());
    for index in 0..instruction_sets.len() {
        let gadgets = if index + 1 < instruction_sets.len() {
            build_edge_gadgets(
                &manifest.layers[index],
                &layer_paths[index],
                &layer_paths[index + 1],
                &instruction_sets[index],
                &instruction_sets[index + 1],
                artifacts,
            )?
        } else {
            BTreeMap::new()
        };
        layers.push(Layer {
            instruction_set: instruction_sets[index].clone(),
            codes: manifest.layers[index]
                .codes
                .iter()
                .map(|(block, path)| {
                    let path = PathBuf::from(normalize_relative(path));
                    let code =
                        artifacts
                            .codes_by_path
                            .get(&path)
                            .cloned()
                            .ok_or_else(|| LoadError::MissingArtifact {
                                referenced_from: manifest_path.to_path_buf(),
                                path,
                            })?;
                    Ok((block.clone(), code))
                })
                .collect::<Result<_, LoadError>>()?,
            gadgets,
        });
    }

    Ok(layers)
}

/// Build the resolved gadget set for one lowering edge from the layer's
/// explicit `mnemonic → gadget-file` membership map. Each listed gadget is
/// looked up by its resolved path and resolved against the edge's source
/// and target instruction sets.
fn build_edge_gadgets(
    layer: &LayerSpec,
    source_path: &Path,
    target_path: &Path,
    source: &Arc<InstructionSet>,
    target: &Arc<InstructionSet>,
    artifacts: &LoaderArtifacts<'_>,
) -> Result<BTreeMap<String, resolved::Gadget>, LoadError> {
    let edge = LoweringEdge {
        source_path,
        target_path,
        source,
        target,
        layer_codes: &layer.codes,
    };
    let mut resolved_gadgets: BTreeMap<String, resolved::Gadget> = BTreeMap::new();
    for (mnemonic, gadget_file) in &layer.gadgets {
        let gadget_path = PathBuf::from(normalize_relative(gadget_file));
        let gadget = artifacts
            .gadgets
            .get(&gadget_path)
            .ok_or_else(|| LoadError::InvalidGadget {
                gadget: gadget_path.clone(),
                error: format!(
                    "layer instruction set '{}' lists gadget '{mnemonic}' as '{}', which was not loaded",
                    source_path.display(),
                    gadget_path.display()
                ),
            })?;
        let resolved_gadget = build_one_gadget(&gadget_path, gadget, mnemonic, &edge, artifacts)?;
        resolved_gadgets.insert(mnemonic.clone(), resolved_gadget);
    }
    Ok(resolved_gadgets)
}

/// Resolve one gadget whose membership the layer has supplied: its source
/// instruction set is the listing layer's, its target instruction set is the layer below's, and the
/// mnemonic it implements is the map key. If the gadget *also* states its
/// own `implements` / circuit `instruction_set`, those are checked for agreement; when
/// absent, the layer supplies them.
fn build_one_gadget(
    gadget_path: &Path,
    gadget: &GadgetSpec,
    mnemonic: &str,
    edge: &LoweringEdge<'_>,
    artifacts: &LoaderArtifacts<'_>,
) -> Result<resolved::Gadget, LoadError> {
    let invalid = |error: String| LoadError::InvalidGadget {
        gadget: gadget_path.to_path_buf(),
        error,
    };

    edge.check_implements(gadget_path, gadget, mnemonic).map_err(invalid)?;
    edge.check_circuit_target(gadget_path, gadget).map_err(invalid)?;
    let instruction = edge
        .source
        .instruction(mnemonic)
        .map_err(|_| LoadError::GadgetUnknownImplements {
            gadget: gadget_path.to_path_buf(),
            implements: mnemonic.to_owned(),
            instruction_set: edge.source.name.clone(),
        })?;

    let circuit = &gadget.circuit;
    let source = circuit
        .source
        .resolve(gadget_path, artifacts.source_files, "circuit source")?;
    let boundary = |side| CodeBindings {
        side,
        gadget_path,
        layer_codes: edge.layer_codes,
        codes: artifacts.codes_by_path,
        target_instruction_set: edge.target,
    };
    let (inputs, input_wires) = boundary("in")
        .resolve(&instruction.inputs, gadget.inputs.as_deref(), circuit.inputs.as_deref())
        .map_err(invalid)?;
    let (outputs, output_wires) = boundary("out")
        .resolve(
            &instruction.outputs,
            gadget.outputs.as_deref(),
            circuit.outputs.as_deref(),
        )
        .map_err(invalid)?;
    let readouts = gadget
        .readouts
        .resolve(gadget_path, artifacts.readout_lists, "readouts")?;
    let readouts = crate::Readout::resolve_list(readouts, instruction.observe_count());
    let checks = gadget.checks.resolve(gadget_path, artifacts.check_lists, "checks")?;
    Ok(resolved::Gadget {
        implements: instruction,
        circuit: resolved::Circuit {
            instruction_set: Arc::clone(edge.target),
            source: source.clone(),
            format: circuit
                .format
                .as_deref()
                .or_else(|| {
                    circuit
                        .source
                        .path()
                        .and_then(super::parsers::ParserRegistry::format_for_path)
                })
                .map(str::to_owned),
            inputs: input_wires,
            outputs: output_wires,
        },
        inputs,
        outputs,
        parameter_bindings: gadget.parameter_bindings.clone(),
        checks: checks.clone(),
        readouts,
        frames: gadget.frames.clone(),
        metadata: gadget.metadata.clone(),
    })
}

struct LoweringEdge<'a> {
    source_path: &'a Path,
    target_path: &'a Path,
    source: &'a InstructionSet,
    target: &'a Arc<InstructionSet>,
    layer_codes: &'a BTreeMap<String, String>,
}

impl LoweringEdge<'_> {
    fn check_implements(&self, path: &Path, gadget: &GadgetSpec, mnemonic: &str) -> Result<(), String> {
        let Some(implements) = &gadget.implements else {
            return Ok(());
        };
        if implements.mnemonic != mnemonic {
            return Err(format!(
                "gadget states `implements` mnemonic '{}', but the layer lists it under '{mnemonic}'",
                implements.mnemonic
            ));
        }
        let resolved = resolve_relative(path, &implements.instruction_set);
        if resolved != self.source_path {
            return Err(format!(
                "gadget states `implements` instruction set '{}' (resolving to {}), but its layer's instruction set is {}",
                implements.instruction_set,
                resolved.display(),
                self.source_path.display()
            ));
        }
        Ok(())
    }

    fn check_circuit_target(&self, path: &Path, gadget: &GadgetSpec) -> Result<(), String> {
        let Some(instruction_set) = &gadget.circuit.instruction_set else {
            return Ok(());
        };
        let resolved = resolve_relative(path, instruction_set);
        if resolved != self.target_path {
            return Err(format!(
                "gadget states circuit `instruction_set` '{}' (resolving to {}), but the layer below's instruction set is {}",
                instruction_set,
                resolved.display(),
                self.target_path.display()
            ));
        }
        Ok(())
    }
}

impl<T> Sourced<T> {
    fn resolve<'a>(&'a self, owner: &Path, files: &'a BTreeMap<PathBuf, T>, kind: &str) -> Result<&'a T, LoadError> {
        match self {
            Self::Inline(value) => Ok(value),
            Self::File { path } => {
                let resolved = resolve_relative(owner, path);
                files.get(&resolved).ok_or_else(|| LoadError::InvalidGadget {
                    gadget: owner.to_path_buf(),
                    error: format!("{kind} reference {} not found", resolved.display()),
                })
            }
        }
    }
}

/// One side of one gadget boundary, with everything needed to bind its codes and wires.
struct CodeBindings<'a> {
    side: &'a str,
    gadget_path: &'a Path,
    layer_codes: &'a BTreeMap<String, String>,
    codes: &'a BTreeMap<PathBuf, Arc<Code>>,
    target_instruction_set: &'a InstructionSet,
}

impl CodeBindings<'_> {
    fn resolve(
        &self,
        operands: &[crate::BlockOperand],
        declared: Option<&[String]>,
        wires: Option<&[WireSpec]>,
    ) -> Result<(Vec<Arc<Code>>, Vec<Wire>), String> {
        if let Some(paths) = declared
            && paths.len() != operands.len()
        {
            return Err(format!(
                "gadget `{}` declares {} code paths for {} operands",
                self.side,
                paths.len(),
                operands.len()
            ));
        }
        let codes = operands
            .iter()
            .enumerate()
            .map(|(entry, operand)| {
                self.operand_code(entry, &operand.block, declared.map(|paths| paths[entry].as_str()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let wires = match wires {
            Some(entries) => self.declared_wires(entries)?,
            None => self.default_wires(&codes)?,
        };
        Ok((codes, wires))
    }

    fn operand_code(&self, entry: usize, block_type: &str, declared: Option<&str>) -> Result<Arc<Code>, String> {
        let side = self.side;
        let code_path = self.layer_codes.get(block_type).ok_or_else(|| {
            format!(
                "`{side}` operand {entry} uses block type '{block_type}', which the layer \
                 does not bind to a code; add it to the layer's `codes` map"
            )
        })?;
        let code_key = PathBuf::from(normalize_relative(code_path));
        if let Some(path) = declared {
            let resolved = resolve_relative(self.gadget_path, path);
            if resolved != code_key {
                return Err(format!(
                    "gadget `{side}[{entry}]` references '{path}' (resolving to {}), but the layer binds block '{block_type}' to '{}'",
                    resolved.display(),
                    code_key.display()
                ));
            }
        }
        let code = self.codes.get(&code_key).ok_or_else(|| {
            format!(
                "code '{code_path}' (for block type '{block_type}') not found (tried key '{}')",
                code_key.display()
            )
        })?;
        Ok(Arc::clone(code))
    }

    fn declared_wires(&self, entries: &[WireSpec]) -> Result<Vec<Wire>, String> {
        let side = self.side;
        let sole_block_type = match self.target_instruction_set.blocks.as_slice() {
            [only] => Some(only.name.as_str()),
            _ => None,
        };
        let mut wires = Vec::with_capacity(entries.len());
        for wire in entries {
            let block_type = wire.block.as_deref().or(sole_block_type).ok_or_else(|| {
                format!(
                    "circuit `{side}` wire '{}' omits its block type, and target instruction set '{}' \
                     declares {} block types (elision requires exactly one)",
                    wire.label,
                    self.target_instruction_set.name,
                    self.target_instruction_set.blocks.len()
                )
            })?;
            if !self.target_instruction_set.declares_block(block_type) {
                return Err(format!(
                    "circuit `{side}` wire '{}' uses undeclared circuit block type '{block_type}'",
                    wire.label
                ));
            }
            wires.push(Wire {
                label: wire.label.0.clone(),
                block: block_type.to_owned(),
            });
        }
        Ok(wires)
    }

    fn default_wires(&self, operand_codes: &[Arc<Code>]) -> Result<Vec<Wire>, String> {
        let side = self.side;
        if operand_codes.is_empty() {
            return Ok(Vec::new());
        }
        let [sole] = self.target_instruction_set.blocks.as_slice() else {
            return Err(format!(
                "circuit `{side}` wires are elided, and target instruction set '{}' declares {} block types \
                 (elision requires exactly one)",
                self.target_instruction_set.name,
                self.target_instruction_set.blocks.len()
            ));
        };
        let widths = operand_codes.iter().map(|code| code.physical_qubit_count());
        let count = wires::count(sole, widths).map_err(|error| match error {
            WidthError::ZeroBlockWidth => format!(
                "circuit `{side}` wires are elided, and block type '{}' encodes 0 qubits",
                sole.name
            ),
            WidthError::PartialBlock { operand, width } => format!(
                "circuit `{side}` wires are elided, and `{side}` operand {operand} code '{}' uses {width} qubits, \
                 which is not a multiple of block '{}' width ({})",
                operand_codes[operand].name, sole.name, sole.encodes
            ),
            WidthError::Overflow => format!("circuit `{side}` wires: default wire index range overflows"),
        })?;
        wires::sequential(sole, count)
            .map_err(|error| format!("circuit `{side}` wires: cannot allocate {count} default wires: {error}"))
    }
}

pub(crate) fn resolve_relative(referrer: &Path, target: &str) -> PathBuf {
    let directory = referrer.parent().unwrap_or_else(|| Path::new(""));
    let joined = directory.join(target);
    normalize_path(&joined)
}

pub(crate) fn normalize_relative(path: &str) -> String {
    normalize_path(Path::new(path)).to_string_lossy().into_owned()
}

fn normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut components: Vec<Component> = Vec::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(components.last(), Some(Component::Normal(_))) {
                    components.pop();
                } else if !matches!(components.last(), Some(Component::RootDir | Component::Prefix(_))) {
                    components.push(component);
                }
            }
            other => components.push(other),
        }
    }
    components.iter().collect()
}
