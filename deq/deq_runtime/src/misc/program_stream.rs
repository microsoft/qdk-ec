//! Sequential reading of a static `deq.bin` library too large to decode at once.

use crate::bin::{self, Library};
use prost::Message;
use std::io::Read;
use std::path::Path;

/// A static library (`.deq.bin`, optionally gzip-compressed) read one program
/// instruction at a time, after its types.
pub struct ProgramStream {
    reader: Box<dyn Read + Send>,
    buffer: Vec<u8>,
    pending: bool,
    pub gadget_types: Vec<bin::GadgetType>,
    pub port_types: Vec<bin::PortType>,
    pub check_types: Vec<bin::CheckModelType>,
    pub error_types: Vec<bin::ErrorModelType>,
}

fn keep_field(field: u32) -> bool {
    matches!(
        field,
        Library::GADGET_TYPES_FIELD
            | Library::PORT_TYPES_FIELD
            | Library::CHECK_MODEL_TYPES_FIELD
            | Library::ERROR_MODEL_TYPES_FIELD
            | Library::PROGRAM_FIELD
    )
}

impl ProgramStream {
    /// Open `path` and read every type preceding the program.
    ///
    /// # Errors
    /// Fails for unreadable or malformed libraries.
    pub fn open(path: &Path) -> Result<Self, String> {
        let reader = crate::jit::sampler::open_jit_file(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let mut stream = Self {
            reader,
            buffer: Vec::new(),
            pending: false,
            gadget_types: Vec::new(),
            port_types: Vec::new(),
            check_types: Vec::new(),
            error_types: Vec::new(),
        };
        while let Some(field) = stream.field()? {
            let data = stream.buffer.as_slice();
            let decode_error = |error: prost::DecodeError| error.to_string();
            match field {
                Library::GADGET_TYPES_FIELD => {
                    stream.gadget_types.push(bin::GadgetType::decode(data).map_err(decode_error)?)
                }
                Library::PORT_TYPES_FIELD => stream.port_types.push(bin::PortType::decode(data).map_err(decode_error)?),
                Library::CHECK_MODEL_TYPES_FIELD => stream
                    .check_types
                    .push(bin::CheckModelType::decode(data).map_err(decode_error)?),
                Library::ERROR_MODEL_TYPES_FIELD => stream
                    .error_types
                    .push(bin::ErrorModelType::decode(data).map_err(decode_error)?),
                Library::PROGRAM_FIELD => {
                    stream.pending = true;
                    break;
                }
                _ => {}
            }
        }
        Ok(stream)
    }

    fn field(&mut self) -> Result<Option<u32>, String> {
        crate::jit::sampler::read_field(&mut self.reader, &mut self.buffer, keep_field).map_err(|error| error.to_string())
    }

    /// The next program instruction, or `None` at the end of the library.
    ///
    /// # Errors
    /// Fails for malformed instructions or types following the program.
    pub fn next_instruction(&mut self) -> Result<Option<bin::instruction::Create>, String> {
        if !self.next_buffer()? {
            return Ok(None);
        }
        let instruction = bin::Instruction::decode(self.buffer.as_slice()).map_err(|error| error.to_string())?;
        instruction
            .create
            .map(Some)
            .ok_or_else(|| "empty program instruction".to_string())
    }

    /// The next program instruction like [`Self::next_instruction`], without
    /// decoding gadget metadata, which decoders never read: it holds each
    /// gadget's timing as a nested map, the most expensive part to build and
    /// free for every gadget of a long program.
    ///
    /// # Errors
    /// Fails for malformed instructions or types following the program.
    pub fn next_instruction_without_metadata(&mut self) -> Result<Option<bin::instruction::Create>, String> {
        if !self.next_buffer()? {
            return Ok(None);
        }
        let instruction = InstructionWithoutMetadata::decode(self.buffer.as_slice()).map_err(|error| error.to_string())?;
        Ok(Some(
            match instruction.create.ok_or_else(|| "empty program instruction".to_string())? {
                CreateWithoutMetadata::Gadget(gadget) => bin::instruction::Create::Gadget(bin::Gadget {
                    gtype: gadget.gtype,
                    tag: gadget.tag,
                    connectors: gadget.connectors,
                    position: gadget.position,
                    gid: gadget.gid,
                    modifier: gadget.modifier,
                    expected_remote_references: gadget.expected_remote_references,
                    metadata: None,
                }),
                CreateWithoutMetadata::CheckModel(model) => bin::instruction::Create::CheckModel(model),
                CreateWithoutMetadata::ErrorModel(model) => bin::instruction::Create::ErrorModel(model),
            },
        ))
    }

    /// Read the next program instruction into `buffer`; false at the end of the library.
    fn next_buffer(&mut self) -> Result<bool, String> {
        loop {
            if std::mem::take(&mut self.pending) {
                return Ok(true);
            }
            match self.field()? {
                None => return Ok(false),
                Some(Library::PROGRAM_FIELD) => return Ok(true),
                Some(
                    Library::GADGET_TYPES_FIELD
                    | Library::PORT_TYPES_FIELD
                    | Library::CHECK_MODEL_TYPES_FIELD
                    | Library::ERROR_MODEL_TYPES_FIELD,
                ) => {
                    return Err("types must precede the program in a streamed library".into());
                }
                Some(_) => {}
            }
        }
    }
}

/// `deq.bin.Instruction` with gadgets decoded without their metadata.
#[derive(Clone, PartialEq, Message)]
struct InstructionWithoutMetadata {
    #[prost(oneof = "CreateWithoutMetadata", tags = "1, 2, 3")]
    create: Option<CreateWithoutMetadata>,
}

#[derive(Clone, PartialEq, prost::Oneof)]
#[allow(
    clippy::large_enum_variant,
    reason = "Like the generated `Create`, each value is decoded and converted at once."
)]
enum CreateWithoutMetadata {
    #[prost(message, tag = "1")]
    Gadget(GadgetWithoutMetadata),
    #[prost(message, tag = "2")]
    CheckModel(bin::CheckModel),
    #[prost(message, tag = "3")]
    ErrorModel(bin::ErrorModel),
}

/// `deq.bin.Gadget` without field 8, its metadata, which decoding skips.
#[derive(Clone, PartialEq, Message)]
struct GadgetWithoutMetadata {
    #[prost(uint64, tag = "1")]
    gtype: u64,
    #[prost(string, tag = "2")]
    tag: String,
    #[prost(message, repeated, tag = "3")]
    connectors: Vec<bin::gadget::Connector>,
    #[prost(message, optional, tag = "4")]
    position: Option<crate::visualizer::Position>,
    #[prost(uint64, tag = "5")]
    gid: u64,
    #[prost(message, optional, tag = "6")]
    modifier: Option<bin::GadgetModifier>,
    #[prost(uint64, tag = "7")]
    expected_remote_references: u64,
}

#[cfg(test)]
#[path = "../../tests/unit/program_stream_test.rs"]
mod tests;
