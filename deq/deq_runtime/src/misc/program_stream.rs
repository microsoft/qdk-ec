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
        loop {
            if !std::mem::take(&mut self.pending) {
                match self.field()? {
                    None => return Ok(None),
                    Some(Library::PROGRAM_FIELD) => {}
                    Some(
                        Library::GADGET_TYPES_FIELD
                        | Library::PORT_TYPES_FIELD
                        | Library::CHECK_MODEL_TYPES_FIELD
                        | Library::ERROR_MODEL_TYPES_FIELD,
                    ) => {
                        return Err("types must precede the program in a streamed library".into());
                    }
                    Some(_) => continue,
                }
            }
            let instruction = bin::Instruction::decode(self.buffer.as_slice()).map_err(|error| error.to_string())?;
            return instruction
                .create
                .map(Some)
                .ok_or_else(|| "empty program instruction".to_string());
        }
    }
}
