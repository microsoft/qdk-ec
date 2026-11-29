//! Sequential reading of a static `deq.bin` library too large to decode at once.

use crate::bin;
use prost::Message;
use std::io::Read;
use std::path::Path;

const LIBRARY_GADGET_TYPES: u64 = 2;
const LIBRARY_PORT_TYPES: u64 = 3;
const LIBRARY_CHECK_TYPES: u64 = 4;
const LIBRARY_ERROR_TYPES: u64 = 5;
const LIBRARY_PROGRAM: u64 = 6;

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

fn keep_field(field: u64) -> bool {
    matches!(
        field,
        LIBRARY_GADGET_TYPES | LIBRARY_PORT_TYPES | LIBRARY_CHECK_TYPES | LIBRARY_ERROR_TYPES | LIBRARY_PROGRAM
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
                LIBRARY_GADGET_TYPES => stream.gadget_types.push(bin::GadgetType::decode(data).map_err(decode_error)?),
                LIBRARY_PORT_TYPES => stream.port_types.push(bin::PortType::decode(data).map_err(decode_error)?),
                LIBRARY_CHECK_TYPES => stream
                    .check_types
                    .push(bin::CheckModelType::decode(data).map_err(decode_error)?),
                LIBRARY_ERROR_TYPES => stream
                    .error_types
                    .push(bin::ErrorModelType::decode(data).map_err(decode_error)?),
                LIBRARY_PROGRAM => {
                    stream.pending = true;
                    break;
                }
                _ => {}
            }
        }
        Ok(stream)
    }

    fn field(&mut self) -> Result<Option<u64>, String> {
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
                    Some(LIBRARY_PROGRAM) => {}
                    Some(LIBRARY_GADGET_TYPES | LIBRARY_PORT_TYPES | LIBRARY_CHECK_TYPES | LIBRARY_ERROR_TYPES) => {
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
