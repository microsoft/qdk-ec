//! Sequential reading of serialized libraries too large to decode at once:
//! plain or gzip-compressed files, read one top-level field at a time, and a
//! static `deq.bin` library read one program instruction at a time.

use crate::bin::{self, Library};
use prost::Message;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Open a serialized library (`.deq.bin` or `.deq.jit`) for sequential reading.
///
/// Gzip input, including concatenated members, is decompressed on the fly
/// with the `simulator` feature. A serialized protobuf message cannot start
/// with the gzip magic bytes, so plain files are detected unambiguously.
///
/// # Errors
/// Fails when the file cannot be opened or read, or for gzip input without
/// the `simulator` feature.
pub fn open_library_file(path: impl AsRef<Path>) -> std::io::Result<Box<dyn Read + Send>> {
    let mut file = BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
    if file.fill_buf()?.starts_with(&[0x1f, 0x8b]) {
        #[cfg(feature = "simulator")]
        return Ok(Box::new(BufReader::with_capacity(
            1 << 20,
            flate2::bufread::MultiGzDecoder::new(file),
        )));
        #[cfg(not(feature = "simulator"))]
        return Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "gzip-compressed files require deq-runtime's `simulator` feature",
        ));
    }
    Ok(Box::new(file))
}

/// Read one top-level protobuf field of `reader`, with a length-delimited
/// payload in `buffer`; `None` at the end of the input.
///
/// # Errors
/// Fails for truncated input or an unsupported wire type.
pub(crate) fn read_field(reader: &mut impl Read, buffer: &mut Vec<u8>) -> std::io::Result<Option<u32>> {
    let Some(key) = read_varint(reader)? else {
        return Ok(None);
    };
    let field = u32::try_from(key >> 3).map_err(|_| invalid_data("protobuf field number exceeds u32".into()))?;
    match key & 7 {
        0 => {
            read_varint(reader)?.ok_or_else(truncated)?;
        }
        1 => reader.read_exact(&mut [0; 8])?,
        2 => {
            let length = usize::try_from(read_varint(reader)?.ok_or_else(truncated)?)
                .map_err(|_| invalid_data("field length exceeds usize".into()))?;
            buffer.resize(length, 0);
            reader.read_exact(buffer)?;
        }
        5 => reader.read_exact(&mut [0; 4])?,
        wire_type => return Err(invalid_data(format!("unsupported protobuf wire type {wire_type}"))),
    }
    Ok(Some(field))
}

fn invalid_data(message: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}

fn truncated() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated protobuf input")
}

fn read_varint(reader: &mut impl Read) -> std::io::Result<Option<u64>> {
    let mut value = 0_u64;
    for shift in (0..64).step_by(7) {
        let mut byte = [0_u8];
        if reader.read(&mut byte)? == 0 {
            return if shift == 0 { Ok(None) } else { Err(truncated()) };
        }
        value |= u64::from(byte[0] & 0x7f) << shift;
        if byte[0] & 0x80 == 0 {
            return Ok(Some(value));
        }
    }
    Err(invalid_data("varint is too long".into()))
}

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

impl ProgramStream {
    /// Open `path` and read every type preceding the program.
    ///
    /// # Errors
    /// Fails for unreadable or malformed libraries.
    pub fn open(path: &Path) -> Result<Self, String> {
        let reader = open_library_file(path).map_err(|error| format!("{}: {error}", path.display()))?;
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
        read_field(&mut self.reader, &mut self.buffer).map_err(|error| error.to_string())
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
    /// decoding gadget metadata, which decoders never read: a nested map, the
    /// most expensive part to build and free for every gadget of a long program.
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
