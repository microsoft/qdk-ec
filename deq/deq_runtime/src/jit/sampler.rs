//! Stream physical measurement samples directly from a `.deq.jit` program.
//!
//! The sampler never builds a circuit. It walks the program once, gadget by
//! gadget, and for every gadget instance:
//!
//! 1. samples the gadget's errors from its JIT error rows. Rows linked through
//!    `metadata["co"]` are mutually exclusive alternatives of one fault, each
//!    with its own probability; other rows are independent. Each such *event*
//!    belongs to a probability class, and every class keeps one geometric
//!    countdown across the whole program, so a gadget costs O(classes) unless
//!    an error actually happens;
//! 2. chooses each logical readout: the value fixed by `metadata["assertions"]`
//!    (written by the transpiler from `ASSERT_EQ`) when the gadget completes an
//!    assertion, or a uniformly random bit otherwise;
//! 3. solves for local measurement values whose finished checks equal the
//!    sampled check flips, given the input ports' virtual stabilizer values,
//!    and whose raw readouts produce the chosen logical readouts under the
//!    runtime's Pauli frame (`correction_propagation`, `readout_propagation`,
//!    `logical_correction`, `physical_correction`, and remote conditional
//!    corrections, with the true errors as the decoded correction). Every
//!    remaining degree of freedom is a uniformly random bit;
//! 4. derives the output ports' virtual stabilizer values from the unfinished
//!    checks (flipped by errors on them) and the output Pauli frame.
//!
//! A decoder that identifies the sampled errors exactly therefore reports the
//! asserted logical values. The noiseless reference comes from the assertions,
//! not from a stabilizer simulation, so an incorrect `ASSERT_EQ` produces
//! samples that no physical circuit could produce; verify assertions on small
//! instances with a Stim-based simulation first. Loss models and readout-mask
//! semantics are ignored.
//!
//! Samples are written in Stim's `b8` format: each shot's measurements in
//! program order, eight per byte with the first measurement in the least
//! significant bit, padded to a whole byte per shot.

use crate::jit::JitLibrary;
use crate::{bin, jit, util};
use hashbrown::HashMap;
use prost::Message;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::fmt;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Metadata key linking an error row to the next mutually exclusive row.
pub const EXCLUSIVE_LINK_KEY: &str = "co";
/// Gadget metadata key holding the reduced `ASSERT_EQ` rows completed by the gadget.
pub const ASSERTIONS_KEY: &str = "assertions";

#[derive(Debug)]
pub enum JitSampleError {
    Io(std::io::Error),
    Decode(prost::DecodeError),
    Invalid(String),
}

impl fmt::Display for JitSampleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Decode(error) => write!(formatter, "invalid .deq.jit protobuf: {error}"),
            Self::Invalid(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for JitSampleError {}

impl From<std::io::Error> for JitSampleError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<prost::DecodeError> for JitSampleError {
    fn from(error: prost::DecodeError) -> Self {
        Self::Decode(error)
    }
}

pub type Result<T> = std::result::Result<T, JitSampleError>;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(JitSampleError::Invalid(message.into()))
}

/// Options for [`sample_jit_file`].
#[derive(Clone, Debug)]
pub struct JitSampleOptions {
    pub seed: u64,
    pub shots: u64,
    /// Set every measurement and logical readout that the checks and
    /// assertions leave free to 0 instead of a random bit. Errors are still
    /// random. Shots then come from one branch of the free outcomes rather than
    /// a uniform mixture, which makes them far more compressible.
    pub fixed_gauge: bool,
}

/// Counts reported after sampling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JitSampleSummary {
    pub shots: u64,
    pub gadgets_per_shot: u64,
    pub measurements_per_shot: u64,
    pub readouts_per_shot: u64,
    /// Total sampled error events over all shots.
    pub errors: u64,
    /// Uncompressed sample bytes.
    pub bytes_written: u64,
    /// Bytes in the output file (compressed size for `.gz`; 0 for a FIFO).
    pub stored_bytes: u64,
}

/// Sample `options.shots` shots of the program in `input` and write them to `output`.
///
/// Memory stays proportional to the gadget library and the live frontier of
/// the program, not to its length: the input is read and the output written
/// incrementally.
///
/// # Errors
///
/// Returns an error for unreadable or malformed inputs, contradictory
/// assertions, or measurement constraints that no sample can satisfy.
pub fn sample_jit_file(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: &JitSampleOptions,
) -> Result<JitSampleSummary> {
    let mut writer = BitWriter::new(create_sample_file(output.as_ref())?);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(options.seed);
    let mut summary = JitSampleSummary::default();
    let mut library: Option<SamplerLibrary> = None;
    for _ in 0..options.shots {
        let mut stream = JitProgramStream::new(open_jit_file(input.as_ref())?)?;
        if library.is_none() {
            library = Some(SamplerLibrary::new(&stream.gadget_types, &stream.port_types)?);
        }
        let library = library.as_ref().unwrap();
        let mut shot = ShotSampler::new(library, &mut rng, options.fixed_gauge);
        let mut instruction = StreamedInstruction::default();
        while let Some(bytes) = stream.next_instruction()? {
            instruction.clear();
            instruction.merge(bytes)?;
            shot.process(&instruction, &mut writer)?;
        }
        writer.pad_to_byte()?;
        summary.gadgets_per_shot = shot.gadgets;
        summary.measurements_per_shot = shot.measurements;
        summary.readouts_per_shot = shot.readouts;
        summary.errors += shot.errors;
        summary.shots += 1;
    }
    summary.bytes_written = writer.finish()?;
    summary.stored_bytes = std::fs::metadata(output.as_ref()).map_or(0, |metadata| metadata.len());
    Ok(summary)
}

/// Whether a sample path selects gzip compression (a `.gz` extension).
#[must_use]
pub fn is_compressed_sample_path(path: &Path) -> bool {
    path.extension().is_some_and(|extension| extension == "gz")
}

/// The error for gzip input or output in a build without the `simulator` feature.
#[cfg(not(feature = "simulator"))]
fn gzip_unsupported() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "gzip-compressed files require deq-runtime's `simulator` feature",
    )
}

/// Bytes handed to the compression thread at a time.
#[cfg(feature = "simulator")]
const COMPRESSION_BLOCK: usize = 4 << 20;

/// A writer that gzip-compresses on a background thread, so compression
/// overlaps sampling. Each block becomes one gzip member; concatenated members
/// form one gzip stream.
#[cfg(feature = "simulator")]
struct CompressingWriter {
    buffer: Vec<u8>,
    sender: Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
    worker: Option<std::thread::JoinHandle<std::io::Result<()>>>,
}

#[cfg(feature = "simulator")]
impl CompressingWriter {
    fn new(file: std::fs::File) -> std::io::Result<Self> {
        let (sender, blocks) = std::sync::mpsc::sync_channel::<Vec<u8>>(8);
        let worker = std::thread::Builder::new().name("deq-sample-gzip".into()).spawn(move || {
            let mut file = BufWriter::with_capacity(1 << 20, file);
            for block in blocks {
                let mut encoder = flate2::write::GzEncoder::new(&mut file, flate2::Compression::new(6));
                encoder.write_all(&block)?;
                encoder.finish()?;
            }
            file.flush()
        })?;
        Ok(Self {
            buffer: Vec::with_capacity(COMPRESSION_BLOCK),
            sender: Some(sender),
            worker: Some(worker),
        })
    }

    fn send_block(&mut self) -> std::io::Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let block = std::mem::replace(&mut self.buffer, Vec::with_capacity(COMPRESSION_BLOCK));
        if self.sender.as_ref().is_some_and(|sender| sender.send(block).is_ok()) {
            Ok(())
        } else {
            self.join().and(Err(std::io::Error::other("the compression thread stopped")))
        }
    }

    fn join(&mut self) -> std::io::Result<()> {
        self.sender = None;
        match self.worker.take().map(std::thread::JoinHandle::join) {
            Some(Ok(result)) => result,
            Some(Err(_)) => Err(std::io::Error::other("the compression thread panicked")),
            None => Ok(()),
        }
    }
}

#[cfg(feature = "simulator")]
impl Write for CompressingWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.buffer.extend_from_slice(data);
        if self.buffer.len() >= COMPRESSION_BLOCK {
            self.send_block()?;
        }
        Ok(data.len())
    }

    /// Compress everything written so far and wait until it reaches the file.
    fn flush(&mut self) -> std::io::Result<()> {
        self.send_block()?;
        self.join()
    }
}

#[cfg(feature = "simulator")]
impl Drop for CompressingWriter {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

/// Create a sample file, gzip-compressed when its name ends in `.gz`.
///
/// # Errors
/// Returns an error if the file or the compression thread cannot be created,
/// or for a `.gz` name without the `simulator` feature.
pub fn create_sample_file(path: &Path) -> std::io::Result<Box<dyn Write + Send>> {
    if is_compressed_sample_path(path) {
        #[cfg(feature = "simulator")]
        return Ok(Box::new(CompressingWriter::new(std::fs::File::create(path)?)?));
        #[cfg(not(feature = "simulator"))]
        return Err(gzip_unsupported());
    }
    Ok(Box::new(BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?)))
}

/// Open a sample file (or FIFO) for sequential reading, decompressing when its
/// name ends in `.gz`.
///
/// # Errors
/// Returns an error if the file cannot be opened, or for a `.gz` name without
/// the `simulator` feature.
pub fn open_sample_file(path: &Path) -> std::io::Result<Box<dyn Read + Send>> {
    if is_compressed_sample_path(path) {
        #[cfg(feature = "simulator")]
        return Ok(Box::new(flate2::read::MultiGzDecoder::new(BufReader::with_capacity(
            1 << 20,
            std::fs::File::open(path)?,
        ))));
        #[cfg(not(feature = "simulator"))]
        return Err(gzip_unsupported());
    }
    Ok(Box::new(std::fs::File::open(path)?))
}

// ---------------------------------------------------------------------------
// Streaming reader
// ---------------------------------------------------------------------------

/// Open a `.deq.jit` file for sequential reading.
///
/// Gzip input, including concatenated members, is decompressed on the fly
/// with the `simulator` feature. A serialized `JitLibrary` cannot start with
/// the gzip magic bytes, so plain files are detected unambiguously.
///
/// # Errors
///
/// Returns an error when the file cannot be opened or read, or for gzip input
/// without the `simulator` feature.
pub fn open_jit_file(path: impl AsRef<Path>) -> Result<Box<dyn Read + Send>> {
    let mut file = BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
    if file.fill_buf()?.starts_with(&[0x1f, 0x8b]) {
        #[cfg(feature = "simulator")]
        return Ok(Box::new(BufReader::with_capacity(
            1 << 20,
            flate2::bufread::MultiGzDecoder::new(file),
        )));
        #[cfg(not(feature = "simulator"))]
        return Err(gzip_unsupported().into());
    }
    Ok(Box::new(file))
}

/// Read and decode a whole `.deq.jit` file, plain or gzip-compressed.
///
/// # Errors
///
/// Returns an error for unreadable or malformed files.
pub fn read_jit_library(path: impl AsRef<Path>) -> Result<jit::JitLibrary> {
    let mut bytes = vec![];
    open_jit_file(path)?.read_to_end(&mut bytes)?;
    Ok(jit::JitLibrary::decode(bytes.as_slice())?)
}

/// Read only the gadget and port types of a `.deq.jit` file, leaving the program unread.
///
/// # Errors
///
/// Returns an error for unreadable or malformed files.
pub fn read_library_types(path: impl AsRef<Path>) -> Result<jit::JitLibrary> {
    let stream = JitProgramStream::new(open_jit_file(path)?)?;
    Ok(jit::JitLibrary {
        gadget_types: stream.gadget_types,
        port_types: stream.port_types,
        ..Default::default()
    })
}

/// Read a serialized `JitLibrary` one program entry at a time.
///
/// Gadget and port types must precede the program, as in every protobuf
/// encoder's field-number order; library metadata is skipped.
pub struct JitProgramStream<R: Read> {
    reader: R,
    pub gadget_types: Vec<jit::JitGadgetType>,
    pub port_types: Vec<jit::JitPortType>,
    buffer: Vec<u8>,
    pending: bool,
}

impl<R: Read> JitProgramStream<R> {
    /// Read the library header up to the first program entry.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is not a valid `JitLibrary` encoding.
    pub fn new(reader: R) -> Result<Self> {
        let mut stream = Self {
            reader,
            gadget_types: vec![],
            port_types: vec![],
            buffer: vec![],
            pending: false,
        };
        while let Some(field) = stream.read_field()? {
            match field {
                JitLibrary::GADGET_TYPES_FIELD => stream
                    .gadget_types
                    .push(jit::JitGadgetType::decode(stream.buffer.as_slice())?),
                JitLibrary::PORT_TYPES_FIELD => stream.port_types.push(jit::JitPortType::decode(stream.buffer.as_slice())?),
                JitLibrary::PROGRAM_FIELD => {
                    stream.pending = true;
                    break;
                }
                _ => {}
            }
        }
        Ok(stream)
    }

    /// Return the next serialized `JitInstruction`, or `None` at the end of the library.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed input or types that follow program entries.
    pub fn next_instruction(&mut self) -> Result<Option<&[u8]>> {
        if std::mem::take(&mut self.pending) {
            return Ok(Some(&self.buffer));
        }
        while let Some(field) = self.read_field()? {
            match field {
                JitLibrary::PROGRAM_FIELD => return Ok(Some(&self.buffer)),
                JitLibrary::GADGET_TYPES_FIELD | JitLibrary::PORT_TYPES_FIELD => {
                    return invalid("JitLibrary gadget or port types must precede the program for streaming");
                }
                _ => {}
            }
        }
        Ok(None)
    }

    /// Read one top-level field; length-delimited payloads of interest land in `buffer`.
    fn read_field(&mut self) -> Result<Option<u32>> {
        read_field(&mut self.reader, &mut self.buffer, |field| {
            matches!(
                field,
                JitLibrary::GADGET_TYPES_FIELD | JitLibrary::PORT_TYPES_FIELD | JitLibrary::PROGRAM_FIELD
            )
        })
    }
}

/// Read one top-level protobuf field, keeping length-delimited payloads of
/// `keep` fields in `buffer` and skipping every other payload.
///
/// # Errors
/// Returns an error for truncated input or an unsupported wire type.
pub(crate) fn read_field(reader: &mut impl Read, buffer: &mut Vec<u8>, keep: impl Fn(u32) -> bool) -> Result<Option<u32>> {
    let Some(key) = read_varint(reader)? else {
        return Ok(None);
    };
    let field = u32::try_from(key >> 3).map_err(|_| JitSampleError::Invalid("protobuf field number exceeds u32".into()))?;
    let wire_type = key & 7;
    match wire_type {
        0 => {
            read_varint(reader)?.ok_or_else(truncated)?;
        }
        1 => {
            reader.read_exact(&mut [0; 8])?;
        }
        2 => {
            let length = usize::try_from(read_varint(reader)?.ok_or_else(truncated)?)
                .map_err(|_| JitSampleError::Invalid("field length exceeds usize".into()))?;
            if keep(field) {
                buffer.resize(length, 0);
                reader.read_exact(buffer)?;
            } else {
                let copied = std::io::copy(&mut reader.take(length as u64), &mut std::io::sink())?;
                if copied != length as u64 {
                    return Err(truncated());
                }
            }
        }
        5 => {
            reader.read_exact(&mut [0; 4])?;
        }
        _ => return invalid(format!("unsupported protobuf wire type {wire_type}")),
    }
    Ok(Some(field))
}

fn truncated() -> JitSampleError {
    JitSampleError::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "truncated .deq.jit"))
}

fn read_varint(reader: &mut impl Read) -> Result<Option<u64>> {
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
    invalid("varint is too long")
}

/// The fields of `deq.jit.JitInstruction` needed for sampling; others are skipped.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct StreamedInstruction {
    #[prost(message, optional, tag = "1")]
    pub gadget: Option<StreamedGadget>,
    #[prost(message, optional, tag = "2")]
    pub probability_modifier: Option<bin::ProbabilityModifier>,
}

/// The fields of `deq.bin.Gadget` needed for sampling; metadata stays encoded.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct StreamedGadget {
    #[prost(uint64, tag = "1")]
    pub gtype: u64,
    #[prost(message, repeated, tag = "3")]
    pub connectors: Vec<bin::gadget::Connector>,
    #[prost(uint64, tag = "5")]
    pub gid: u64,
    #[prost(message, optional, tag = "6")]
    pub modifier: Option<bin::GadgetModifier>,
    #[prost(uint64, tag = "7")]
    pub expected_remote_references: u64,
    #[prost(bytes = "vec", tag = "8")]
    pub metadata: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Library preprocessing
// ---------------------------------------------------------------------------

/// Rows of a GF(2) matrix as sorted column lists.
#[derive(Clone, Debug, Default)]
struct SparseRows {
    rows: Vec<Vec<u32>>,
    columns: usize,
}

impl SparseRows {
    fn new(matrix: Option<&util::BitMatrix>, rows: usize, columns: usize, name: &str) -> Result<Self> {
        let mut result = Self {
            rows: vec![vec![]; rows],
            columns,
        };
        if let Some(matrix) = matrix {
            if matrix.i.is_empty() && matrix.rows == 0 && matrix.cols == 0 {
                return Ok(result);
            }
            if matrix.rows as usize != rows || matrix.cols as usize != columns {
                return invalid(format!(
                    "{name} is {}x{}, expected {rows}x{columns}",
                    matrix.rows, matrix.cols
                ));
            }
            result.toggle(matrix)?;
        }
        Ok(result)
    }

    fn toggle(&mut self, matrix: &util::BitMatrix) -> Result<()> {
        if matrix.i.len() != matrix.j.len() {
            return invalid("sparse bit matrix has mismatched coordinates");
        }
        for (&row, &column) in matrix.i.iter().zip(&matrix.j) {
            let (row, column) = (row as usize, column as usize);
            if row >= self.rows.len() || column >= self.columns {
                return invalid("sparse bit matrix entry is out of range");
            }
            let entries = &mut self.rows[row];
            match entries.binary_search(&(column as u32)) {
                Ok(position) => {
                    entries.remove(position);
                }
                Err(position) => entries.insert(position, column as u32),
            }
        }
        Ok(())
    }

    fn modified(&self, modifier: Option<&bin::BitMatrixModifier>) -> Result<Option<Self>> {
        let Some(modifier) = modifier else {
            return Ok(None);
        };
        let mut result = self.clone();
        if let Some(toggle) = &modifier.toggle {
            result.toggle(toggle)?;
        }
        if let Some(overwrite) = &modifier.overwrite {
            result = Self::new(Some(overwrite), self.rows.len(), self.columns, "overwritten matrix")?;
        }
        Ok(Some(result))
    }

    fn row_parity(&self, row: usize, values: &[u8]) -> u8 {
        self.rows[row]
            .iter()
            .fold(0, |parity, &column| parity ^ values[column as usize])
    }
}

#[derive(Clone, Debug, Default)]
struct CheckTerms {
    local: Vec<u32>,
    inputs: Vec<u32>,
    flipped: u8,
}

#[derive(Clone, Debug, Default)]
struct ErrorEffect {
    finished: Vec<u32>,
    unfinished: Vec<u32>,
    readouts: Vec<u32>,
    residual: Vec<u32>,
}

/// One fault: a single independent row, or mutually exclusive linked rows.
#[derive(Clone, Debug)]
struct Event {
    members: Vec<u32>,
    cumulative: Vec<f64>,
    total: f64,
}

/// Back-substitution program for local measurements.
///
/// Constraint `k < finished.len()` is finished check `k`; the rest are
/// readouts. Measurement `j` is either random or the pivot of one reduced
/// constraint, `m[j] = rhs(combination) ^ m[others]`, where every other
/// measurement precedes `j`.
#[derive(Clone, Debug, Default)]
struct SolvePlan {
    steps: Vec<SolveStep>,
    pivot: Vec<bool>,
    others_end: Vec<u32>,
    combination_end: Vec<u32>,
    others: Vec<u32>,
    combinations: Vec<u32>,
    /// Constraint combinations that must have even parity.
    dependencies: Vec<Vec<u32>>,
}

/// One measurement's back-substitution, specialized for the common short forms.
#[derive(Clone, Copy, Debug)]
enum SolveStep {
    Random,
    Constraint(u32),
    ConstraintAndMeasurement(u32, u32),
    General,
}

struct BitRow(Vec<u64>);

impl BitRow {
    fn new(bits: usize) -> Self {
        Self(vec![0; bits.div_ceil(64)])
    }
    fn flip(&mut self, index: usize) {
        self.0[index / 64] ^= 1 << (index % 64);
    }
    fn get(&self, index: usize) -> bool {
        self.0[index / 64] >> (index % 64) & 1 != 0
    }
    fn xor(&mut self, other: &Self) {
        for (word, other) in self.0.iter_mut().zip(&other.0) {
            *word ^= other;
        }
    }
    fn count(&self) -> u32 {
        self.0.iter().map(|word| word.count_ones()).sum()
    }
    fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(index, &word)| {
            (0..64)
                .filter(move |bit| word >> bit & 1 != 0)
                .map(move |bit| index * 64 + bit)
        })
    }
}

impl SolvePlan {
    fn new(measurements: usize, constraints: &[Vec<u32>]) -> Self {
        let mut rows: Vec<(BitRow, BitRow)> = constraints
            .iter()
            .enumerate()
            .map(|(index, local)| {
                let mut variables = BitRow::new(measurements);
                for &column in local {
                    variables.flip(column as usize);
                }
                let mut combination = BitRow::new(constraints.len());
                combination.flip(index);
                (variables, combination)
            })
            .collect();
        let mut used = vec![false; rows.len()];
        let mut pivot_row = vec![usize::MAX; measurements];
        for column in (0..measurements).rev() {
            let Some(chosen) = (0..rows.len())
                .filter(|&row| !used[row] && rows[row].0.get(column))
                .min_by_key(|&row| rows[row].0.count())
            else {
                continue;
            };
            used[chosen] = true;
            pivot_row[column] = chosen;
            let (pivot_variables, pivot_combination) = {
                let (variables, combination) = &rows[chosen];
                (BitRow(variables.0.clone()), BitRow(combination.0.clone()))
            };
            for row in 0..rows.len() {
                if !used[row] && rows[row].0.get(column) {
                    rows[row].0.xor(&pivot_variables);
                    rows[row].1.xor(&pivot_combination);
                }
            }
        }
        let mut plan = Self::default();
        for (column, &row) in pivot_row.iter().enumerate() {
            plan.pivot.push(row != usize::MAX);
            if row != usize::MAX {
                let (variables, combination) = &rows[row];
                plan.others
                    .extend(variables.ones().filter(|&other| other != column).map(|other| other as u32));
                plan.combinations.extend(combination.ones().map(|index| index as u32));
            }
            plan.others_end.push(plan.others.len() as u32);
            plan.combination_end.push(plan.combinations.len() as u32);
        }
        for (row, (_, combination)) in rows.iter().enumerate() {
            if !used[row] {
                plan.dependencies.push(combination.ones().map(|index| index as u32).collect());
            }
        }
        let (mut others_start, mut combination_start) = (0, 0);
        for measurement in 0..measurements {
            let (others_end, combination_end) = (
                plan.others_end[measurement] as usize,
                plan.combination_end[measurement] as usize,
            );
            let others = &plan.others[others_start..others_end];
            let combination = &plan.combinations[combination_start..combination_end];
            plan.steps.push(match (plan.pivot[measurement], others, combination) {
                (false, ..) => SolveStep::Random,
                (true, [], [constraint]) => SolveStep::Constraint(*constraint),
                (true, [other], [constraint]) => SolveStep::ConstraintAndMeasurement(*constraint, *other),
                (true, ..) => SolveStep::General,
            });
            (others_start, combination_start) = (others_end, combination_end);
        }
        plan
    }
}

struct TypePlan {
    name: String,
    num_measurements: usize,
    num_readouts: usize,
    input_virtual_offsets: Vec<usize>,
    num_input_virtual: usize,
    num_input_observables: usize,
    output_virtual: Vec<usize>,
    output_observables: Vec<usize>,
    num_output_observables: usize,
    finished: Vec<CheckTerms>,
    /// `naturally_flipped` of each finished check, the base of its right-hand side.
    finished_constants: Vec<u8>,
    /// `(finished check, input virtual measurement)` terms, flattened.
    finished_inputs: Vec<(u32, u32)>,
    unfinished: Vec<CheckTerms>,
    solve: SolvePlan,
    correction_propagation: SparseRows,
    readout_propagation: SparseRows,
    logical_correction: SparseRows,
    physical_correction: SparseRows,
    errors: Vec<ErrorEffect>,
    error_probabilities: Vec<f64>,
    events: Vec<Event>,
    /// `(global class, events)` pairs.
    classes: Vec<(usize, Vec<u32>)>,
}

struct SamplerLibrary {
    types: HashMap<u64, TypePlan>,
    /// `ln(1 - p)` for each probability class.
    class_log_complements: Vec<f64>,
}

struct PortShape {
    stabilizers: usize,
    observables: usize,
}

impl SamplerLibrary {
    fn new(gadget_types: &[jit::JitGadgetType], port_types: &[jit::JitPortType]) -> Result<Self> {
        let ports: HashMap<u64, PortShape> = port_types
            .iter()
            .map(|port| {
                let base = port
                    .base
                    .as_ref()
                    .ok_or_else(|| JitSampleError::Invalid("port type without base".into()))?;
                Ok((
                    base.ptype,
                    PortShape {
                        stabilizers: port.stabilizers.len(),
                        observables: base.observables.len(),
                    },
                ))
            })
            .collect::<Result<_>>()?;
        let mut classes: HashMap<u64, usize> = HashMap::new();
        let mut class_log_complements = vec![];
        let mut types = HashMap::new();
        for gadget_type in gadget_types {
            let mut plan = TypePlan::new(gadget_type, &ports)?;
            let mut by_class: HashMap<usize, Vec<u32>> = HashMap::new();
            for (index, event) in plan.events.iter().enumerate() {
                let class = *classes.entry(event.total.to_bits()).or_insert_with(|| {
                    class_log_complements.push((-event.total).ln_1p());
                    class_log_complements.len() - 1
                });
                by_class.entry(class).or_default().push(index as u32);
            }
            plan.classes = by_class.into_iter().collect();
            plan.classes.sort_unstable_by_key(|(class, _)| *class);
            let gtype = gadget_type.base.as_ref().unwrap().gtype;
            if types.insert(gtype, plan).is_some() {
                return invalid(format!("duplicate gadget type {gtype}"));
            }
        }
        Ok(Self {
            types,
            class_log_complements,
        })
    }
}

impl TypePlan {
    fn new(gadget_type: &jit::JitGadgetType, ports: &HashMap<u64, PortShape>) -> Result<Self> {
        let base = gadget_type
            .base
            .as_ref()
            .ok_or_else(|| JitSampleError::Invalid("gadget type without base".into()))?;
        let context =
            |message: String| JitSampleError::Invalid(format!("gadget type {} ({}): {message}", base.gtype, base.name));
        let shape = |port: &bin::gadget_type::Port| {
            ports
                .get(&port.ptype)
                .ok_or_else(|| context(format!("unknown port type {}", port.ptype)))
        };
        let mut input_virtual_offsets = vec![];
        let (mut num_input_virtual, mut num_input_observables) = (0, 0);
        for port in &base.inputs {
            let port = shape(port)?;
            input_virtual_offsets.push(num_input_virtual);
            num_input_virtual += port.stabilizers;
            num_input_observables += port.observables;
        }
        let mut output_virtual = vec![];
        let mut output_observables = vec![];
        for port in &base.outputs {
            let port = shape(port)?;
            output_virtual.push(port.stabilizers);
            output_observables.push(port.observables);
        }
        let num_output_observables: usize = output_observables.iter().sum();
        let num_measurements = base.measurements.len();
        let num_readouts = base.readouts.len();
        let terms = |check: &jit::jit_gadget_type::Check| -> Result<CheckTerms> {
            let mut terms = CheckTerms {
                flipped: u8::from(check.base.as_ref().is_some_and(|base| base.naturally_flipped)),
                ..CheckTerms::default()
            };
            for measurement in &check.measurements {
                let index = measurement.measurement_index as usize;
                if let Some(port) = measurement.input_port {
                    let port = port as usize;
                    let Some(&offset) = input_virtual_offsets.get(port) else {
                        return Err(context(format!("check refers to missing input port {port}")));
                    };
                    let end = input_virtual_offsets.get(port + 1).copied().unwrap_or(num_input_virtual);
                    if offset + index >= end {
                        return Err(context("check refers to a missing input stabilizer".into()));
                    }
                    toggle_term(&mut terms.inputs, (offset + index) as u32);
                } else {
                    if index >= num_measurements {
                        return Err(context("check refers to a missing measurement".into()));
                    }
                    toggle_term(&mut terms.local, index as u32);
                }
            }
            Ok(terms)
        };
        let finished: Vec<CheckTerms> = gadget_type.finished_checks.iter().map(terms).collect::<Result<_>>()?;
        let unfinished: Vec<CheckTerms> = gadget_type.unfinished_checks.iter().map(terms).collect::<Result<_>>()?;
        if unfinished.len() != output_virtual.iter().sum::<usize>() {
            return Err(context("unfinished checks do not match output stabilizers".into()));
        }
        let mut constraints: Vec<Vec<u32>> = finished.iter().map(|check| check.local.clone()).collect();
        for readout in &base.readouts {
            let mut local = vec![];
            for &index in &readout.measurement_indices {
                if index as usize >= num_measurements {
                    return Err(context("readout refers to a missing measurement".into()));
                }
                toggle_term(&mut local, index as u32);
            }
            constraints.push(local);
        }
        let solve = SolvePlan::new(num_measurements, &constraints);
        let matrix = |matrix: &Option<util::BitMatrix>, rows: usize, columns: usize, name: &str| {
            SparseRows::new(matrix.as_ref(), rows, columns, name).map_err(|error| context(error.to_string()))
        };
        let correction_propagation = matrix(
            &base.correction_propagation,
            num_output_observables,
            num_input_observables + 1,
            "correction_propagation",
        )?;
        let readout_propagation = matrix(
            &base.readout_propagation,
            num_readouts,
            num_input_observables + 1,
            "readout_propagation",
        )?;
        let logical_correction = matrix(
            &base.logical_correction,
            num_output_observables,
            num_readouts,
            "logical_correction",
        )?;
        let physical_correction = matrix(
            &base.physical_correction,
            num_output_observables,
            num_measurements,
            "physical_correction",
        )?;

        let mut errors = vec![];
        let mut error_probabilities = vec![];
        let mut next = vec![None; gadget_type.errors.len()];
        let mut is_linked_target = vec![false; gadget_type.errors.len()];
        for (index, error) in gadget_type.errors.iter().enumerate() {
            let error_base = error.base.as_ref();
            let effect = ErrorEffect {
                finished: error.finished_checks.iter().map(|&check| check as u32).collect(),
                unfinished: error.unfinished_checks.iter().map(|&check| check as u32).collect(),
                readouts: error_base
                    .map(|base| base.readout_flips.iter().map(|&r| r as u32).collect())
                    .unwrap_or_default(),
                residual: error_base
                    .map(|base| base.residual.iter().map(|&r| r as u32).collect())
                    .unwrap_or_default(),
            };
            if effect.finished.iter().any(|&check| check as usize >= finished.len())
                || effect.unfinished.iter().any(|&check| check as usize >= unfinished.len())
                || effect.readouts.iter().any(|&readout| readout as usize >= num_readouts)
                || effect
                    .residual
                    .iter()
                    .any(|&column| column as usize >= num_output_observables)
            {
                return Err(context(format!(
                    "error {index} refers to a missing check, readout, or observable"
                )));
            }
            errors.push(effect);
            let probability = error_base.map_or(0.0, |base| base.probability);
            if !(0.0..=1.0).contains(&probability) {
                return Err(context(format!("error {index} has probability {probability} outside [0, 1]")));
            }
            error_probabilities.push(probability);
            if let Some(link) = error_base
                .and_then(|base| base.metadata.as_ref())
                .and_then(|metadata| metadata.fields.get(EXCLUSIVE_LINK_KEY))
            {
                let Some(prost_types::value::Kind::NumberValue(target)) = link.kind else {
                    return Err(context(format!("error {index} has a non-numeric \"co\" link")));
                };
                if target.fract() != 0.0 || target <= index as f64 || target >= gadget_type.errors.len() as f64 {
                    return Err(context(format!("error {index} must link forward to an existing error")));
                }
                let target = target as usize;
                if std::mem::replace(&mut is_linked_target[target], true) {
                    return Err(context(format!("error {target} is linked from more than one error")));
                }
                next[index] = Some(target);
            }
        }
        let mut events = vec![];
        for head in (0..errors.len()).filter(|&index| !is_linked_target[index]) {
            let mut members = vec![];
            let mut cumulative = vec![];
            let mut total = 0.0;
            let mut current = Some(head);
            while let Some(index) = current {
                total += error_probabilities[index];
                members.push(index as u32);
                cumulative.push(total);
                current = next[index];
            }
            if total > 1.0 + 1e-9 {
                return Err(context(format!(
                    "exclusive errors starting at {head} have total probability {total}"
                )));
            }
            if total > 0.0 {
                events.push(Event {
                    members,
                    cumulative,
                    total: total.min(1.0),
                });
            }
        }
        let finished_constants = finished.iter().map(|check| check.flipped).collect();
        let finished_inputs = finished
            .iter()
            .enumerate()
            .flat_map(|(index, check)| check.inputs.iter().map(move |&input| (index as u32, input)))
            .collect();
        Ok(Self {
            name: base.name.clone(),
            num_measurements,
            num_readouts,
            input_virtual_offsets,
            num_input_virtual,
            num_input_observables,
            output_virtual,
            output_observables,
            num_output_observables,
            finished,
            finished_constants,
            finished_inputs,
            unfinished,
            solve,
            correction_propagation,
            readout_propagation,
            logical_correction,
            physical_correction,
            errors,
            error_probabilities,
            events,
            classes: vec![],
        })
    }
}

fn toggle_term(terms: &mut Vec<u32>, index: u32) {
    if let Some(position) = terms.iter().position(|&term| term == index) {
        terms.swap_remove(position);
    } else {
        terms.push(index);
    }
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

struct PortState {
    virtual_values: Vec<u8>,
    observables: Vec<u8>,
}

struct RetainedReadouts {
    remaining: u64,
    values: Vec<u8>,
}

struct Coins {
    word: u64,
    remaining: u32,
}

impl Coins {
    fn flip(&mut self, rng: &mut Xoshiro256PlusPlus) -> u8 {
        if self.remaining == 0 {
            self.word = rng.next_u64();
            self.remaining = 64;
        }
        let bit = (self.word & 1) as u8;
        self.word >>= 1;
        self.remaining -= 1;
        bit
    }
}

fn uniform(rng: &mut Xoshiro256PlusPlus) -> f64 {
    (rng.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
}

/// Failures before the next success of a Bernoulli(p) sequence with `ln(1 - p)`.
fn geometric(rng: &mut Xoshiro256PlusPlus, log_complement: f64) -> u64 {
    if log_complement == f64::NEG_INFINITY {
        return 0;
    }
    let draw = ((1.0 - uniform(rng)).ln() / log_complement).floor();
    if draw >= 4.0e18 { u64::MAX / 2 } else { draw as u64 }
}

struct ShotSampler<'a> {
    library: &'a SamplerLibrary,
    rng: &'a mut Xoshiro256PlusPlus,
    coins: Coins,
    /// Draws free bits separately from errors, so fixing the gauge leaves the
    /// sampled errors of a seed unchanged.
    coin_rng: Xoshiro256PlusPlus,
    fixed_gauge: bool,
    countdowns: Vec<u64>,
    ports: HashMap<(u64, u64), PortState>,
    retained: HashMap<u64, RetainedReadouts>,
    readout_values: Vec<u64>,
    gadgets: u64,
    measurements: u64,
    readouts: u64,
    errors: u64,
    // Scratch buffers reused across gadgets.
    unfinished_flips: Vec<u8>,
    readout_flips: Vec<u8>,
    residual_flips: Vec<u8>,
    input_virtual: Vec<u8>,
    input_observables: Vec<u8>,
    readout_values_local: Vec<u8>,
    right_hand_side: Vec<u8>,
    measured: Vec<u8>,
    fired: Vec<u32>,
}

impl<'a> ShotSampler<'a> {
    fn new(library: &'a SamplerLibrary, rng: &'a mut Xoshiro256PlusPlus, fixed_gauge: bool) -> Self {
        let coin_rng = Xoshiro256PlusPlus::seed_from_u64(rng.next_u64());
        let countdowns = library
            .class_log_complements
            .iter()
            .map(|&log_complement| geometric(rng, log_complement))
            .collect();
        Self {
            library,
            rng,
            coins: Coins { word: 0, remaining: 0 },
            coin_rng,
            fixed_gauge,
            countdowns,
            ports: HashMap::new(),
            retained: HashMap::new(),
            readout_values: vec![],
            gadgets: 0,
            measurements: 0,
            readouts: 0,
            errors: 0,
            unfinished_flips: vec![],
            readout_flips: vec![],
            residual_flips: vec![],
            input_virtual: vec![],
            input_observables: vec![],
            readout_values_local: vec![],
            right_hand_side: vec![],
            measured: vec![],
            fired: vec![],
        }
    }

    /// A measurement or readout value left free by the checks and assertions.
    fn free_bit(&mut self) -> u8 {
        if self.fixed_gauge {
            0
        } else {
            self.coins.flip(&mut self.coin_rng)
        }
    }

    fn readout_value(&self, index: u64) -> u8 {
        (self.readout_values[(index / 64) as usize] >> (index % 64) & 1) as u8
    }

    fn push_readout_value(&mut self, value: u8) {
        if self.readouts.is_multiple_of(64) {
            self.readout_values.push(0);
        }
        *self.readout_values.last_mut().unwrap() |= u64::from(value) << (self.readouts % 64);
        self.readouts += 1;
    }

    fn sample_errors(&mut self, plan: &TypePlan, modifier: Option<&bin::ProbabilityModifier>) -> Result<()> {
        self.fired.clear();
        if let Some(modifier) = modifier {
            let mut probabilities = plan.error_probabilities.clone();
            if !modifier.probabilities.is_empty() {
                if modifier.probabilities.len() != probabilities.len() {
                    return invalid(format!("probability modifier for {} has the wrong length", plan.name));
                }
                probabilities.clone_from(&modifier.probabilities);
            }
            for (&index, &probability) in modifier.sparse_indices.iter().zip(&modifier.sparse_probabilities) {
                *probabilities
                    .get_mut(index as usize)
                    .ok_or_else(|| JitSampleError::Invalid("sparse probability index out of range".into()))? = probability;
            }
            for event in &plan.events {
                let total: f64 = event.members.iter().map(|&member| probabilities[member as usize]).sum();
                let draw = uniform(self.rng);
                if draw < total {
                    let mut cumulative = 0.0;
                    let chosen = event.members.iter().copied().find(|&member| {
                        cumulative += probabilities[member as usize];
                        draw < cumulative
                    });
                    self.fired.push(chosen.unwrap_or(*event.members.last().unwrap()));
                }
            }
            return Ok(());
        }
        for (class, events) in &plan.classes {
            let count = events.len() as u64;
            let mut position = self.countdowns[*class];
            while position < count {
                let event = &plan.events[events[position as usize] as usize];
                let member = if event.members.len() == 1 {
                    event.members[0]
                } else {
                    let draw = uniform(self.rng) * event.total;
                    let chosen = event.cumulative.iter().position(|&cumulative| draw < cumulative);
                    event.members[chosen.unwrap_or(event.members.len() - 1)]
                };
                self.fired.push(member);
                position += 1 + geometric(self.rng, self.library.class_log_complements[*class]);
            }
            self.countdowns[*class] = position - count;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn process(&mut self, instruction: &StreamedInstruction, writer: &mut BitWriter<impl Write>) -> Result<()> {
        let gadget = instruction
            .gadget
            .as_ref()
            .ok_or_else(|| JitSampleError::Invalid("JIT instruction without gadget".into()))?;
        self.gadgets += 1;
        let gid = if gadget.gid == 0 { self.gadgets } else { gadget.gid };
        let library = self.library;
        let plan = library
            .types
            .get(&gadget.gtype)
            .ok_or_else(|| JitSampleError::Invalid(format!("gid {gid} uses unknown gadget type {}", gadget.gtype)))?;
        let fail = |message: String| JitSampleError::Invalid(format!("gid {gid} ({}): {message}", plan.name));
        if gadget.connectors.len() != plan.input_virtual_offsets.len() {
            return Err(fail("connector count differs from input ports".into()));
        }

        self.input_virtual.clear();
        self.input_observables.clear();
        for connector in &gadget.connectors {
            let state = self.ports.remove(&(connector.gid, connector.port)).ok_or_else(|| {
                fail(format!(
                    "input gid {} port {} is unknown or already consumed",
                    connector.gid, connector.port
                ))
            })?;
            self.input_virtual.extend_from_slice(&state.virtual_values);
            self.input_observables.extend_from_slice(&state.observables);
        }
        if self.input_virtual.len() != plan.num_input_virtual || self.input_observables.len() != plan.num_input_observables {
            return Err(fail("connected port types differ from the gadget's input ports".into()));
        }
        self.input_observables.push(1);

        self.sample_errors(plan, instruction.probability_modifier.as_ref())?;
        self.errors += self.fired.len() as u64;
        let finished_count = plan.finished.len();
        self.right_hand_side.clear();
        self.right_hand_side.extend_from_slice(&plan.finished_constants);
        self.right_hand_side.resize(finished_count + plan.num_readouts, 0);
        for &(check, input) in &plan.finished_inputs {
            self.right_hand_side[check as usize] ^= self.input_virtual[input as usize];
        }
        reset(&mut self.unfinished_flips, plan.unfinished.len());
        reset(&mut self.readout_flips, plan.num_readouts);
        reset(&mut self.residual_flips, plan.num_output_observables);
        for &error in &self.fired {
            let effect = &plan.errors[error as usize];
            effect
                .finished
                .iter()
                .for_each(|&check| self.right_hand_side[check as usize] ^= 1);
            effect
                .unfinished
                .iter()
                .for_each(|&check| self.unfinished_flips[check as usize] ^= 1);
            effect
                .readouts
                .iter()
                .for_each(|&readout| self.readout_flips[readout as usize] ^= 1);
            effect
                .residual
                .iter()
                .for_each(|&column| self.residual_flips[column as usize] ^= 1);
        }

        let modifier = gadget.modifier.as_ref();
        let modified = |matrix: &SparseRows, field: Option<&bin::BitMatrixModifier>| matrix.modified(field);
        let correction_propagation = modified(
            &plan.correction_propagation,
            modifier.and_then(|modifier| modifier.correction_propagation_mod.as_ref()),
        )?;
        let readout_propagation = modified(
            &plan.readout_propagation,
            modifier.and_then(|modifier| modifier.readout_propagation_mod.as_ref()),
        )?;
        let logical_correction = modified(
            &plan.logical_correction,
            modifier.and_then(|modifier| modifier.logical_correction_mod.as_ref()),
        )?;
        let physical_correction = modified(
            &plan.physical_correction,
            modifier.and_then(|modifier| modifier.physical_correction_mod.as_ref()),
        )?;
        let correction_propagation = correction_propagation.as_ref().unwrap_or(&plan.correction_propagation);
        let readout_propagation = readout_propagation.as_ref().unwrap_or(&plan.readout_propagation);
        let logical_correction = logical_correction.as_ref().unwrap_or(&plan.logical_correction);
        let physical_correction = physical_correction.as_ref().unwrap_or(&plan.physical_correction);

        let first_readout = self.readouts;
        let assertions = parse_assertions(&gadget.metadata, first_readout, plan.num_readouts as u64).map_err(fail)?;
        self.readout_values_local.clear();
        for readout in 0..plan.num_readouts {
            let global = first_readout + readout as u64;
            let value = if let Some((_, others, expected)) = assertions.iter().find(|(pivot, ..)| *pivot == global) {
                others.iter().fold(u8::from(*expected), |parity, &other| {
                    parity
                        ^ match other.checked_sub(first_readout) {
                            Some(local) => self.readout_values_local[local as usize],
                            None => self.readout_value(other),
                        }
                })
            } else {
                self.free_bit()
            };
            self.readout_values_local.push(value);
        }
        for readout in 0..plan.num_readouts {
            let value = self.readout_values_local[readout];
            self.push_readout_value(value);
        }

        for readout in 0..plan.num_readouts {
            self.right_hand_side[finished_count + readout] = self.readout_values_local[readout]
                ^ self.readout_flips[readout]
                ^ readout_propagation.row_parity(readout, &self.input_observables);
        }
        for dependency in &plan.solve.dependencies {
            if dependency
                .iter()
                .fold(0, |parity, &index| parity ^ self.right_hand_side[index as usize])
                != 0
            {
                return Err(fail(
                    "redundant checks or readouts cannot satisfy the sampled errors and assertions".into(),
                ));
            }
        }

        let solve = &plan.solve;
        reset(&mut self.measured, plan.num_measurements);
        for (measurement, step) in solve.steps.iter().enumerate() {
            let value = match *step {
                SolveStep::Random => self.free_bit(),
                SolveStep::Constraint(constraint) => self.right_hand_side[constraint as usize],
                SolveStep::ConstraintAndMeasurement(constraint, other) => {
                    self.right_hand_side[constraint as usize] ^ self.measured[other as usize]
                }
                SolveStep::General => {
                    let others_start = measurement
                        .checked_sub(1)
                        .map_or(0, |previous| solve.others_end[previous] as usize);
                    let combination_start = measurement
                        .checked_sub(1)
                        .map_or(0, |previous| solve.combination_end[previous] as usize);
                    let others = &solve.others[others_start..solve.others_end[measurement] as usize];
                    let combination = &solve.combinations[combination_start..solve.combination_end[measurement] as usize];
                    others.iter().fold(0, |value, &other| value ^ self.measured[other as usize])
                        ^ combination
                            .iter()
                            .fold(0, |value, &index| value ^ self.right_hand_side[index as usize])
                }
            };
            self.measured[measurement] = value;
        }
        writer.write_values(&self.measured)?;
        self.measurements += plan.num_measurements as u64;

        let mut remote_values = vec![];
        if let Some(remote) = modifier.and_then(|modifier| modifier.remote_conditional_correction.as_ref()) {
            for reference in &remote.remote_readouts {
                let retained = self
                    .retained
                    .get(&reference.gid)
                    .ok_or_else(|| fail(format!("remote readout source gid {} is not retained", reference.gid)))?;
                let value = *retained
                    .values
                    .get(reference.readout_index as usize)
                    .ok_or_else(|| fail("remote readout index is out of range".into()))?;
                remote_values.push(value);
            }
            let mut sources: Vec<u64> = remote.remote_readouts.iter().map(|reference| reference.gid).collect();
            sources.sort_unstable();
            sources.dedup();
            for source in sources {
                let retained = self.retained.get_mut(&source).unwrap();
                retained.remaining = retained.remaining.saturating_sub(1);
                if retained.remaining == 0 {
                    self.retained.remove(&source);
                }
            }
        }
        let remote_correction = modifier
            .and_then(|modifier| modifier.remote_conditional_correction.as_ref())
            .map(|remote| {
                SparseRows::new(
                    remote.correction.as_ref(),
                    plan.num_output_observables,
                    remote_values.len(),
                    "remote correction",
                )
            })
            .transpose()
            .map_err(|error| fail(error.to_string()))?;

        let mut virtual_start = 0;
        let mut observable_start = 0;
        for (port, (&stabilizers, &observable_count)) in plan.output_virtual.iter().zip(&plan.output_observables).enumerate()
        {
            let virtual_values = (virtual_start..virtual_start + stabilizers)
                .map(|index| {
                    let check = &plan.unfinished[index];
                    let local = check.local.iter().fold(0, |parity, &m| parity ^ self.measured[m as usize]);
                    let inputs = check
                        .inputs
                        .iter()
                        .fold(0, |parity, &input| parity ^ self.input_virtual[input as usize]);
                    local ^ inputs ^ check.flipped ^ self.unfinished_flips[index]
                })
                .collect();
            let observables = (observable_start..observable_start + observable_count)
                .map(|row| {
                    correction_propagation.row_parity(row, &self.input_observables)
                        ^ physical_correction.row_parity(row, &self.measured)
                        ^ logical_correction.row_parity(row, &self.readout_values_local)
                        ^ remote_correction
                            .as_ref()
                            .map_or(0, |matrix| matrix.row_parity(row, &remote_values))
                        ^ self.residual_flips[row]
                })
                .collect();
            self.ports.insert(
                (gid, port as u64),
                PortState {
                    virtual_values,
                    observables,
                },
            );
            virtual_start += stabilizers;
            observable_start += observable_count;
        }
        if gadget.expected_remote_references > 0 && plan.num_readouts > 0 {
            self.retained.insert(
                gid,
                RetainedReadouts {
                    remaining: gadget.expected_remote_references,
                    values: self.readout_values_local.clone(),
                },
            );
        }
        Ok(())
    }
}

fn reset(buffer: &mut Vec<u8>, length: usize) {
    buffer.clear();
    buffer.resize(length, 0);
}

/// Read the `ASSERT_EQ` rows `(readouts, value)` stored in gadget metadata.
///
/// # Errors
///
/// Returns an error when the `assertions` entry is malformed.
pub fn assertion_rows(metadata: &prost_types::Struct) -> std::result::Result<Vec<(Vec<u64>, bool)>, String> {
    use prost_types::value::Kind;
    let Some(value) = metadata.fields.get(ASSERTIONS_KEY) else {
        return Ok(vec![]);
    };
    let Some(Kind::ListValue(rows)) = &value.kind else {
        return Err("\"assertions\" metadata must be a list".into());
    };
    rows.values
        .iter()
        .map(|row| {
            let Some(Kind::StructValue(row)) = &row.kind else {
                return Err("each assertion must be an object".to_string());
            };
            let Some(Kind::BoolValue(expected)) = row.fields.get("value").and_then(|value| value.kind.clone()) else {
                return Err("assertion \"value\" must be a boolean".into());
            };
            let Some(Kind::ListValue(indices)) = row.fields.get("readouts").and_then(|value| value.kind.clone()) else {
                return Err("assertion \"readouts\" must be a list".into());
            };
            let indices = indices
                .values
                .iter()
                .map(|index| match index.kind {
                    Some(Kind::NumberValue(number)) if number >= 0.0 && number.fract() == 0.0 => Ok(number as u64),
                    _ => Err("assertion readouts must be nonnegative integers".to_string()),
                })
                .collect::<std::result::Result<_, _>>()?;
            Ok((indices, expected))
        })
        .collect()
}

/// Parse `(pivot, other readouts, value)` rows whose pivot lies in this gadget.
fn parse_assertions(
    metadata: &[u8],
    first_readout: u64,
    readouts: u64,
) -> std::result::Result<Vec<(u64, Vec<u64>, bool)>, String> {
    if metadata.is_empty()
        || !metadata
            .windows(ASSERTIONS_KEY.len())
            .any(|window| window == ASSERTIONS_KEY.as_bytes())
    {
        return Ok(vec![]);
    }
    let metadata = prost_types::Struct::decode(metadata).map_err(|error| format!("invalid gadget metadata: {error}"))?;
    let mut result: Vec<(u64, Vec<u64>, bool)> = vec![];
    for (mut indices, expected) in assertion_rows(&metadata)? {
        indices.sort_unstable();
        let Some(pivot) = indices.pop() else {
            if expected {
                return Err("the PROGRAM assertions contradict each other".into());
            }
            continue;
        };
        if pivot < first_readout || pivot >= first_readout + readouts {
            return Err(format!("assertion pivot readout {pivot} is not produced by this gadget"));
        }
        if indices.windows(2).any(|pair| pair[0] == pair[1]) || indices.last() == Some(&pivot) {
            return Err("assertion readouts must be distinct".into());
        }
        if result.iter().any(|(other, ..)| *other == pivot) {
            return Err(format!("readout {pivot} is the pivot of more than one assertion"));
        }
        result.push((pivot, indices, expected));
    }
    Ok(result)
}

/// Write bits in Stim's `b8` order: LSB-first within each byte.
struct BitWriter<W: Write> {
    writer: W,
    accumulator: u64,
    bits: u32,
    bytes: u64,
}

impl<W: Write> BitWriter<W> {
    fn new(writer: W) -> Self {
        Self {
            writer,
            accumulator: 0,
            bits: 0,
            bytes: 0,
        }
    }

    #[inline]
    fn push(&mut self, value: u8) -> Result<()> {
        self.accumulator |= u64::from(value) << self.bits;
        self.bits += 1;
        if self.bits == 64 {
            self.writer.write_all(&self.accumulator.to_le_bytes())?;
            self.bytes += 8;
            self.accumulator = 0;
            self.bits = 0;
        }
        Ok(())
    }

    /// Append up to 8 bits held in the low bits of `value`.
    #[inline]
    fn push_chunk(&mut self, value: u64, count: u32) -> Result<()> {
        self.accumulator |= value << self.bits;
        let total = self.bits + count;
        if total >= 64 {
            self.writer.write_all(&self.accumulator.to_le_bytes())?;
            self.bytes += 8;
            self.accumulator = value >> (64 - self.bits);
            self.bits = total - 64;
        } else {
            self.bits = total;
        }
        Ok(())
    }

    /// Append 0/1 values in order, eight at a time.
    fn write_values(&mut self, values: &[u8]) -> Result<()> {
        let mut chunks = values.chunks_exact(8);
        for chunk in &mut chunks {
            let byte = chunk
                .iter()
                .enumerate()
                .fold(0_u64, |byte, (index, &value)| byte | (u64::from(value) << index));
            self.push_chunk(byte, 8)?;
        }
        chunks.remainder().iter().try_for_each(|&value| self.push(value))
    }

    #[cfg(test)]
    fn write_bits(&mut self, values: &[u8]) -> Result<()> {
        self.write_values(values)
    }

    fn pad_to_byte(&mut self) -> Result<()> {
        let bytes = self.bits.div_ceil(8) as usize;
        self.writer.write_all(&self.accumulator.to_le_bytes()[..bytes])?;
        self.bytes += bytes as u64;
        self.accumulator = 0;
        self.bits = 0;
        Ok(())
    }

    fn finish(mut self) -> Result<u64> {
        self.pad_to_byte()?;
        self.writer.flush()?;
        Ok(self.bytes)
    }
}

impl JitSampleSummary {
    #[must_use]
    pub fn to_json(&self, seed: u64) -> serde_json::Value {
        serde_json::json!({
            "seed": seed,
            "shots": self.shots,
            "gadgets_per_shot": self.gadgets_per_shot,
            "measurements_per_shot": self.measurements_per_shot,
            "readouts_per_shot": self.readouts_per_shot,
            "errors": self.errors,
            "bytes_written": self.bytes_written,
            "stored_bytes": self.stored_bytes,
        })
    }
}

/// Sample a `.deq.jit` program to a Stim `b8` file; see [`sample_jit_file`].
///
/// Returns a dict with the seed and the counts in [`JitSampleSummary`].
#[cfg(feature = "python_binding")]
#[pyo3::pyfunction]
#[pyo3(name = "sample_jit", signature = (jit_path, output_path, *, seed = None, shots = 1, fixed_gauge = false))]
pub fn py_sample_jit(
    py: pyo3::Python<'_>,
    jit_path: std::path::PathBuf,
    output_path: std::path::PathBuf,
    seed: Option<u64>,
    shots: u64,
    fixed_gauge: bool,
) -> pyo3::PyResult<std::collections::BTreeMap<&'static str, u64>> {
    let seed = seed.unwrap_or_else(|| rand::rng().next_u64());
    let options = JitSampleOptions {
        seed,
        shots,
        fixed_gauge,
    };
    let summary = py
        .detach(|| sample_jit_file(&jit_path, &output_path, &options))
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    Ok([
        ("seed", seed),
        ("shots", summary.shots),
        ("gadgets_per_shot", summary.gadgets_per_shot),
        ("measurements_per_shot", summary.measurements_per_shot),
        ("readouts_per_shot", summary.readouts_per_shot),
        ("errors", summary.errors),
        ("bytes_written", summary.bytes_written),
        ("stored_bytes", summary.stored_bytes),
    ]
    .into_iter()
    .collect())
}

#[cfg(test)]
#[path = "../../tests/unit/jit_sampler_test.rs"]
mod tests;
