//! Consecutive shots of a Stim `b8` measurement stream, read ahead by a
//! background thread so that decoding clients replay files of any size.
//!
//! The stream is a file or FIFO, decompressed when its name ends in `.gz`
//! (see [`crate::jit::sampler::open_sample_file`]). Bits are repacked
//! most-significant-bit first, like runtime bit vectors, and each shot starts
//! on a byte boundary.

use crate::util::BitVector;
use std::io::Read;
use std::path::Path;
use std::sync::mpsc;

/// Bytes read ahead unless a client chooses otherwise, 64 MiB: a few seconds
/// of samples for wide programs.
pub const DEFAULT_READ_AHEAD: usize = 64 << 20;

pub struct SampleStream {
    chunks: mpsc::Receiver<Result<Vec<u8>, String>>,
    /// Consumed chunks, returned for the reader to fill again: freeing a
    /// chunk of this size returns its pages to the system at once, and the
    /// TLB flush that follows stalled the client for milliseconds.
    spare: mpsc::Sender<Vec<u8>>,
    buffer: Vec<u8>,
    bit: usize,
    ended: bool,
}

impl SampleStream {
    const CHUNK: usize = 8 << 20;

    /// Start reading `path` ahead by about `buffer_bytes`, on a thread bound
    /// to `cpus` if given.
    ///
    /// Keep the read-ahead to a few seconds of samples: chunks buffered for
    /// long may be paged out on a host under memory pressure, stalling the
    /// client when it reads them.
    ///
    /// # Errors
    /// Fails if the file cannot be opened or the thread cannot start.
    pub fn open(path: &Path, buffer_bytes: usize, cpus: Option<Vec<usize>>) -> Result<Self, String> {
        let mut file =
            crate::jit::sampler::open_sample_file(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let (sender, chunks) = mpsc::sync_channel(Self::read_ahead_chunks(buffer_bytes));
        let (spare, spares) = mpsc::channel::<Vec<u8>>();
        std::thread::Builder::new()
            .name("deq-samples".into())
            .spawn(move || {
                if let Some(cpus) = &cpus
                    && let Err(error) = crate::misc::topology::bind_current_thread(cpus)
                {
                    let _ = sender.send(Err(error.to_string()));
                    return;
                }
                loop {
                    let mut chunk = spares.try_recv().unwrap_or_default();
                    chunk.resize(Self::CHUNK, 0);
                    let filled = match read_chunk(&mut file, &mut chunk) {
                        Ok(filled) => filled,
                        Err(error) => {
                            let _ = sender.send(Err(error.to_string()));
                            return;
                        }
                    };
                    chunk.truncate(filled);
                    // b8 stores the first measurement of each byte in its least significant bit.
                    for byte in &mut chunk {
                        *byte = byte.reverse_bits();
                    }
                    let ended = filled == 0;
                    if sender.send(Ok(chunk)).is_err() || ended {
                        return;
                    }
                }
            })
            .map_err(|error| error.to_string())?;
        Ok(Self {
            chunks,
            spare,
            buffer: Vec::new(),
            bit: 0,
            ended: false,
        })
    }

    /// Chunks buffered between the reader and the client for about
    /// `buffer_bytes` of read-ahead.
    fn read_ahead_chunks(buffer_bytes: usize) -> usize {
        (buffer_bytes / Self::CHUNK).max(2)
    }

    /// Replace the buffer with the next chunk; `false` at the end of the
    /// stream. Chunks are swapped in rather than copied, so the client does
    /// not stall on copying megabytes.
    fn fill(&mut self) -> Result<bool, String> {
        if self.ended {
            return Ok(false);
        }
        let chunk = self.chunks.recv().map_err(|_| "the sample reader stopped".to_string())??;
        self.ended = chunk.is_empty();
        self.bit = self.bit.saturating_sub(self.buffer.len() * 8);
        let consumed = std::mem::replace(&mut self.buffer, chunk);
        let _ = self.spare.send(consumed);
        Ok(!self.ended)
    }

    /// The next `length` measurements.
    ///
    /// # Errors
    /// Fails if the stream ends first or cannot be read.
    pub fn take(&mut self, length: usize) -> Result<BitVector, String> {
        let available = (self.buffer.len() * 8).saturating_sub(self.bit);
        if length <= available {
            let bits = crate::misc::bit_vector::slice_bytes(&self.buffer, self.bit, length);
            self.bit += length;
            return Ok(bits);
        }
        let mut bits = crate::misc::bit_vector::slice_bytes(&self.buffer, self.bit, available);
        let mut missing = length - available;
        while missing > 0 {
            if !self.fill()? {
                return Err("the sample stream ended before the program".into());
            }
            let count = missing.min(self.buffer.len() * 8);
            crate::misc::bit_vector::append(&mut bits, &crate::misc::bit_vector::slice_bytes(&self.buffer, 0, count));
            self.bit = count;
            missing -= count;
        }
        Ok(bits)
    }

    /// Skip the current shot's padding to the next byte.
    pub fn end_shot(&mut self) {
        self.bit = self.bit.div_ceil(8) * 8;
    }

    /// Whether no measurement follows the current position.
    ///
    /// # Errors
    /// Fails if the stream cannot be read.
    pub fn finished(&mut self) -> Result<bool, String> {
        while self.buffer.len() * 8 <= self.bit {
            if !self.fill()? {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Fill `chunk` from `reader` until it is full or the reader ends, retrying
/// interrupted reads; returns the bytes read.
fn read_chunk(reader: &mut impl Read, chunk: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < chunk.len() {
        match reader.read(&mut chunk[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(filled)
}

#[cfg(all(test, feature = "simulator"))]
#[path = "../../tests/unit/sample_stream_test.rs"]
mod tests;
