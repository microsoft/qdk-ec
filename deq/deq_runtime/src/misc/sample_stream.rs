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

/// MiB read ahead unless a client chooses otherwise: a few seconds of samples
/// for wide programs.
pub const DEFAULT_READ_AHEAD_MIB: usize = 64;

pub struct SampleStream {
    chunks: mpsc::Receiver<Result<Vec<u8>, String>>,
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
        let (sender, chunks) = mpsc::sync_channel((buffer_bytes / Self::CHUNK).max(2));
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
                    let mut chunk = vec![0; Self::CHUNK];
                    let mut filled = 0;
                    while filled < chunk.len() {
                        match file.read(&mut chunk[filled..]) {
                            Ok(0) => break,
                            Ok(read) => filled += read,
                            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                            Err(error) => {
                                let _ = sender.send(Err(error.to_string()));
                                return;
                            }
                        }
                    }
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
            buffer: Vec::new(),
            bit: 0,
            ended: false,
        })
    }

    /// Read the next chunk into the buffer; `false` at the end of the stream.
    fn fill(&mut self) -> Result<bool, String> {
        let consumed = self.bit / 8;
        if consumed > Self::CHUNK {
            self.buffer.drain(..consumed);
            self.bit -= consumed * 8;
        }
        if self.ended {
            return Ok(false);
        }
        let chunk = self.chunks.recv().map_err(|_| "the sample reader stopped".to_string())??;
        self.ended = chunk.is_empty();
        self.buffer.extend_from_slice(&chunk);
        Ok(!self.ended)
    }

    /// The next `length` measurements.
    ///
    /// # Errors
    /// Fails if the stream ends first or cannot be read.
    pub fn take(&mut self, length: usize) -> Result<BitVector, String> {
        while self.buffer.len() < (self.bit + length).div_ceil(8) {
            if !self.fill()? {
                return Err("the sample stream ended before the program".into());
            }
        }
        let bits = crate::misc::bit_vector::slice_bytes(&self.buffer, self.bit, length);
        self.bit += length;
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
                return Ok(self.buffer.len() * 8 <= self.bit);
            }
        }
        Ok(false)
    }
}

#[cfg(all(test, feature = "simulator"))]
#[path = "../../tests/unit/sample_stream_test.rs"]
mod tests;
