use super::*;
use std::io::Write;

/// Two 10-measurement shots in `b8`: each shot starts on a byte, and a byte
/// holds its first measurement in the least significant bit.
fn two_shots() -> (Vec<u8>, [Vec<bool>; 2]) {
    let shots = [
        (0..10).map(|index| index % 3 == 0).collect::<Vec<_>>(),
        (0..10).map(|index| index % 4 == 1).collect::<Vec<_>>(),
    ];
    let mut bytes = Vec::new();
    for shot in &shots {
        for chunk in shot.chunks(8) {
            bytes.push(
                chunk
                    .iter()
                    .enumerate()
                    .fold(0_u8, |byte, (bit, &value)| byte | (u8::from(value) << bit)),
            );
        }
    }
    (bytes, shots)
}

#[test]
fn shots_are_byte_aligned_and_the_end_is_detected_in_plain_and_gzip_files() {
    let (bytes, shots) = two_shots();
    let directory = tempfile::tempdir().unwrap();
    let plain = directory.path().join("samples.b8");
    std::fs::write(&plain, &bytes).unwrap();
    let compressed = directory.path().join("samples.b8.gz");
    let mut encoder = flate2::write::GzEncoder::new(std::fs::File::create(&compressed).unwrap(), Default::default());
    encoder.write_all(&bytes).unwrap();
    encoder.finish().unwrap();
    for path in [plain, compressed] {
        let mut stream = SampleStream::open(&path, 1 << 20, None).unwrap();
        for shot in &shots {
            assert!(!stream.finished().unwrap());
            let bits = stream.take(shot.len()).unwrap();
            assert_eq!(crate::misc::bit_vector::unpack_bits(&bits.data, bits.size), *shot);
            stream.end_shot();
        }
        assert!(stream.finished().unwrap());
        assert!(stream.take(1).is_err());
    }
}

#[test]
fn reads_spanning_chunks_return_consecutive_measurements() {
    let bytes: Vec<u8> = (0..SampleStream::CHUNK * 2 + 3)
        .map(|index| u8::try_from(index * 7 % 251).unwrap())
        .collect();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("samples.b8");
    std::fs::write(&path, &bytes).unwrap();
    let measurement = |index: usize| bytes[index / 8] >> (index % 8) & 1 == 1;
    let mut stream = SampleStream::open(&path, 1 << 20, None).unwrap();
    let total = bytes.len() * 8;
    let mut position = 0;
    // Odd lengths cross both chunk boundaries at different bit offsets.
    for length in std::iter::repeat([3_usize, 1_000_003, 777_777]).flatten() {
        let length = length.min(total - position);
        let bits = stream.take(length).unwrap();
        let expected: Vec<bool> = (position..position + length).map(measurement).collect();
        assert_eq!(crate::misc::bit_vector::unpack_bits(&bits.data, bits.size), expected);
        position += length;
        if position == total {
            break;
        }
    }
    assert!(stream.finished().unwrap());
}

#[test]
fn shots_ending_on_a_chunk_boundary_continue_from_the_next_chunk() {
    let shot = SampleStream::CHUNK / 2;
    let bytes: Vec<u8> = (0..3 * shot).map(|index| u8::try_from(index * 13 % 251).unwrap()).collect();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("samples.b8");
    std::fs::write(&path, &bytes).unwrap();
    let mut stream = SampleStream::open(&path, 0, None).unwrap();
    for expected in bytes.chunks(shot) {
        assert!(!stream.finished().unwrap());
        let bits = stream.take(shot * 8).unwrap();
        assert!(bits.data.iter().zip(expected).all(|(&bit, &byte)| bit == byte.reverse_bits()));
        stream.end_shot();
    }
    assert!(stream.finished().unwrap());
}

#[test]
fn the_reader_stops_at_the_end_of_the_stream() {
    let (bytes, _) = two_shots();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("samples.b8");
    std::fs::write(&path, &bytes).unwrap();
    let mut stream = SampleStream::open(&path, 1 << 20, None).unwrap();
    stream.take(bytes.len() * 8).unwrap();
    assert!(stream.finished().unwrap());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while stream.spare.send(Vec::new()).is_ok() {
        assert!(std::time::Instant::now() < deadline, "the reader kept running after the end");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn read_ahead_is_a_whole_number_of_chunks_and_at_least_two() {
    assert_eq!(SampleStream::read_ahead_chunks(DEFAULT_READ_AHEAD), 8);
    assert_eq!(SampleStream::read_ahead_chunks(3 * SampleStream::CHUNK + 1), 3);
    assert_eq!(SampleStream::read_ahead_chunks(1 << 20), 2);
}

/// Bytes three at a time after one interrupted read, then a failure if
/// `failing`; empty reads, which only a full chunk would make, are rejected.
struct Trickle {
    data: Vec<u8>,
    position: usize,
    interrupted: bool,
    failing: bool,
}

impl Read for Trickle {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        assert!(!buffer.is_empty(), "read into a full chunk");
        if !self.interrupted {
            self.interrupted = true;
            return Err(std::io::ErrorKind::Interrupted.into());
        }
        if self.position == self.data.len() && self.failing {
            self.failing = false;
            return Err(std::io::Error::other("disk failure"));
        }
        let count = buffer.len().min(3).min(self.data.len() - self.position);
        buffer[..count].copy_from_slice(&self.data[self.position..self.position + count]);
        self.position += count;
        Ok(count)
    }
}

#[test]
fn chunks_are_filled_across_short_and_interrupted_reads_until_the_end_or_an_error() {
    let data: Vec<u8> = (1..=10).collect();
    let mut reader = Trickle {
        data: data.clone(),
        position: 0,
        interrupted: false,
        failing: false,
    };
    let mut chunk = [0; 8];
    assert_eq!(read_chunk(&mut reader, &mut chunk).unwrap(), 8);
    assert_eq!(chunk, data[..8]);
    assert_eq!(read_chunk(&mut reader, &mut chunk).unwrap(), 2);
    assert_eq!(chunk[..2], data[8..]);

    let mut failing = Trickle {
        data: vec![1],
        position: 0,
        interrupted: true,
        failing: true,
    };
    let error = read_chunk(&mut failing, &mut chunk).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::Other);
}
