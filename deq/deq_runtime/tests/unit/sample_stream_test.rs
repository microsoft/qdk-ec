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
