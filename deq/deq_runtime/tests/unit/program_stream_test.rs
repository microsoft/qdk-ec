use super::*;

#[test]
fn instructions_without_metadata_match_full_instructions_but_their_metadata() {
    let gadget = |gid: u64| bin::Gadget {
        gtype: 3,
        tag: format!("gadget {gid}"),
        connectors: vec![bin::gadget::Connector { gid: gid - 1, port: 1 }],
        position: Some(crate::visualizer::Position {
            t: 1.5,
            ..Default::default()
        }),
        gid,
        modifier: Some(bin::GadgetModifier::default()),
        expected_remote_references: 2,
        metadata: Some(prost_types::Struct {
            fields: [(
                "start_ns".to_string(),
                prost_types::Value {
                    kind: Some(prost_types::value::Kind::NumberValue(10.0)),
                },
            )]
            .into(),
        }),
    };
    let program = [
        bin::instruction::Create::Gadget(gadget(2)),
        bin::instruction::Create::CheckModel(bin::CheckModel {
            ctype: 4,
            gid: 2,
            ..Default::default()
        }),
        bin::instruction::Create::ErrorModel(bin::ErrorModel {
            etype: 5,
            cid: 2,
            ..Default::default()
        }),
        bin::instruction::Create::Gadget(gadget(3)),
    ];
    let library = Library {
        program: program
            .iter()
            .map(|create| bin::Instruction {
                create: Some(create.clone()),
            })
            .collect(),
        ..Default::default()
    };
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("library.deq.bin");
    std::fs::write(&path, library.encode_to_vec()).unwrap();
    let mut full = ProgramStream::open(&path).unwrap();
    let mut stripped = ProgramStream::open(&path).unwrap();
    for expected in &program {
        let mut expected = full
            .next_instruction()
            .unwrap()
            .unwrap_or_else(|| panic!("missing {expected:?}"));
        if let bin::instruction::Create::Gadget(gadget) = &mut expected {
            assert!(gadget.metadata.is_some());
            gadget.metadata = None;
        }
        assert_eq!(stripped.next_instruction_without_metadata().unwrap(), Some(expected));
    }
    assert_eq!(full.next_instruction().unwrap(), None);
    assert_eq!(stripped.next_instruction_without_metadata().unwrap(), None);
}

fn typed_library(gids: std::ops::RangeInclusive<u64>) -> Library {
    Library {
        description: "typed".into(),
        gadget_types: vec![bin::GadgetType {
            gtype: 1,
            ..Default::default()
        }],
        port_types: vec![bin::PortType {
            ptype: 2,
            ..Default::default()
        }],
        check_model_types: vec![bin::CheckModelType {
            ctype: 3,
            ..Default::default()
        }],
        error_model_types: vec![bin::ErrorModelType {
            etype: 4,
            ..Default::default()
        }],
        program: gids
            .map(|gid| bin::Instruction {
                create: Some(bin::instruction::Create::Gadget(bin::Gadget {
                    gid,
                    gtype: 1,
                    ..Default::default()
                })),
            })
            .collect(),
        ..Default::default()
    }
}

fn gids(stream: &mut ProgramStream) -> Result<Vec<u64>, String> {
    let mut gids = Vec::new();
    while let Some(instruction) = stream.next_instruction_without_metadata()? {
        let bin::instruction::Create::Gadget(gadget) = instruction else {
            panic!("unexpected {instruction:?}")
        };
        gids.push(gadget.gid);
    }
    Ok(gids)
}

fn write(directory: &tempfile::TempDir, bytes: &[u8]) -> std::path::PathBuf {
    let path = directory.path().join("library.deq.bin");
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn types_are_read_before_the_program_and_unknown_fields_are_skipped() {
    let library = typed_library(1..=3);
    let mut bytes = vec![
        0xa0, 0x06, 0x96, 0x01, // field 100, varint 150
        0xa9, 0x06, 1, 2, 3, 4, 5, 6, 7, 8, // field 101, fixed64
        0xb5, 0x06, 1, 2, 3, 4, // field 102, fixed32
    ];
    bytes.extend(library.encode_to_vec());
    let directory = tempfile::tempdir().unwrap();
    let mut stream = ProgramStream::open(&write(&directory, &bytes)).unwrap();
    assert_eq!(stream.gadget_types, library.gadget_types);
    assert_eq!(stream.port_types, library.port_types);
    assert_eq!(stream.check_types, library.check_model_types);
    assert_eq!(stream.error_types, library.error_model_types);
    assert_eq!(gids(&mut stream).unwrap(), vec![1, 2, 3]);
}

#[test]
fn malformed_fields_and_types_after_the_program_are_rejected() {
    let directory = tempfile::tempdir().unwrap();
    for (bytes, expected) in [
        (vec![0xa3, 0x06], "unsupported protobuf wire type 3"),
        (vec![0xa0, 0x06], "truncated"),
        (vec![0xa0], "truncated"),
        (vec![0xa2, 0x06, 2, 0], "failed to fill whole buffer"),
        (vec![0x80; 10], "varint is too long"),
    ] {
        let error = ProgramStream::open(&write(&directory, &bytes)).err().unwrap();
        assert!(error.contains(expected), "{error}");
    }
    let mut bytes = typed_library(1..=2).encode_to_vec();
    bytes.extend(
        Library {
            port_types: vec![bin::PortType::default()],
            ..Default::default()
        }
        .encode_to_vec(),
    );
    let mut stream = ProgramStream::open(&write(&directory, &bytes)).unwrap();
    let error = gids(&mut stream).unwrap_err();
    assert_eq!(error, "types must precede the program in a streamed library");
}

#[cfg(feature = "simulator")]
#[test]
fn plain_and_multi_member_gzip_libraries_read_identically() {
    use std::io::Write as _;
    let library = typed_library(1..=3);
    let bytes = library.encode_to_vec();
    let directory = tempfile::tempdir().unwrap();
    let plain = directory.path().join("library.deq.bin");
    std::fs::write(&plain, &bytes).unwrap();
    let compressed = directory.path().join("library.deq.bin.gz");
    let mut members = vec![];
    for part in [&bytes[..10], &bytes[10..]] {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(part).unwrap();
        members.extend(encoder.finish().unwrap());
    }
    std::fs::write(&compressed, members).unwrap();
    for path in [&plain, &compressed] {
        let mut read = Vec::new();
        open_library_file(path).unwrap().read_to_end(&mut read).unwrap();
        assert_eq!(read, bytes);
        let mut stream = ProgramStream::open(path).unwrap();
        assert_eq!(stream.gadget_types, library.gadget_types);
        assert_eq!(gids(&mut stream).unwrap(), vec![1, 2, 3]);
    }
}

#[cfg(not(feature = "simulator"))]
#[test]
fn gzip_libraries_are_rejected_without_the_simulator_feature() {
    let directory = tempfile::tempdir().unwrap();
    let path = write(&directory, &[0x1f, 0x8b, 0x08, 0x00]);
    let error = open_library_file(&path).err().unwrap();
    assert_eq!(error.kind(), std::io::ErrorKind::Unsupported);
    assert!(error.to_string().contains("`simulator` feature"), "{error}");
}
