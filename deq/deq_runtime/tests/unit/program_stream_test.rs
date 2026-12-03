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
