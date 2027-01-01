use super::*;
use crate::bin::gadget_type::{LossModel, Measurement, Port, loss_model::Loss};
use crate::bin::{PortType, check_model_type, error_model_type, port_type::Observable};
use crate::jit::jit_gadget_type::{Check, Error, PresentMeasurement};

/// Port types of the given numbers and names, with two observables each.
fn ports(types: &[(u64, &str)]) -> HashMap<u64, u64> {
    let port_types: Vec<JitPortType> = types
        .iter()
        .map(|&(ptype, name)| JitPortType {
            base: Some(PortType {
                ptype,
                name: name.into(),
                description: format!("file.deq:{ptype}"),
                observables: vec![
                    Observable {
                        tag: ptype.to_string(),
                        ..Default::default()
                    };
                    2
                ],
                ..Default::default()
            }),
            ..Default::default()
        })
        .collect();
    port_digests(&port_types)
}

fn gadget_type() -> JitGadgetType {
    JitGadgetType {
        base: Some(GadgetType {
            gtype: 3,
            name: "G".into(),
            measurements: vec![Measurement::default(); 2],
            inputs: vec![Port {
                ptype: 1,
                ..Default::default()
            }],
            loss_model: Some(LossModel {
                losses: vec![Loss {
                    probability: 0.1,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        }),
        finished_checks: vec![Check {
            base: Some(check_model_type::Check::default()),
            measurements: vec![PresentMeasurement {
                input_port: None,
                measurement_index: 1,
            }],
        }],
        errors: vec![Error {
            base: Some(error_model_type::Error {
                probability: 0.01,
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[test]
fn the_digest_sees_everything_but_annotations() {
    let ports = ports(&[(1, "A"), (2, "B")]);
    let expected = digest(&gadget_type(), &ports);
    let changed = |change: fn(&mut JitGadgetType)| {
        let mut changed = gadget_type();
        change(&mut changed);
        digest(&changed, &ports)
    };
    let annotated = changed(|gadget_type| {
        let metadata = Some(prost_types::Struct::default());
        let base = gadget_type.base.as_mut().unwrap();
        (base.gtype, base.digest) = (4, Some(5));
        base.description = "file.deq:3".into();
        base.metadata.clone_from(&metadata);
        base.measurements[1].tag = "m".into();
        base.inputs[0].tag = "in".into();
        base.loss_model.as_mut().unwrap().losses[0].metadata.clone_from(&metadata);
        gadget_type.finished_checks[0].base.as_mut().unwrap().tag = "c".into();
        gadget_type.errors[0].base.as_mut().unwrap().metadata = metadata;
    });
    assert_eq!(annotated, expected);

    let mut digests = vec![
        expected,
        changed(|gadget_type| gadget_type.base.as_mut().unwrap().name = "H".into()),
        changed(|gadget_type| gadget_type.base.as_mut().unwrap().measurements.truncate(1)),
        changed(|gadget_type| gadget_type.base.as_mut().unwrap().inputs[0].ptype = 2),
        changed(|gadget_type| gadget_type.base.as_mut().unwrap().loss_model.as_mut().unwrap().losses[0].probability = 0.2),
        changed(|gadget_type| gadget_type.finished_checks[0].measurements[0].measurement_index = 0),
        changed(|gadget_type| gadget_type.errors[0].base.as_mut().unwrap().probability = 0.02),
        changed(|gadget_type| gadget_type.errors.clear()),
    ];
    let count = digests.len();
    digests.sort_unstable();
    digests.dedup();
    assert_eq!(digests.len(), count);
}

#[test]
fn the_digest_sees_the_types_of_ports_but_not_their_numbers() {
    let mut renumbered = gadget_type();
    renumbered.base.as_mut().unwrap().inputs[0].ptype = 2;
    let expected = digest(&gadget_type(), &ports(&[(1, "A")]));
    assert_eq!(digest(&renumbered, &ports(&[(1, "Unused"), (2, "A")])), expected);
    assert_ne!(digest(&gadget_type(), &ports(&[(1, "B")])), expected);

    let mut bigger = JitPortType {
        base: Some(PortType::default()),
        ..Default::default()
    };
    let small = port_digests([&bigger]);
    bigger.stabilizers.push(Default::default());
    assert_ne!(port_digests([&bigger]), small);
}

#[test]
fn messages_of_all_lengths_have_different_digests() {
    let digests: std::collections::HashSet<u64> =
        (0..40).map(|length| extend_with_message(0, &"\0".repeat(length))).collect();
    assert_eq!(digests.len(), 40);
}
