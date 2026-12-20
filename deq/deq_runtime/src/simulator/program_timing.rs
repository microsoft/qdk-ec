//! Interpret simulator-owned metadata and reconcile it with Stim timing annotations.

use crate::simulator::common::DelayBatch;
use crate::{bin, jit};
use prost_types::value::Kind;
use std::collections::HashMap;
use std::time::Duration;

const TIMING_METADATA_KEY: &str = "timing";

#[derive(Clone, Debug)]
pub(crate) struct ProgramTiming {
    pub completions: Vec<Duration>,
    pub cumulative_measurements: Vec<usize>,
}

pub(crate) fn gadget_timing(gadget: &bin::Gadget) -> Result<Option<(u64, u64)>, String> {
    let Some(value) = gadget
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.fields.get(TIMING_METADATA_KEY))
    else {
        return Ok(None);
    };
    let Some(Kind::StructValue(timing)) = &value.kind else {
        return Err(format!("{TIMING_METADATA_KEY} must be an object"));
    };
    if timing.fields.keys().any(|key| key != "start_ns" && key != "duration_ns") {
        return Err(format!("unknown {TIMING_METADATA_KEY} field"));
    }
    let read = |name: &str| -> Result<u64, String> {
        let Some(value) = timing.fields.get(name) else {
            return if name == "duration_ns" {
                Ok(0)
            } else {
                Err(format!("{TIMING_METADATA_KEY}.{name} must be a decimal string"))
            };
        };
        let Some(Kind::StringValue(text)) = &value.kind else {
            return Err(format!("{TIMING_METADATA_KEY}.{name} must be a decimal string"));
        };
        let value = (!text.is_empty() && text.len() <= 19 && text.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| text.parse::<u64>().ok())
            .flatten()
            .filter(|value| *value <= i64::MAX.cast_unsigned())
            .ok_or_else(|| format!("{TIMING_METADATA_KEY}.{name} must fit nonnegative signed 63-bit nanoseconds"))?;
        Ok(value)
    };
    Ok(Some((read("start_ns")?, read("duration_ns")?)))
}

/// Validate a JIT library's simulation timing, if it declares any.
pub(crate) fn validate(library: &jit::JitLibrary) -> Result<Option<ProgramTiming>, String> {
    let mut gadgets = Vec::with_capacity(library.program.len());
    for instruction in &library.program {
        gadgets.push(instruction.gadget.as_ref().ok_or("missing gadget")?);
    }
    validate_gadgets(
        gadgets,
        library.gadget_types.iter().filter_map(|definition| definition.base.as_ref()),
    )
}

/// Validate a static library's simulation timing, if it declares any.
#[cfg(any(feature = "cli", feature = "python"))]
pub(crate) fn validate_static(library: &bin::Library) -> Result<Option<ProgramTiming>, String> {
    validate_gadgets(
        library
            .program
            .iter()
            .filter_map(|instruction| match instruction.create.as_ref() {
                Some(bin::instruction::Create::Gadget(gadget)) => Some(gadget),
                _ => None,
            }),
        &library.gadget_types,
    )
}

/// Validate the timing of gadgets in program order against their types.
pub(crate) fn validate_gadgets<'a>(
    gadgets: impl IntoIterator<Item = &'a bin::Gadget>,
    types: impl IntoIterator<Item = &'a bin::GadgetType>,
) -> Result<Option<ProgramTiming>, String> {
    let gadgets: Vec<_> = gadgets.into_iter().collect();
    if !gadgets.iter().any(|gadget| {
        gadget
            .metadata
            .as_ref()
            .is_some_and(|metadata| metadata.fields.contains_key(TIMING_METADATA_KEY))
    }) {
        return Ok(None);
    }
    let mut definitions = HashMap::new();
    for definition in types {
        if definitions.insert(definition.gtype, definition).is_some() {
            return Err(format!("duplicate gadget type {}", definition.gtype));
        }
    }
    // Each gadget's type, completion, and the time its outputs are physically ready.
    let mut seen = HashMap::<u64, (&bin::GadgetType, u64, u64)>::new();
    let mut next_gid = 1;
    let mut previous_completion = 0;
    let mut measurements = 0usize;
    let mut result = ProgramTiming {
        completions: Vec::with_capacity(gadgets.len()),
        cumulative_measurements: Vec::with_capacity(gadgets.len()),
    };
    for gadget in gadgets {
        let (start, duration) = gadget_timing(gadget)?.ok_or("mixed timed and untimed gadgets")?;
        let completion = start
            .checked_add(duration)
            .ok_or("gadget timing completion overflows uint64 nanoseconds")?;
        if completion > i64::MAX.cast_unsigned() {
            return Err("gadget completion exceeds signed 63-bit nanoseconds".into());
        }
        if completion < previous_completion {
            return Err("gadget completion times must be nondecreasing".into());
        }
        let definition = *definitions
            .get(&gadget.gtype)
            .ok_or_else(|| format!("unknown gadget type {}", gadget.gtype))?;
        if gadget.connectors.len() != definition.inputs.len() {
            return Err("gadget connector count does not match its input ports".into());
        }
        let mut inputs_ready = 0;
        for (connector, input) in gadget.connectors.iter().zip(&definition.inputs) {
            let (source, _, source_ready) = seen
                .get(&connector.gid)
                .ok_or_else(|| format!("unknown or forward connector gid={}", connector.gid))?;
            let output = usize::try_from(connector.port)
                .ok()
                .and_then(|port| source.outputs.get(port))
                .ok_or("connector output port is out of range")?;
            if input.ptype != output.ptype {
                return Err("connector port types do not match".into());
            }
            if *source_ready > start {
                return Err("gadget starts before its input predecessor completes".into());
            }
            inputs_ready = inputs_ready.max(*source_ready);
        }
        let remote_readouts = gadget
            .modifier
            .as_ref()
            .and_then(|modifier| modifier.remote_conditional_correction.as_ref())
            .map_or(&[][..], |remote| &remote.remote_readouts[..]);
        for readout in remote_readouts {
            let (source, source_completion, _) = seen
                .get(&readout.gid)
                .ok_or_else(|| format!("unknown or forward readout gid={}", readout.gid))?;
            if usize::try_from(readout.readout_index).map_or(true, |index| index >= source.readouts.len()) {
                return Err("remote readout index is out of range".into());
            }
            if *source_completion > start {
                return Err("gadget starts before its remote readout predecessor completes".into());
            }
        }
        let gid = if gadget.gid == 0 { next_gid } else { gadget.gid };
        // A conditional Pauli only updates the frame: successors wait for its inputs, not its condition.
        let is_correction = duration == 0 && definition.measurements.is_empty() && !remote_readouts.is_empty();
        let ready = if is_correction { inputs_ready } else { completion };
        if seen.insert(gid, (definition, completion, ready)).is_some() {
            return Err(format!("duplicate gadget gid={gid}"));
        }
        next_gid = next_gid.max(gid.checked_add(1).ok_or("gadget ID overflow")?);
        measurements = measurements
            .checked_add(definition.measurements.len())
            .ok_or("program measurement count overflow")?;
        result.completions.push(Duration::from_nanos(completion));
        result.cumulative_measurements.push(measurements);
        previous_completion = completion;
    }
    Ok(Some(result))
}

pub(crate) fn validate_stim(timing: &ProgramTiming, delays: &[DelayBatch]) -> Result<(), String> {
    if delays.is_empty() {
        return Ok(());
    }
    let expected = canonical(
        timing
            .cumulative_measurements
            .iter()
            .copied()
            .zip(timing.completions.iter().copied()),
    );
    let actual = canonical(
        delays
            .iter()
            .map(|batch| (batch.cumulative_count, Duration::from_nanos(batch.delay_ns))),
    );
    if expected != actual {
        return Err("Stim #!delay schedule does not match simulation timing metadata".into());
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn timing_metadata(start_ns: u64, duration_ns: u64) -> Option<prost_types::Struct> {
    Some(prost_types::Struct {
        fields: [(
            TIMING_METADATA_KEY.to_owned(),
            prost_types::Value {
                kind: Some(Kind::StructValue(prost_types::Struct {
                    fields: [("start_ns", start_ns), ("duration_ns", duration_ns)]
                        .into_iter()
                        .map(|(key, value)| {
                            (
                                key.to_owned(),
                                prost_types::Value {
                                    kind: Some(Kind::StringValue(value.to_string())),
                                },
                            )
                        })
                        .collect(),
                })),
            },
        )]
        .into(),
    })
}

#[cfg(test)]
#[path = "../../tests/unit/program_timing_test.rs"]
mod metadata_tests;

fn canonical(batches: impl IntoIterator<Item = (usize, Duration)>) -> Vec<(usize, Duration)> {
    let mut result: Vec<(usize, Duration)> = Vec::new();
    let mut previous_count = 0;
    for (count, deadline) in batches {
        if count == previous_count {
            continue;
        }
        previous_count = count;
        if let Some(last) = result.last_mut()
            && last.1 == deadline
        {
            last.0 = count;
        } else {
            result.push((count, deadline));
        }
    }
    result
}

#[cfg(feature = "cli")]
pub(crate) fn duration(seconds: f64) -> Result<Duration, String> {
    Duration::try_from_secs_f64(seconds).map_err(|_| "invalid or overflowing timing duration".into())
}

#[cfg(any(feature = "cli", test))]
pub(crate) fn legacy_completions(ranges: &[(usize, usize)], delays: &[DelayBatch]) -> Result<Vec<Duration>, String> {
    if delays.is_empty() {
        return Ok(vec![Duration::ZERO; ranges.len()]);
    }
    let total = ranges.last().map_or(0, |&(start, count)| start + count);
    let mut previous_count = 0;
    let mut previous_deadline = Duration::ZERO;
    for batch in delays {
        let deadline = Duration::from_nanos(batch.delay_ns);
        if batch.cumulative_count < previous_count || deadline < previous_deadline {
            return Err("invalid chronological Stim measurement schedule".into());
        }
        if !ranges.iter().any(|&(start, count)| start + count == batch.cumulative_count) {
            return Err("Stim delay splits a gadget's measurements".into());
        }
        previous_count = batch.cumulative_count;
        previous_deadline = deadline;
    }
    if previous_count != total {
        return Err("Stim schedule does not consume every program measurement".into());
    }
    ranges
        .iter()
        .map(|&(start, count)| {
            if count == 0 {
                return Ok(Duration::ZERO);
            }
            let batch = delays
                .iter()
                .find(|batch| batch.cumulative_count >= start + count)
                .ok_or("Stim schedule has no deadline for this gadget")?;
            Ok(Duration::from_nanos(batch.delay_ns))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulator::stim_delays::extract_delay_schedule;

    #[test]
    fn successors_wait_for_a_correction_input_not_its_condition() {
        let port = || bin::gadget_type::Port {
            ptype: 1,
            ..Default::default()
        };
        let measured = bin::GadgetType {
            gtype: 1,
            inputs: vec![port()],
            outputs: vec![port()],
            measurements: vec![bin::gadget_type::Measurement::default()],
            readouts: vec![bin::gadget_type::Readout {
                measurement_indices: vec![0],
                ..Default::default()
            }],
            ..Default::default()
        };
        let prepare = bin::GadgetType {
            gtype: 2,
            outputs: vec![port()],
            ..Default::default()
        };
        let pauli = bin::GadgetType {
            gtype: 3,
            inputs: vec![port()],
            outputs: vec![port()],
            ..Default::default()
        };
        let gadget = |gid, gtype, input: Option<u64>, start, duration| bin::Gadget {
            gid,
            gtype,
            connectors: input.map(|gid| bin::gadget::Connector { gid, port: 0 }).into_iter().collect(),
            metadata: timing_metadata(start, duration),
            ..Default::default()
        };
        // Gadget 4 corrects gadget 3's output by gadget 2's readout, which arrives at 20.
        let program = |successor_start| {
            let mut correction = gadget(4, 3, Some(3), 20, 0);
            correction.modifier = Some(bin::GadgetModifier {
                remote_conditional_correction: Some(bin::RemoteConditionalCorrection {
                    remote_readouts: vec![bin::remote_conditional_correction::RemoteReadout {
                        gid: 2,
                        readout_index: 0,
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            });
            vec![
                gadget(1, 2, None, 0, 0),
                gadget(3, 2, None, 0, 10),
                gadget(2, 1, Some(1), 10, 10),
                correction,
                gadget(5, 1, Some(4), successor_start, 20 - successor_start),
            ]
        };
        let types = [measured, prepare, pauli];
        assert!(validate_gadgets(&program(10), &types).unwrap().is_some());
        assert_eq!(
            validate_gadgets(&program(5), &types).unwrap_err(),
            "gadget starts before its input predecessor completes"
        );
    }

    #[test]
    fn compares_only_measurement_bearing_deadlines() {
        for (counts, text) in [
            (
                vec![1, 1, 2, 2],
                "#!delay 0.01\nM 0\n#!delay 0.01\n#!delay 0.01\nM 0\n#!delay 0.01",
            ),
            (vec![0, 0, 0, 0], "#!delay 0.01\n#!delay 0.01\n#!delay 0.01\n#!delay 0.01"),
        ] {
            let total = *counts.last().unwrap();
            let timing = ProgramTiming {
                completions: (1..=4).map(|index| Duration::from_millis(index * 10)).collect(),
                cumulative_measurements: counts,
            };
            let delays = extract_delay_schedule(text, total);
            validate_stim(&timing, &delays).unwrap();
            validate_stim(&timing, &[]).unwrap();
            if total == 0 {
                assert!(delays.is_empty());
            } else {
                let mut mismatch = delays.clone();
                mismatch[1].delay_ns += 1;
                assert!(validate_stim(&timing, &mismatch).is_err());
                mismatch = delays;
                mismatch.pop();
                assert!(validate_stim(&timing, &mismatch).is_err());
            }
        }
    }

    #[test]
    fn legacy_schedule_rejects_missing_batches_split_gadgets_and_invalid_times() {
        let ranges = [(0, 2), (2, 2)];
        for delays in [
            vec![DelayBatch {
                cumulative_count: 2,
                delay_ns: 100_000_000,
            }],
            vec![
                DelayBatch {
                    cumulative_count: 1,
                    delay_ns: 100_000_000,
                },
                DelayBatch {
                    cumulative_count: 4,
                    delay_ns: 200_000_000,
                },
            ],
            vec![
                DelayBatch {
                    cumulative_count: 2,
                    delay_ns: 200_000_000,
                },
                DelayBatch {
                    cumulative_count: 4,
                    delay_ns: 100_000_000,
                },
            ],
            vec![DelayBatch {
                cumulative_count: 5,
                delay_ns: 100_000_000,
            }],
        ] {
            assert!(legacy_completions(&ranges, &delays).is_err());
        }
    }

    #[test]
    fn legacy_schedule_assigns_each_measured_gadget_its_batch_deadline() {
        let batch = |cumulative_count, delay_ms: u64| DelayBatch {
            cumulative_count,
            delay_ns: delay_ms * 1_000_000,
        };
        let ranges = [(0, 2), (2, 0), (2, 3)];
        for delays in [
            vec![batch(2, 100), batch(5, 300)],
            vec![batch(2, 100), batch(2, 200), batch(5, 300)],
        ] {
            assert_eq!(
                legacy_completions(&ranges, &delays).unwrap(),
                [Duration::from_millis(100), Duration::ZERO, Duration::from_millis(300)]
            );
        }
        assert_eq!(
            legacy_completions(&ranges, &[batch(2, 100), batch(5, 100)]).unwrap(),
            [Duration::from_millis(100), Duration::ZERO, Duration::from_millis(100)]
        );
        assert!(legacy_completions(&ranges, &[batch(5, 100), batch(2, 200), batch(5, 300)]).is_err());
    }

    #[test]
    fn exact_large_deadlines_do_not_round_trip_through_float() {
        let completion_ns = 16_777_216_000_000_001;
        let timing = ProgramTiming {
            cumulative_measurements: vec![1],
            completions: vec![Duration::from_nanos(completion_ns)],
        };
        let delays = extract_delay_schedule("#!delay 16777216.000000001\nM 0", 1);
        assert_eq!(delays[0].delay_ns, completion_ns);
        validate_stim(&timing, &delays).unwrap();
        let different = extract_delay_schedule("#!delay 16777216.000000002\nM 0", 1);
        assert!(validate_stim(&timing, &different).is_err());
    }

    #[test]
    fn long_measurement_program_has_no_accumulated_float_error() {
        const GADGETS: usize = 18_000;
        let timing = ProgramTiming {
            cumulative_measurements: (1..=GADGETS).collect(),
            completions: (1..=GADGETS)
                .map(|index| Duration::from_millis(u64::try_from(index).unwrap() * 100))
                .collect(),
        };
        let delays = extract_delay_schedule(&"#!delay 0.1\nM 0\n".repeat(GADGETS), GADGETS);
        assert_eq!(delays.last().unwrap().delay_ns, 1_800_000_000_000);
        validate_stim(&timing, &delays).unwrap();
    }
}
