//! When a gadget of a written program runs, in the metadata of the gadget.

pub(crate) const TIMING_METADATA_KEY: &str = "timing";

/// The metadata of a gadget that begins at this time of the program and takes so long, both in nanoseconds.
#[cfg(any(test, feature = "live"))]
pub(crate) fn timing_metadata(start: u64, duration: u64) -> prost_types::Struct {
    use prost_types::{Struct, Value, value::Kind};
    let value = |kind| Value { kind: Some(kind) };
    // A number would lose digits, as it is a floating-point number here.
    let [start, duration] = [start, duration].map(|time| value(Kind::StringValue(time.to_string())));
    let fields = [("start_ns".into(), start), ("duration_ns".into(), duration)].into();
    Struct {
        fields: [(TIMING_METADATA_KEY.into(), value(Kind::StructValue(Struct { fields })))].into(),
    }
}
