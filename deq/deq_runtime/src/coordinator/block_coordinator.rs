//! Bounded dataflow decoding of programs whose gadgets are blocks.
//!
//! Each gadget is a block: its check models read only gadgets executed before
//! it, and its errors touch only its own checks and those of later gadgets,
//! typically the next block on each output port. A library load provides the
//! types. Each reset starts a shot whose program arrives through
//! `ExecuteBatch`, and each gadget's measurements through `Decode` or
//! `DecodeBatch`, whose response carries the gadget's readouts once its frame
//! finishes. A full ring holds back `ExecuteBatch`, so a client may stream a
//! program of any length ahead of its measurements.
//!
//! Each gadget's window decodes the checks its errors touch: its own block and
//! the later blocks they reach. It commits only the gadget's own errors.
//! Errors of later gadgets touching those checks are projected onto the
//! window, ignoring their checks outside it; earlier gadgets' corrections are
//! immutable dependencies. A window is planned as soon as its checks and every
//! error touching them have arrived (see [`stream`]), so the client's lead in
//! executing the program, not a fixed lookahead, determines how early it is
//! ready. Frames are published only after every input frame and owned
//! correction exists.
//!
//! This is a general coordinator with a narrower contract, not a tool for one
//! program: any client following the protocol may drive it, including the
//! static controller or a remote client. It rejects programs outside the block
//! model instead of falling back, and its types are immutable, so it cannot
//! serve the JIT controller, which loads and unloads generated types and
//! attaches terminal error models. Its window policy differs from the window
//! coordinator's; qualify logical accuracy separately.
