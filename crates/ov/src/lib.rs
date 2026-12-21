//! OpenVINO runtime, loaded at run time from `openvino_c.dll` (never
//! linked, so the binary starts on a host without OpenVINO), and the
//! machine-wide NPU locks ([`lock`]).
//!
//! **Dormant**, as `npu`, its one user (which takes only the locks): run by
//! nothing `qcli` does, kept so the NPU path can come back. [`Runtime`] has
//! no caller in the workspace.

mod ffi;
pub mod lock;
mod rt;

pub use ffi::{ET_F16, ET_F32, ET_I32, ET_I4, ET_I64, ET_I8};
pub use rt::{Compiled, HostTensor, OvModel, Request, Runtime};
