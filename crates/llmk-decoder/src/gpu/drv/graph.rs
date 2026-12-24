//! Các hàm CUDA Graph mà băng ghi (`tape.rs`) gọi.
use super::*;

type Handle = *mut c_void;
#[derive(Clone, Copy)]
pub(crate) struct GraphApi {
    pub(super) begin: unsafe extern "system" fn(Handle, i32) -> i32,
    pub(super) end: unsafe extern "system" fn(Handle, *mut Handle) -> i32,
    pub(super) instantiate: unsafe extern "system" fn(*mut Handle, Handle, u64) -> i32,
    pub(super) launch: unsafe extern "system" fn(Handle, Handle) -> i32,
    pub(super) destroy: unsafe extern "system" fn(Handle) -> i32,
    pub(super) free_exec: unsafe extern "system" fn(Handle) -> i32,
}

impl GraphApi {
    pub(super) fn load(lib: Handle) -> Option<Self> {
        use super::ffi::sym;
        Some(Self {
            begin: sym(lib, "cuStreamBeginCapture_v2").ok()?,
            end: sym(lib, "cuStreamEndCapture").ok()?,
            instantiate: sym(lib, "cuGraphInstantiateWithFlags").ok()?,
            launch: sym(lib, "cuGraphLaunch").ok()?,
            destroy: sym(lib, "cuGraphDestroy").ok()?,
            free_exec: sym(lib, "cuGraphExecDestroy").ok()?,
        })
    }
}
