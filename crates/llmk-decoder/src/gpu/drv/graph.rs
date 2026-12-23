//! Replay only the device-only HC chain. No host buffers or expert tables are captured.
use super::*;
use llmk_consts::decoder::gpu::drv::graph::GRAPH_CAP;
use std::collections::HashMap;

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

#[derive(Default)]
pub(super) struct Graphs {
    entries: HashMap<[u64; 15], usize>,
    disabled: bool,
    launches: u64,
    /// D3: số lần xả toàn bộ vì chạm trần.
    resets: u64,
}

impl Device {
    pub(super) fn hc_graph(
        &mut self,
        key: [u64; 15],
        kernels: impl Fn(&Device) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let Some(api) = self.api.graph else {
            return kernels(self);
        };
        let stream = self.stream as Handle;
        if self.graphs.disabled || self.kprof.is_some() || self.tape_on() {
            return kernels(self);
        }
        let exec = if let Some(&saved) = self.graphs.entries.get(&key) {
            saved as Handle
        } else {
            // Limit memory even when a caller repeatedly replaces the residual buffer.
            // D3: stale keys (reallocated HC or combine buffers) must not lock out new graphs,
            // so drop them all and record again. No launch is pending on a released graph:
            // cuGraphExecDestroy only frees the host-side object.
            if self.graphs.entries.len() >= GRAPH_CAP {
                self.release_graphs();
                self.graphs.resets += 1;
            }
            // SAFETY: bound context, private stream, relaxed capture of kernel launches only.
            if unsafe { (api.begin)(stream, 2) } != 0 {
                self.graphs.disabled = true;
                return kernels(self);
            }
            let recorded = kernels(self);
            let mut graph = std::ptr::null_mut();
            // SAFETY: always end capture, including on a failed launch.
            let end = unsafe { (api.end)(stream, &mut graph) };
            if end != 0 || graph.is_null() {
                self.graphs.disabled = true;
                recorded?;
                return kernels(self);
            }
            let mut instance = std::ptr::null_mut();
            // SAFETY: graph belongs to this context. The executable owns its own copy.
            let code = unsafe {
                let result = (api.instantiate)(&mut instance, graph, 0);
                (api.destroy)(graph);
                result
            };
            if code != 0 || instance.is_null() {
                self.graphs.disabled = true;
                recorded?;
                return kernels(self);
            }
            if let Err(err) = recorded {
                // SAFETY: this instance has never been submitted.
                unsafe { (api.free_exec)(instance) };
                return Err(err);
            }
            self.graphs.entries.insert(key, instance as usize);
            instance
        };
        // SAFETY: all captured device addresses and dimensions are part of the key.
        // Don't retry a submitted graph: the first node may already have updated residual.
        self.check(unsafe { (api.launch)(exec, stream) })?;
        self.graphs.launches += 1;
        Ok(())
    }

    pub(super) fn release_graphs(&mut self) {
        if let Some(api) = self.api.graph {
            for (_, exec) in self.graphs.entries.drain() {
                // SAFETY: unique handle owned by this device, no future submissions.
                unsafe { (api.free_exec)(exec as Handle) };
            }
        }
    }

    pub(crate) fn graph_stats(&self) -> (usize, u64) {
        let (graphs, launches) = self.tape_stats();
        (
            self.graphs.entries.len() + graphs,
            self.graphs.launches + launches,
        )
    }

    #[cfg(test)]
    pub(super) fn graph_resets(&self) -> u64 {
        self.graphs.resets
    }
}
