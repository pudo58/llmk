//! Huỷ `Device`: dừng luồng phụ, đợi card, rồi trả stream, event, RAM ghim và VRAM.

use super::*;

impl Drop for Device {
    fn drop(&mut self) {
        let _ = self.bind();
        // Luồng chép trước còn ghi vào ô device: dừng nó trước khi đợi và trả mọi thứ khác.
        self.prefetch_shutdown();
        let _ = self.stream_sync();
        // Trước khi huỷ stream chép: `unpin_hosts` đợi DMA còn đọc RAM đã ghim.
        let _ = self.unpin_hosts();
        if self.cstream != 0 {
            // SAFETY: stream và event do ensure_copy_stream tạo; đợi DMA xong rồi huỷ.
            unsafe {
                (self.api.stream_sync)(self.cstream as *mut c_void);
                (self.api.stream_destroy)(self.cstream as *mut c_void);
            }
        }
        if self.rb_host != 0 {
            // SAFETY: buffer ghim do ensure_readback cấp; stream đã sync phía trên.
            unsafe { (self.api.host_free)(self.rb_host as *mut c_void) };
        }
        if let Some(prof) = self.copy_profile.take() {
            prof.destroy(&self.api);
        }
        if let Some(prof) = self.kprof.take() {
            for (start, end) in prof.into_inner().events {
                // SAFETY: event do kprof_begin tạo; stream đã sync phía trên.
                unsafe {
                    (self.api.event_destroy)(start as *mut c_void);
                    (self.api.event_destroy)(end as *mut c_void);
                }
            }
        }
        self.bulk_free();
        self.relay_free();
        self.long_free();
        self.pick_free();
        self.lot_free();
        self.tape_free();
        self.kv_back_free();
        self.guest_free();
        for event in [self.copy_done, self.compute_done, self.rb_event]
            .into_iter()
            .chain(self.slot_done)
        {
            if event != 0 {
                // SAFETY: event do ensure_copy_stream tạo.
                unsafe { (self.api.event_destroy)(event as *mut c_void) };
            }
        }
        if self.stream != 0 {
            // Copy bất đồng bộ phải xong trước khi giải phóng bộ nhớ device.
            // SAFETY: stream do open tạo và chưa huỷ; context đã bind phía trên.
            unsafe { (self.api.stream_sync)(self.stream as *mut c_void) };
        }
        for (ptr, _, _) in std::mem::take(&mut self.attn_kv) {
            self.free_ptr(ptr);
        }
        self.free_ptr(self.x);
        self.free_ptr(self.y);
        self.free_ptr(self.res);
        self.free_ptr(self.hcb);
        self.free_ptr(self.rope.0);
        self.free_ptr(self.comb);
        self.flow_release();
        self.free_ptr(self.batch_tmp);
        self.free_ptr(self.rows_tmp.0);
        self.free_ptr(self.mma);
        #[cfg(test)]
        self.free_ptr(self.w);
        self.free_ptr(self.scratch);
        if self.stage != 0 {
            // SAFETY: stage do cuMemAllocHost của context này.
            unsafe { (self.api.host_free)(self.stage as *mut c_void) };
        }
        // Stream đã sync phía trên.
        self.upload_arena_free();
        for buf in self.copy_buf {
            if buf != 0 {
                // SAFETY: buffer ghim của cụm copy, stream đã sync phía trên.
                unsafe { (self.api.host_free)(buf as *mut c_void) };
            }
        }
        // Vùng còn trong sổ là vùng chưa ai trả, như bản phác LM head và K/V của lớp khách: trả nốt, để
        // context còn sống sau `Device` này không giữ chúng mãi.
        for ptr in self.mem.bases() {
            self.free_ptr(ptr);
        }
        if self.stream != 0 {
            // SAFETY: stream do open tạo, mọi kernel đã sync trước khi drop.
            unsafe { (self.api.stream_destroy)(self.stream as *mut c_void) };
        }
        if self.module != 0 {
            // SAFETY: module do cuModuleLoadDataEx của context này.
            unsafe { (self.api.unload)(self.module as *mut c_void) };
        }
        // SAFETY: mỗi open một lần retain.
        unsafe { (self.api.release)(self.device) };
    }
}
