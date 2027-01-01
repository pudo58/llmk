//! The decoder owns CUDA objects. Only its synchronous forward call can access them.
//! Worker threads and independent CPU decoders see no device.
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(any(windows, target_os = "linux"))]
use super::rt::Runtime;

static RESERVED: AtomicBool = AtomicBool::new(false);

struct Reservation;

impl Drop for Reservation {
    fn drop(&mut self) {
        RESERVED.store(false, Ordering::Release);
    }
}

pub(crate) struct Owner {
    // Drop the runtime (including streams) before releasing the reservation.
    #[cfg(any(windows, target_os = "linux"))]
    runtime: Option<Box<Runtime>>,
    _reservation: Reservation,
}

impl Owner {
    // Reserve before opening the GGUF or allocating the RAM cache. All failures unwind via Drop.
    pub(crate) fn reserve() -> Result<Self, String> {
        RESERVED
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| {
                llmk_env::tr!(
                    "GPU đang được decoder khác sử dụng",
                    "GPU is in use by another decoder"
                )
                .to_owned()
            })?;
        Ok(Self {
            #[cfg(any(windows, target_os = "linux"))]
            runtime: None,
            _reservation: Reservation,
        })
    }

    pub(crate) fn attach(&mut self, session: &llmk_core::Session) -> Result<(), String> {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.runtime = Some(Box::new(
                super::rt::open(session).map_err(|e| e.to_string())?,
            ));
            Ok(())
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = session;
            Err(llmk_env::tr!(
                "GPU cần driver NVIDIA trên Windows hoặc Linux",
                "GPU needs the NVIDIA driver on Windows or Linux"
            )
            .into())
        }
    }

    /// Ghim RAM của các expert `session` đã nạp, còn `left` byte chưa nạp, khi máy còn trống ít nhất `least` byte
    /// (`Runtime::pin_ram`).
    pub(crate) fn pin_ram(
        &mut self,
        session: &llmk_core::Session,
        left: u64,
        least: u64,
    ) -> Result<(), String> {
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = (session, left, least);
        #[cfg(any(windows, target_os = "linux"))]
        self.runtime
            .as_mut()
            .expect("attached")
            .pin_ram(session, left, least)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub(crate) fn reset(&mut self, keep_experts: bool) -> Result<(), String> {
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = keep_experts;
        #[cfg(any(windows, target_os = "linux"))]
        self.runtime
            .as_mut()
            .expect("attached")
            .reset(keep_experts)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Xem `Runtime::next_turn`.
    pub(crate) fn next_turn(&mut self, batch: bool) -> Result<(), String> {
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = batch;
        #[cfg(any(windows, target_os = "linux"))]
        self.runtime
            .as_mut()
            .expect("attached")
            .next_turn(batch)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub(crate) fn install<T>(&mut self, f: impl FnOnce() -> T) -> T {
        #[cfg(any(windows, target_os = "linux"))]
        let _scope = scoped::enter(&mut self.runtime);
        f()
    }
}

#[cfg(any(windows, target_os = "linux"))]
pub(super) use scoped::access;

#[cfg(any(windows, target_os = "linux"))]
mod scoped {
    use super::Runtime;
    use std::cell::Cell;

    // Move the box, never a borrowed pointer. A callback under Access may only do host work.
    enum Binding {
        Idle,
        Bound(Box<Runtime>),
        Busy,
    }
    thread_local! {
        static CURRENT: Cell<Binding> = const { Cell::new(Binding::Idle) };
    }

    pub(super) struct Scope<'a>(&'a mut Option<Box<Runtime>>);

    pub(super) fn enter(owner: &mut Option<Box<Runtime>>) -> Scope<'_> {
        let rt = owner.take().expect("attached");
        CURRENT.set(Binding::Bound(rt));
        Scope(owner)
    }

    impl Drop for Scope<'_> {
        fn drop(&mut self) {
            let Binding::Bound(rt) = CURRENT.replace(Binding::Idle) else {
                unreachable!("runtime still borrowed")
            };
            *self.0 = Some(rt);
        }
    }

    pub(in crate::gpu) struct Access(Option<Box<Runtime>>);

    pub(in crate::gpu) fn access() -> Access {
        match CURRENT.replace(Binding::Busy) {
            Binding::Bound(rt) => Access(Some(rt)),
            Binding::Idle => Access(None),
            Binding::Busy => panic!("recursive GPU access"),
        }
    }

    impl Access {
        pub(in crate::gpu) fn as_ref(&self) -> Option<&Runtime> {
            self.0.as_deref()
        }
        pub(in crate::gpu) fn as_mut(&mut self) -> Option<&mut Runtime> {
            self.0.as_deref_mut()
        }
    }

    impl Drop for Access {
        fn drop(&mut self) {
            CURRENT.set(self.0.take().map_or(Binding::Idle, Binding::Bound));
        }
    }
}

/// Tên card chỉ đọc được khi runtime đang gắn, và trùng tên driver báo.
#[cfg(any(windows, target_os = "linux"))]
#[test]
fn card_name_needs_an_attached_runtime() {
    let Some(dev) = super::drv::open_or_skip() else {
        return;
    };
    let name = dev.name().unwrap();
    let mut runtime = Some(Box::new(Runtime::bare(dev, name.clone())));
    {
        let _scope = scoped::enter(&mut runtime);
        assert_eq!(super::card_name(), Some(name));
    }
    assert_eq!(super::card_name(), None);
}

#[test]
fn reservation_is_exclusive_and_released_on_error() {
    let owner = Owner::reserve().unwrap();
    assert!(
        std::thread::spawn(|| Owner::reserve().is_err())
            .join()
            .unwrap()
    );
    assert!(Owner::reserve().is_err());
    drop(owner);
    let missing = std::path::Path::new("missing-llmk-owner-test.gguf");
    assert!(crate::GreedyDecoder::open_mode(missing, 0, 0, true).is_err());
    assert!(Owner::reserve().is_ok());
}
