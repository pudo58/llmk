use super::*;
use crate::decoder::DecoderError;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};

/// Router và vòng decode chạy trên cùng luồng. Chỉ giữ một lượt cho tới khi biết
/// số bước được nhận. Khoá (hàng, lớp) cũng đưa lô về thứ tự từng bước.
type Rows = BTreeMap<(usize, usize), ([u32; ROUTE_SLOTS], u8)>;

thread_local! {
    static ROWS: RefCell<Option<Rows>> = const { RefCell::new(None) };
}

pub(crate) struct RouteTrace(BufWriter<File>);

pub(crate) fn trace_route(row: usize, layer: usize, route: Routed<'_>) {
    super::super::habit::step(layer, route.ids());
    ROWS.with_borrow_mut(|slot| {
        if let Some(rows) = slot {
            // Replay có thể đổi cờ trúng. Giữ số liệu của lượt kiểm đầu tiên.
            rows.entry((row, layer)).or_insert_with(|| {
                let ids = route.ids().try_into().expect("router GPU chọn 8 expert");
                let mask = (0..ROUTE_SLOTS).fold(0, |m, i| m | (u8::from(route.hit(i)) << i));
                (ids, mask)
            });
        }
    });
}

fn trace_error(err: std::io::Error) -> DecoderError {
    DecoderError::Layout(format!("LLMK_ROUTE_TRACE: {err}"))
}

impl RouteTrace {
    pub(crate) fn open(gpu: bool) -> Result<Option<Self>, DecoderError> {
        if !gpu {
            return Ok(None);
        }
        let Some(path) = llmk_env::ROUTE_TRACE.os() else {
            return Ok(None);
        };
        let path = std::path::Path::new(&path);
        let file = File::create_new(path).map_err(|err| {
            DecoderError::Layout(format!("LLMK_ROUTE_TRACE {}: {err}", path.display()))
        })?;
        ROWS.replace(Some(Rows::new()));
        Ok(Some(Self(BufWriter::new(file))))
    }

    pub(crate) fn commit(&mut self, step: u32, accepted: usize) -> Result<(), DecoderError> {
        ROWS.with_borrow_mut(|slot| {
            let rows = slot.as_mut().expect("đã mở trace");
            write_rows(&mut self.0, rows, step, accepted).map_err(trace_error)?;
            rows.clear();
            Ok(())
        })
    }

    pub(crate) fn finish(mut self) -> Result<(), DecoderError> {
        self.0.flush().map_err(trace_error)
    }
}

impl Drop for RouteTrace {
    fn drop(&mut self) {
        ROWS.replace(None);
    }
}

fn write_rows(
    out: &mut impl Write,
    rows: &Rows,
    step: u32,
    accepted: usize,
) -> std::io::Result<()> {
    for (&(row, layer), (ids, mask)) in rows.range(..(accepted, 0)) {
        write!(out, "{} {layer}", step as usize + row)?;
        for id in ids {
            write!(out, " {id}")?;
        }
        writeln!(out, " {mask}")?;
    }
    Ok(())
}

#[test]
fn trace_keeps_first_mask_and_discards_rejected_rows() {
    ROWS.replace(Some(Rows::new()));
    let mut rb = [0; ROUTE_WORDS];
    rb[..8].copy_from_slice(&[7, 6, 5, 4, 3, 2, 1, 0]);
    rb[16] = 1;
    rb[23] = 1;
    for t in 0..3 {
        trace_route(t, 2, Routed::new(&rb, 8));
    }
    rb[16] = 0;
    trace_route(0, 2, Routed::new(&rb, 8));
    let rows = ROWS.take().unwrap();
    let mut out = Vec::new();
    write_rows(&mut out, &rows, 4, 2).unwrap();
    assert_eq!(out, b"4 2 7 6 5 4 3 2 1 0 129\n5 2 7 6 5 4 3 2 1 0 129\n");
}
