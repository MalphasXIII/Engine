#![allow(dead_code)]
#[path = "../../src/abi.rs"]
mod abi;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
struct Engine {
    cancelled: AtomicBool,
    model: String,
}

#[unsafe(no_mangle)]
pub extern "C" fn eng_abi_version() -> u32 {
    1
}
// SAFETY: this test DLL is called through the eng_core.h ABI.
#[unsafe(no_mangle)]
unsafe extern "C" fn eng_create(
    options: *const abi::Options,
    progress: abi::Progress,
    user: *mut c_void,
    output: *mut *mut c_void,
    _: *mut u8,
    _: usize,
) -> i32 {
    // SAFETY: the ABI caller supplies initialized options and writable output storage.
    unsafe {
        *output = std::ptr::null_mut();
        if options.is_null() || (*options).model.data.is_null() {
            return 1;
        }
        let model = String::from_utf8_lossy(std::slice::from_raw_parts(
            (*options).model.data,
            (*options).model.size,
        ))
        .into_owned();
        if model.contains("load-error") {
            return 4;
        }
        for tick in 1..=4 {
            if model.contains("slow") {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            if progress(user, tick, 4) != 0 {
                return 7;
            }
        }
        *output = Box::into_raw(Box::new(Engine {
            cancelled: AtomicBool::new(false),
            model,
        }))
        .cast();
    }
    0
}
// SAFETY: the caller passes a live handle created above or a null pointer.
#[unsafe(no_mangle)]
unsafe extern "C" fn eng_destroy(handle: *mut c_void) {
    // SAFETY: ownership of a non-null handle is returned exactly once.
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle.cast::<Engine>()));
        }
    }
}
#[unsafe(no_mangle)]
unsafe extern "C" fn eng_cancel(handle: *mut c_void) {
    // SAFETY: the handle stays alive throughout the call.
    unsafe { &*handle.cast::<Engine>() }
        .cancelled
        .store(true, Ordering::Release);
}
#[unsafe(no_mangle)]
unsafe extern "C" fn eng_generate(
    handle: *mut c_void,
    _: *const abi::Request,
    sink: abi::Text,
    user: *mut c_void,
    finish: *mut abi::Finish,
    _: *mut u8,
    _: usize,
) -> i32 {
    // SAFETY: the fixture caller holds the engine live and supplies writable finish storage.
    unsafe {
        let engine = &*handle.cast::<Engine>();
        (*finish).prompt_tokens = 1;
        (*finish).context_max = 128;
        for code in 1..=8 {
            if engine.model.contains(&format!("error-{code}")) {
                return code;
            }
        }
        for (kind, bytes) in [(0, "Cœur factice".as_bytes()), (1, "été 🌞".as_bytes())] {
            if engine.model.contains("slow") {
                std::thread::sleep(std::time::Duration::from_millis(80));
            }
            if engine.cancelled.swap(false, Ordering::AcqRel)
                || sink(user, kind, bytes.as_ptr(), bytes.len()) != 0
            {
                return 7;
            }
        }
        if engine.model.contains("bad-utf8") && sink(user, 1, b"\xff".as_ptr(), 1) != 0 {
            return 7;
        }
        (*finish).reason = 0;
        (*finish).completion_tokens = 2;
    }
    0
}
/// Writes the prompt back, control tokens between «», then calls a tool.
#[unsafe(no_mangle)]
unsafe extern "C" fn eng_generate_segments(
    _: *mut c_void,
    request: *const abi::Request,
    segments: *const abi::Segment,
    count: usize,
    sink: abi::Text,
    user: *mut c_void,
    finish: *mut abi::Finish,
    _: *mut u8,
    _: usize,
) -> i32 {
    // SAFETY: the host supplies `count` live segments and writable finish storage.
    unsafe {
        if !(*request).messages.is_null() || (*request).message_count != 0 {
            return 1;
        }
        let mut echo = String::new();
        for s in std::slice::from_raw_parts(segments, count) {
            let bytes = std::slice::from_raw_parts(s.text.data, s.text.size);
            let text = String::from_utf8_lossy(bytes);
            if s.control == 1 {
                echo += &format!("«{text}»");
            } else {
                echo += &text;
            }
        }
        for (kind, text) in [
            (0, "réflexion"),
            (1, echo.as_str()),
            (2, "[TOOL_CALLS]"),
            (1, "meteo"),
            (2, "[ARGS]"),
            (1, "{\"ville\":"),
            (1, "\"Lyon\"}"),
            (2, "[TOOL_CALLS]"),
            (1, "heure"),
            (2, "[ARGS]"),
        ] {
            if sink(user, kind, text.as_ptr(), text.len()) != 0 {
                return 7;
            }
        }
        (*finish).reason = 0;
    }
    0
}
#[unsafe(no_mangle)]
unsafe extern "C" fn eng_probe(
    handle: *mut c_void,
    name: *const u8,
    buffer: *mut u8,
    capacity: usize,
) -> usize {
    // SAFETY: the host passes a live engine, a terminated name and a buffer of the given capacity.
    unsafe {
        let name = std::ffi::CStr::from_ptr(name.cast());
        let long = format!("[{}0]", "0,".repeat(20_000));
        let answer: &[u8] = if handle.is_null() {
            b""
        } else if !(*handle.cast::<Engine>()).model.contains("with-tools") {
            b""
        } else if name == c"tools" {
            b"{\"format\":\"nemochonk\"}"
        } else if name == c"cycles" {
            long.as_bytes()
        } else {
            b""
        };
        if capacity > answer.len() {
            std::ptr::copy_nonoverlapping(answer.as_ptr(), buffer, answer.len());
            *buffer.add(answer.len()) = 0;
        }
        answer.len()
    }
}
#[unsafe(no_mangle)]
unsafe extern "C" fn eng_get_metrics(_: *mut c_void, metrics: *mut abi::Metrics) -> i32 {
    // SAFETY: the host supplies a writable full metrics structure.
    unsafe {
        (*metrics).state = 1;
        (*metrics).mode = 1;
        (*metrics).context_max = 128;
        (*metrics).ttft_ms = f64::NAN;
        (*metrics).vram_used = u64::MAX;
    }
    0
}
#[unsafe(no_mangle)]
unsafe extern "C" fn eng_model_id(_: *mut c_void, buffer: *mut u8, capacity: usize) -> usize {
    let name = b"mock-core";
    if capacity > 0 && !buffer.is_null() {
        let n = name.len().min(capacity - 1);
        // SAFETY: the host supplies at least capacity bytes, with no overlap with this constant.
        unsafe {
            std::ptr::copy_nonoverlapping(name.as_ptr(), buffer, n);
            *buffer.add(n) = 0;
        }
    }
    name.len()
}
