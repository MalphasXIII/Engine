use std::ffi::c_void;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EngStr {
    pub data: *const u8,
    pub size: usize,
}
impl From<&str> for EngStr {
    fn from(value: &str) -> Self {
        Self {
            data: value.as_ptr(),
            size: value.len(),
        }
    }
}
#[repr(C)]
pub struct Options {
    pub struct_size: u32,
    pub default_mode: i32,
    pub model: EngStr,
    pub engram: EngStr,
    pub draft: EngStr,
    pub search_dirs: *const EngStr,
    pub search_dir_count: usize,
    pub vram_limit_bytes: u64,
    pub ram_limit_bytes: u64,
    pub context_max: u32,
    pub cpu_threads: u32,
    pub max_skipped_weight: f32,
    pub speculation: u32,
}
#[repr(C)]
pub struct Message {
    pub role: i32,
    pub has_reasoning: u32,
    pub content: EngStr,
    pub reasoning: EngStr,
}
#[repr(C)]
pub struct Request {
    pub struct_size: u32,
    pub mode: i32,
    pub messages: *const Message,
    pub message_count: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: u32,
    pub reasoning_effort: u32,
    pub has_seed: u32,
    pub reserved: u32,
    pub seed: u64,
}
#[repr(C)]
pub struct Segment {
    pub text: EngStr,
    pub control: u32,
    pub reserved: u32,
}
#[repr(C)]
#[derive(Default)]
pub struct Finish {
    pub struct_size: u32,
    pub reason: i32,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub context_max: u32,
}
#[repr(C)]
pub struct Metrics {
    pub struct_size: u32,
    pub state: i32,
    pub mode: i32,
    pub context_tokens: u32,
    pub context_max: u32,
    pub reserved: u32,
    pub ttft_ms: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub average_tps: f64,
    pub ssd_read_bytes_per_s: f64,
    pub cache_hit_rate: f64,
    pub speculative_accept_rate: f64,
    pub skipped_weight: f64,
    pub cpu_percent: f64,
    pub gpu_percent: f64,
    pub vram_used: u64,
    pub vram_total: u64,
    pub ram_used: u64,
    pub ram_total: u64,
    pub experts_vram: u64,
    pub experts_ram: u64,
    pub experts_loaded_from_ssd: u64,
}
pub type Text = unsafe extern "C" fn(*mut c_void, i32, *const u8, usize) -> i32;
pub type Progress = unsafe extern "C" fn(*mut c_void, u64, u64) -> i32;
