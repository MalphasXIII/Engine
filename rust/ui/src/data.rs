use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Window {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub maximized: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub version: u32,
    pub mode: String,
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: Option<u32>,
    pub reasoning_effort: u8,
    pub theme: String,
    pub font_size: u32,
    pub window: Window,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            version: 1,
            mode: "approx".into(),
            temperature: 1.,
            top_p: 1.,
            max_tokens: None,
            reasoning_effort: 75,
            theme: "system".into(),
            font_size: 14,
            window: Window {
                x: 0,
                y: 0,
                w: 1200,
                h: 800,
                maximized: false,
            },
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
    pub mode: String,
    pub stopped: bool,
}
impl Message {
    pub fn new(role: &str, content: String, mode: &str) -> Self {
        Self {
            role: role.into(),
            content,
            reasoning: None,
            mode: mode.into(),
            stopped: false,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Conversation {
    pub version: u32,
    pub id: String,
    pub title: String,
    pub created: u64,
    pub updated: u64,
    pub messages: Vec<Message>,
}
static SERIAL: AtomicU64 = AtomicU64::new(0);
pub fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
pub fn new_id() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let suffix = (u64::from(std::process::id()) << 32) ^ SERIAL.fetch_add(1, Ordering::Relaxed);
    format!("{now:016x}{suffix:016x}")
}
pub fn valid_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|c| c.is_ascii_hexdigit())
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
pub fn load_conversation(path: &Path) -> io::Result<Conversation> {
    let c: Conversation = serde_json::from_slice(&fs::read(path)?)?;
    if c.version != 1
        || !valid_id(&c.id)
        || path.file_stem().and_then(|s| s.to_str()) != Some(&c.id)
        || c.messages
            .iter()
            .any(|m| !matches!(m.role.as_str(), "system" | "user" | "assistant"))
    {
        return Err(invalid("invalid conversation or unsupported data version"));
    }
    Ok(c)
}
pub fn save_conversation(root: &Path, conversation: &Conversation) -> io::Result<()> {
    if !valid_id(&conversation.id) || conversation.version != 1 {
        return Err(invalid("invalid conversation id or version"));
    }
    write_json(
        &root
            .join("conversations")
            .join(format!("{}.json", conversation.id)),
        conversation,
    )
}
pub fn load_settings(root: &Path) -> io::Result<Settings> {
    let s: Settings = serde_json::from_slice(&fs::read(root.join("settings.json"))?)?;
    if s.version != 1
        || !matches!(s.mode.as_str(), "exact" | "performance" | "approx")
        || !matches!(s.theme.as_str(), "light" | "dark" | "system")
        || !(0. ..=2.).contains(&s.temperature)
        || !(0. ..=1.).contains(&s.top_p)
        || s.top_p == 0.
        || s.reasoning_effort > 100
        || !(8..=96).contains(&s.font_size)
        || s.window.w < 320
        || s.window.h < 240
        || s.max_tokens == Some(0)
    {
        return Err(invalid("invalid settings or unsupported data version"));
    }
    Ok(s)
}
pub fn save_settings(root: &Path, settings: &Settings) -> io::Result<()> {
    if settings.version != 1 {
        return Err(invalid("unsupported settings version"));
    }
    write_json(&root.join("settings.json"), settings)
}
fn write_json(path: &Path, value: &impl Serialize) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| invalid("missing parent directory"))?;
    fs::create_dir_all(parent)?;
    match fs::read(path) {
        Ok(previous) => {
            let previous: serde_json::Value = serde_json::from_slice(&previous)?;
            if previous["version"].as_u64() != Some(1) {
                return Err(invalid("unsupported existing data version"));
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let tmp = parent.join(format!(".{}.tmp", new_id()));
    let result = (|| {
        let mut file = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        serde_json::to_writer(&mut file, value)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}
