//! The window: its state, what each click and key does, and what is drawn.
mod live;
mod load;

use crate::paint::{Align, CODE_HEAD, DARK, DOT, Face, Gfx, Item, Kind, LIGHT, PAD, ROW_PAD, Rect, Text, Theme, blend, rect};
use crate::strings as tr;
use eng_ui::Session;
use eng_ui::client::{Client, Endpoint, StreamEvent, loaded_model};
use eng_ui::data::{self, Conversation, Settings};
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{COLORREF, ERROR_CANCELLED, HANDLE, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::D2D_SIZE_U;
use windows::Win32::Graphics::Direct2D::*;
use windows::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize,
};
use windows::Win32::System::DataExchange::*;
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, LoadLibraryW};
use windows::Win32::System::Memory::*;
use windows::Win32::System::SystemInformation::GetLocalTime;
use windows::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW};
use windows::Win32::UI::HiDpi::{GetDpiForSystem, GetDpiForWindow, GetSystemMetricsForDpi};
use windows::Win32::UI::Input::KeyboardAndMouse::*;
use windows::Win32::UI::Shell::{
    FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog, IShellItem,
    SHCreateItemFromParsingName, SIGDN_FILESYSPATH,
};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{PCWSTR, w};

const WAKE: u32 = WM_APP + 1;
const WM_MOUSELEAVE: u32 = 0x2a3;
const WM_NCMOUSELEAVE: u32 = 0x2a2;
const EM_SETCUEBANNER: u32 = 0x1501;
const EM_GETLINECOUNT: u32 = 0xba;
const EM_SETSEL: u32 = 0xb1;
const EM_SETBKGNDCOLOR: u32 = WM_USER + 67;
const EM_SETCHARFORMAT: u32 = WM_USER + 68;
const EM_SETEVENTMASK: u32 = WM_USER + 69;
const EM_SETTEXTMODE: u32 = WM_USER + 89;
const EN_CHANGE: usize = 0x300;
const SEARCH: usize = 1;
const RENAME: usize = 2;
const COMPOSER: usize = 3;
const FRAME: Duration = Duration::from_millis(34);
const EMPTY: &str = "";
const GIB: f64 = 1073741824.;
/// The measures shown are averages over this time.
const SMOOTHING: Duration = Duration::from_secs(10);
/// Longest time the graphs can show.
const MEMORY: Duration = Duration::from_secs(15 * 60);
/// Heights of the bar at the top of the window, of the one at its foot, and of the head of a page.
const TOP: f32 = 44.;
const FOOT: f32 = 28.;
const HEAD: f32 = TOP + 64.;
/// Top of the list of conversations.
const LIST: f32 = TOP + 96.;
/// Width of one of the three buttons of the window.
const CAPTION: f32 = 46.;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}
fn window_text(hwnd: HWND) -> String {
    // SAFETY: hwnd is owned by the UI thread and the buffer includes room for the terminator.
    unsafe {
        let count = GetWindowTextLengthW(hwnd).max(0) as usize;
        let mut text = vec![0; count + 1];
        let count = GetWindowTextW(hwnd, &mut text).max(0) as usize;
        String::from_utf16_lossy(&text[..count.min(text.len())])
            .replace("\r\n", "\n")
            .replace('\r', "\n")
    }
}
fn set_text(hwnd: HWND, text: &str) {
    // SAFETY: text remains alive throughout the synchronous call.
    unsafe {
        let _ = SetWindowTextW(hwnd, PCWSTR(wide(text).as_ptr()));
    }
}
fn send(hwnd: HWND, message: u32, first: usize, second: isize) -> isize {
    // SAFETY: callers send control messages to windows owned by this UI thread.
    unsafe { SendMessageW(hwnd, message, WPARAM(first), LPARAM(second)).0 }
}
fn show(hwnd: HWND, show: bool) {
    // SAFETY: hwnd is a window owned by the UI thread.
    unsafe {
        if IsWindowVisible(hwnd).as_bool() != show {
            let _ = ShowWindow(hwnd, if show { SW_SHOW } else { SW_HIDE });
        }
    }
}
fn focus(hwnd: HWND) {
    // SAFETY: hwnd is a window owned by the UI thread.
    unsafe {
        let _ = SetFocus(hwnd);
    }
}
fn post(handle: isize) {
    // SAFETY: the integer preserves the HWND value. A destroyed window causes an error.
    unsafe {
        let _ = PostMessageW(HWND(handle as *mut _), WAKE, WPARAM(0), LPARAM(0));
    }
}
fn invalidate(hwnd: HWND) {
    // SAFETY: this invalidates the live UI window and retains no pointer.
    unsafe {
        let _ = InvalidateRect(hwnd, None, false);
    }
}
fn colorref(c: u32) -> COLORREF {
    COLORREF((c & 0xff) << 16 | (c & 0xff00) | c >> 16)
}
fn system_dark() -> bool {
    let (mut value, mut size) = (1u32, 4u32);
    // SAFETY: the output is a DWORD and its size is given.
    unsafe {
        let _ = RegGetValueW(
            HKEY_CURRENT_USER,
            w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),
            w!("AppsUseLightTheme"),
            RRF_RT_REG_DWORD,
            None,
            Some((&mut value as *mut u32).cast()),
            Some(&mut size),
        );
    }
    value == 0
}
/// The time at which this day started, in Unix seconds.
fn midnight() -> u64 {
    // SAFETY: takes no argument.
    let t = unsafe { GetLocalTime() };
    data::timestamp().saturating_sub(u64::from(t.wHour) * 3600 + u64::from(t.wMinute) * 60 + u64::from(t.wSecond))
}
/// The mark of the program: a K made of squares, on a grid of ten.
const MARK: [(f32, f32, f32, f32); 6] =
    [(0., 0., 3., 10.), (4., 4., 2., 2.), (6., 2., 2., 2.), (8., 0., 2., 2.), (6., 6., 2., 2.), (8., 8., 2., 2.)];
fn icon() -> windows::core::Result<HICON> {
    const SIDE: usize = 64;
    let mut pixels = vec![0u32; SIDE * SIDE];
    for (i, p) in pixels.iter_mut().enumerate() {
        // Ten squares of five pixels in the middle of a black tile.
        let (x, y) = ((i % SIDE) as f32, (i / SIDE) as f32);
        let (u, v) = ((x - 7.) / 5., (y - 7.) / 5.);
        let on = MARK
            .iter()
            .any(|m| u >= m.0 && u < m.0 + m.2 && v >= m.1 && v < m.1 + m.3);
        *p = if on { 0xffedbf4d } else { 0xff141414 };
    }
    let mask = [0u8; SIDE * SIDE / 8];
    // SAFETY: both arrays have the size of the image.
    unsafe { CreateIcon(None, SIDE as i32, SIDE as i32, 1, 32, mask.as_ptr(), pixels.as_ptr().cast()) }
}
fn known_name(id: &str) -> &str {
    let low = id.to_lowercase();
    tr::KNOWN.iter().find(|m| low.contains(m.1)).map_or(id, |m| m.0)
}
fn copy(hwnd: HWND, text: &str) -> bool {
    let units = wide(&text.replace('\n', "\r\n"));
    // SAFETY: the block holds all units; the clipboard owns it once SetClipboardData succeeds.
    unsafe {
        if OpenClipboard(hwnd).is_err() {
            return false;
        }
        let _ = EmptyClipboard();
        let done = GlobalAlloc(GMEM_MOVEABLE, units.len() * 2).is_ok_and(|block| {
            let to = GlobalLock(block).cast::<u16>();
            if to.is_null() {
                return false;
            }
            std::ptr::copy_nonoverlapping(units.as_ptr(), to, units.len());
            let _ = GlobalUnlock(block);
            SetClipboardData(13, HANDLE(block.0)).is_ok()
        });
        let _ = CloseClipboard();
        done
    }
}

enum Update {
    Loaded(Settings, Vec<Conversation>, Vec<String>),
    Metrics(Value),
    Models(Vec<Model>),
    ModelFailed(String),
    /// A folder chosen for a model, and the answer of the engine.
    Folder(Result<(), String>),
    /// The server was started (true) or stopped (false), or why it was not.
    Server(bool, Result<(), String>),
    Offline,
    Text(u64, String, bool),
    Finished(u64, Result<(), String>),
    Error(String),
}
enum Disk {
    Save(Conversation),
    Delete(String),
    Settings(Settings),
}
type Cancel = Arc<Mutex<(bool, Option<TcpStream>)>>;
type Updates = mpsc::SyncSender<Update>;

fn notify(tx: &Updates, handle: isize, update: Update) -> bool {
    if tx.send(update).is_err() {
        return false;
    }
    post(handle);
    true
}
fn disk_worker(root: PathBuf, rx: mpsc::Receiver<Disk>, tx: Updates, handle: isize) {
    let mut errors = Vec::new();
    let settings = match data::load_settings(&root) {
        Ok(value) => value,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Settings::default(),
        Err(e) => {
            errors.push(e.to_string());
            Settings::default()
        }
    };
    let mut conversations = Vec::new();
    match std::fs::read_dir(root.join("conversations")) {
        Ok(entries) => {
            for entry in entries {
                match entry {
                    Ok(entry) if entry.path().extension().is_some_and(|s| s == "json") => {
                        match data::load_conversation(&entry.path()) {
                            Ok(c) => conversations.push(c),
                            Err(error) => errors
                                .push(format!("{}: {error}", entry.file_name().to_string_lossy())),
                        }
                    }
                    Ok(_) => {}
                    Err(error) => errors.push(error.to_string()),
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => errors.push(e.to_string()),
    }
    conversations.sort_by_key(|c| std::cmp::Reverse(c.updated));
    if !notify(&tx, handle, Update::Loaded(settings, conversations, errors)) {
        return;
    }
    while let Ok(command) = rx.recv() {
        let result = match command {
            Disk::Save(c) => data::save_conversation(&root, &c),
            Disk::Settings(s) => data::save_settings(&root, &s),
            Disk::Delete(id) if data::valid_id(&id) => {
                match std::fs::remove_file(root.join("conversations").join(format!("{id}.json"))) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                    other => other,
                }
            }
            Disk::Delete(_) => continue,
        };
        if let Err(error) = result
            && !notify(&tx, handle, Update::Error(error.to_string()))
        {
            // The window is gone: the remaining saves still have to be done.
            continue;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Page {
    Chat,
    Live,
    Models,
    Settings,
    Diagnostic,
}
/// What a click on a zone of the window does.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Act {
    New,
    Open(usize),
    Rename(usize),
    AskDelete(usize),
    Delete(usize),
    Keep,
    Go(Page),
    Send,
    Stop,
    Retry,
    CopyMessage(usize),
    CopyCode(usize, usize),
    Thought(usize),
    Panel,
    Bottom,
    Mode(&'static str),
    Effort(u8),
    NextEffort,
    Temperature(i32),
    TopP(i32),
    Limit(Option<u32>),
    Theme(&'static str),
    Font(i32),
    CopyReport,
    /// Load this one of the models of the engine.
    Model(usize),
    /// Take the model out of memory; asks first while the engine works.
    Unload,
    UnloadAnyway,
    KeepLoaded,
    /// Leave the loading screen; the loading goes on.
    HideLoading,
    /// Choose the folder of this one.
    Browse(usize),
    /// Minutes shown by the graphs.
    Span(u64),
    /// Not a button: gives the keyboard to the message being written.
    Compose,
}
#[derive(Clone, Copy, PartialEq, PartialOrd, Default, Debug)]
struct Place {
    item: usize,
    piece: usize,
    offset: u32,
}
#[derive(Clone, Copy, PartialEq)]
enum Drag {
    None,
    Select,
    Scroll(f32),
}

/// A line of the list on the left: its position, and a conversation or the title of a day.
type Row = (f32, Option<usize>, &'static str);

/// A model the engine offers.
#[derive(Clone, PartialEq)]
struct Model {
    id: String,
    name: String,
    /// The modes it has; none when the engine does not say.
    modes: Vec<String>,
    loaded: bool,
    folder: Option<String>,
    /// False when its files are not in the folder.
    found: bool,
    bytes: Option<f64>,
}

/// One reading of the engine, for the graphs.
struct Sample {
    at: Instant,
    write: Option<f64>,
    read: Option<f64>,
}
/// One pass of the engine: its length, the positions verified, the tokens kept.
#[derive(Clone, Copy)]
struct Cycle {
    n: u64,
    ms: f64,
    rows: usize,
    kept: usize,
}

/// A line of the picture of a cycle: a part of the machine or a step.
#[derive(Clone)]
struct Track {
    id: String,
    /// The name that the engine gives, if any.
    name: Option<String>,
    /// Load between 0 and 1 for a part, milliseconds for a step.
    value: Option<f64>,
    computed: bool,
    /// Share of work in each slice of the cycle.
    busy: Vec<f64>,
}
/// What parts and steps do during a cycle.
#[derive(Clone)]
struct Timeline {
    ms: f64,
    example: bool,
    parts: Vec<Track>,
    steps: Vec<Track>,
}
impl Timeline {
    fn read(v: &Value) -> Option<Self> {
        let tracks = |list: &Value, key: &str| -> Vec<Track> {
            let list = list.as_array().into_iter().flatten().take(16);
            list.filter_map(|v| {
                let busy = v["busy"].as_array()?.iter().take(1000);
                Some(Track {
                    id: v["id"].as_str()?.into(),
                    name: v["name"].as_str().map(Into::into),
                    value: v[key].as_f64(),
                    computed: v["computed"] == true,
                    busy: busy.map(|b| b.as_f64().unwrap_or(0.).clamp(0., 1.)).collect(),
                })
            })
            .collect()
        };
        // A part of the machine that the engine does not follow is said to be so, not left out.
        let mut given = tracks(&v["tracks"], "load");
        let mut parts: Vec<Track> = tr::PARTS
            .iter()
            .map(|id| match given.iter().position(|p| p.id == *id) {
                Some(i) => given.remove(i),
                None => Track {
                    id: (*id).into(),
                    name: None,
                    value: None,
                    computed: false,
                    busy: Vec::new(),
                },
            })
            .collect();
        parts.append(&mut given);
        Some(Self {
            ms: v["ms"].as_f64()?,
            example: v["example"] == true,
            parts,
            steps: tracks(&v["steps"], "ms"),
        })
    }
    /// Mean of several readings, with the lines of the last one.
    fn mean(all: &[&Self]) -> Option<Self> {
        let mut out = (*all.last()?).clone();
        let average = |values: Vec<f64>| values.iter().sum::<f64>() / values.len().max(1) as f64;
        out.ms = average(all.iter().map(|t| t.ms).collect());
        for (steps, lines) in [(false, &mut out.parts), (true, &mut out.steps)] {
            for line in lines {
                let same: Vec<&Track> = all
                    .iter()
                    .flat_map(|t| if steps { &t.steps } else { &t.parts })
                    .filter(|o| o.id == line.id && o.busy.len() == line.busy.len())
                    .collect();
                let values: Vec<f64> = same.iter().filter_map(|o| o.value).collect();
                line.value = (!values.is_empty()).then(|| average(values));
                for (i, b) in line.busy.iter_mut().enumerate() {
                    *b = average(same.iter().map(|o| o.busy[i]).collect());
                }
            }
        }
        Some(out)
    }
}

/// What starts and stops the server: `kroll-launch.exe` beside this program, with the command line of the
/// server in `moteur.txt`. The server it starts outlives the window.
struct Keeper {
    launcher: PathBuf,
    /// The model of that server, shown while it is not running.
    model: Model,
}
impl Keeper {
    fn find() -> Option<Self> {
        let here = std::env::current_exe().ok()?;
        let launcher = here.with_file_name("kroll-launch.exe");
        let line = std::fs::read_to_string(here.with_file_name("moteur.txt")).ok()?;
        let line = line.trim_start_matches('\u{feff}').lines().next()?.trim();
        // The program is the first word, between quotes or not.
        let program = match line.strip_prefix('"') {
            Some(rest) => rest.split('"').next()?,
            None => line.split(' ').next()?,
        };
        if program.is_empty() || !launcher.is_file() {
            return None;
        }
        let config = Path::new(program).with_file_name("config").join("engine.json");
        let config: Value = std::fs::read(config)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let file = config["model"].as_str().unwrap_or("");
        Some(Self {
            launcher,
            model: Model {
                id: String::new(),
                name: if file.is_empty() { tr::MODEL.into() } else { known_name(file).into() },
                modes: Vec::new(),
                loaded: false,
                folder: Path::new(file).parent().map(|p| p.display().to_string()).filter(|p| !p.is_empty()),
                found: true,
                bytes: None,
            },
        })
    }
}

struct Ui {
    /// True while the picture of the cycle is on screen: the engine measures it only then.
    watching: Arc<AtomicBool>,
    loading: Option<load::Loading>,
    hwnd: HWND,
    search: HWND,
    rename: HWND,
    composer: HWND,
    factory: ID2D1Factory,
    text: Text,
    gfx: Option<Gfx>,
    dpi: f32,
    settings: Settings,
    conversations: Vec<Conversation>,
    filtered: Vec<usize>,
    active: Option<usize>,
    session: Session,
    generation: Option<(u64, Cancel)>,
    started: Instant,
    failure: Option<String>,
    tx: Updates,
    rx: mpsc::Receiver<Update>,
    disk: mpsc::Sender<Disk>,
    disk_thread: Option<thread::JoinHandle<()>>,
    client: Arc<Client>,
    addr: String,
    samples: VecDeque<Sample>,
    last_read: Option<f64>,
    cycles: VecDeque<Cycle>,
    timelines: VecDeque<(Instant, Timeline)>,
    /// Whether the engine in use follows its cycles, and what happens during one.
    follows: (bool, bool),
    /// Minutes shown by the graphs of the Live page.
    span: u64,
    models: Vec<Model>,
    /// Why the engine refused the last folder.
    refused: Option<String>,
    /// The model that was asked for and is not loaded yet.
    awaited: Option<String>,
    /// Starts and stops the server; none when this copy of the program does not manage one.
    keeper: Option<Keeper>,
    /// Being started (true) or stopped (false).
    moving: Option<bool>,
    /// The question asked before unloading an engine at work is on screen.
    doubt: bool,
    /// Of the last answer, once it is finished.
    last_speed: Option<String>,
    raw: Value,
    recent: VecDeque<(Instant, HashMap<&'static str, f64>)>,
    smooth: HashMap<&'static str, f64>,
    errors: VecDeque<String>,
    opened: Instant,
    /// Start of the program, from which the graphs count.
    born: Instant,
    online: bool,
    ready: bool,
    page: Page,
    panel: bool,
    renaming: Option<usize>,
    deleting: Option<usize>,
    items: Vec<Item>,
    thoughts: HashMap<usize, bool>,
    /// Pixels hidden above the chat; `stick` follows the end of the answer.
    scroll: f32,
    stick: bool,
    content: f32,
    side_scroll: f32,
    page_scroll: f32,
    zones: Vec<(Rect, Act)>,
    mouse: (f32, f32),
    pressed: Option<Act>,
    keyboard: Option<Act>,
    drag: Drag,
    selection: Option<(Place, Place)>,
    toast: Option<(&'static str, Instant)>,
    frame: Instant,
}
thread_local! {
    static UI: RefCell<Option<Ui>> = const { RefCell::new(None) };
    /// Colours of the plain edit controls: asked for by Windows also while the state above is in use.
    static EDIT: Cell<(COLORREF, COLORREF, HBRUSH)> = const { Cell::new((COLORREF(0), COLORREF(0xffffff), HBRUSH(std::ptr::null_mut()))) };
}

#[derive(Clone, Copy)]
struct Geometry {
    w: f32,
    h: f32,
    side: f32,
    panel: f32,
    /// Column of the messages.
    column: Rect,
    /// Rounded box around the text being written and its buttons.
    composer: Rect,
}

fn child(hwnd: HWND, class: PCWSTR, style: u32, id: usize) -> windows::core::Result<HWND> {
    // SAFETY: class names refer to registered controls.
    unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class,
            PCWSTR::null(),
            WS_CHILD | WINDOW_STYLE(style),
            0,
            0,
            1,
            1,
            hwnd,
            HMENU(id as *mut _),
            None,
            None,
        )
    }
}
#[repr(C)]
struct CharFormat {
    size: u32,
    mask: u32,
    effects: u32,
    height: i32,
    offset: i32,
    color: u32,
    charset: u8,
    pitch: u8,
    face: [u16; 32],
}
fn comma(v: f64, digits: usize) -> String {
    format!("{v:.digits$}").replace('.', ",")
}
/// Few decimals: one below ten, none above.
fn rate(v: f64) -> String {
    comma(v, usize::from(v < 9.95))
}
fn thousands(v: f64) -> String {
    let digits = format!("{:.0}", v.max(0.));
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push('\u{202f}');
        }
        out.push(c);
    }
    out
}

impl Ui {
    fn create(hwnd: HWND, root: PathBuf, endpoint: Endpoint, client: Arc<Client>) -> Result<Self, Box<dyn Error>> {
        const AUTO_HSCROLL: u32 = 128;
        const MULTILINE: u32 = 4 | 64 | 4096;
        let search = child(hwnd, w!("EDIT"), AUTO_HSCROLL, SEARCH)?;
        send(search, EM_SETCUEBANNER, 1, wide(tr::SEARCH).as_ptr() as isize);
        let rename = child(hwnd, w!("EDIT"), AUTO_HSCROLL, RENAME)?;
        let composer = child(hwnd, w!("RICHEDIT50W"), MULTILINE, COMPOSER)?;
        send(composer, EM_SETTEXTMODE, 1, 0);
        send(composer, EM_SETEVENTMASK, 0, 1);
        let (tx, rx) = mpsc::sync_channel(256);
        let (disk, disk_rx) = mpsc::channel();
        let handle = hwnd.0 as isize;
        let disk_tx = tx.clone();
        // SAFETY: default options; the factory stays on this thread.
        let factory = unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)? };
        let text = Text::new()?;
        let disk_thread = thread::spawn(move || disk_worker(root, disk_rx, disk_tx, handle));
        let metrics_tx = tx.clone();
        let metrics_client = Arc::clone(&client);
        let watching = Arc::new(AtomicBool::new(false));
        let watched = Arc::clone(&watching);
        thread::spawn(move || {
            // An engine that can measure cycles has the field, even empty; another could refuse the question.
            let mut able = false;
            for turn in 0u64.. {
                let (update, wait) = match metrics_client.get(if able && watched.load(Ordering::Relaxed) {
                    "/metrics?timeline=1"
                } else {
                    "/metrics"
                }) {
                    Ok(value) => {
                        able = value.get("timeline").is_some();
                        // Progress is followed closely, and costs the engine only a few counters.
                        let wait = if value["loading"].is_object() { 150 } else { 500 };
                        (Update::Metrics(value), wait)
                    }
                    Err(_) => {
                        able = false;
                        (Update::Offline, 1000)
                    }
                };
                let online = matches!(update, Update::Metrics(_));
                if !notify(&metrics_tx, handle, update) {
                    break;
                }
                // Seldom changes: one reading in four.
                if online
                    && turn % 4 == 0
                    && let Ok(models) = metrics_client.get("/v1/models")
                {
                    let loaded = loaded_model(&models);
                    let all = models["data"].as_array().into_iter().flatten();
                    let list = all
                        .filter_map(|m| {
                            let id = m["id"].as_str()?;
                            Some(Model {
                                id: id.into(),
                                name: m["x_name"].as_str().unwrap_or_else(|| known_name(id)).into(),
                                modes: m["x_modes"]
                                    .as_array()
                                    .into_iter()
                                    .flatten()
                                    .filter_map(|v| v.as_str().map(Into::into))
                                    .collect(),
                                loaded: loaded == Some(id),
                                folder: m["x_path"].as_str().map(Into::into),
                                found: m["x_found"] != false,
                                bytes: m["x_bytes"].as_f64(),
                            })
                        })
                        .collect();
                    if !notify(&metrics_tx, handle, Update::Models(list)) {
                        break;
                    }
                }
                thread::sleep(Duration::from_millis(wait));
            }
        });
        // SAFETY: the window is alive.
        let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96) as f32;
        let mut ui = Self {
            hwnd,
            search,
            rename,
            composer,
            factory,
            text,
            gfx: None,
            dpi,
            settings: Settings::default(),
            conversations: Vec::new(),
            filtered: Vec::new(),
            active: None,
            session: Session::default(),
            generation: None,
            started: Instant::now(),
            failure: None,
            tx,
            rx,
            disk,
            disk_thread: Some(disk_thread),
            client,
            addr: endpoint.addr.to_string(),
            samples: VecDeque::new(),
            last_read: None,
            cycles: VecDeque::new(),
            loading: None,
            watching,
            timelines: VecDeque::new(),
            follows: (true, true),
            span: 1,
            models: Vec::new(),
            refused: None,
            awaited: None,
            keeper: Keeper::find(),
            moving: None,
            doubt: false,
            last_speed: None,
            raw: Value::Null,
            recent: VecDeque::new(),
            smooth: HashMap::new(),
            errors: VecDeque::new(),
            opened: Instant::now(),
            born: Instant::now(),
            online: false,
            ready: false,
            page: Page::Chat,
            panel: true,
            renaming: None,
            deleting: None,
            items: Vec::new(),
            thoughts: HashMap::new(),
            scroll: 0.,
            stick: true,
            content: 0.,
            side_scroll: 0.,
            page_scroll: 0.,
            zones: Vec::new(),
            mouse: (-1., -1.),
            pressed: None,
            keyboard: None,
            drag: Drag::None,
            selection: None,
            toast: None,
            frame: Instant::now(),
        };
        ui.apply_theme();
        Ok(ui)
    }

    // ---- Appearance ----

    fn theme(&self) -> Theme {
        match self.settings.theme.as_str() {
            "dark" => DARK,
            "light" => LIGHT,
            _ if system_dark() => DARK,
            _ => LIGHT,
        }
    }
    fn font_size(&self) -> f32 {
        self.settings.font_size as f32 + 1.
    }
    fn apply_theme(&mut self) {
        let t = self.theme();
        let dark = i32::from(t.dark);
        // SAFETY: the brush and fonts live until replaced here or until the process ends.
        unsafe {
            let _ = DwmSetWindowAttribute(
                self.hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&dark as *const i32).cast(),
                4,
            );
            let (_, _, old) = EDIT.get();
            EDIT.set((
                colorref(t.text),
                colorref(t.card),
                CreateSolidBrush(colorref(t.card)),
            ));
            if !old.0.is_null() {
                let _ = DeleteObject(old);
            }
            let font = CreateFontW(
                -(14. * self.dpi / 96.) as i32,
                0,
                0,
                0,
                400,
                0,
                0,
                0,
                1,
                0,
                0,
                5,
                0,
                w!("Segoe UI"),
            );
            for edit in [self.search, self.rename] {
                let previous = send(edit, WM_GETFONT, 0, 0);
                send(edit, WM_SETFONT, font.0 as usize, 1);
                if edit == self.rename && previous != 0 {
                    let _ = DeleteObject(HFONT(previous as *mut _));
                }
            }
            send(self.composer, EM_SETBKGNDCOLOR, 0, colorref(t.back).0 as isize);
            let mut format = CharFormat {
                size: std::mem::size_of::<CharFormat>() as u32,
                mask: 0xe0000000,
                effects: 0,
                // Twips for the resolution of the system; the window may be on another one.
                height: (self.font_size() * 15. * self.dpi / GetDpiForSystem().max(96) as f32) as i32,
                offset: 0,
                color: colorref(t.text).0,
                charset: 1,
                pitch: 0,
                face: [0; 32],
            };
            for (to, from) in format.face.iter_mut().zip("Segoe UI".encode_utf16()) {
                *to = from;
            }
            for scope in [0, 4] {
                send(
                    self.composer,
                    EM_SETCHARFORMAT,
                    scope,
                    (&format as *const CharFormat) as isize,
                );
            }
        }
        invalidate(self.hwnd);
    }
    fn size(&self) -> (f32, f32) {
        let mut r = RECT::default();
        // SAFETY: valid output storage.
        unsafe {
            let _ = GetClientRect(self.hwnd, &mut r);
        }
        (r.right as f32 * 96. / self.dpi, r.bottom as f32 * 96. / self.dpi)
    }
    fn geometry(&self) -> Geometry {
        let (w, h) = self.size();
        let side = if w >= 720. { 244. } else { 0. };
        let panel = if self.page == Page::Chat && !self.loading_shown() && self.panel && w - side >= 760. { 300. } else { 0. };
        let middle = w - side - panel;
        let width = (middle - 48.).clamp(200., 760.);
        let x = side + (middle - width) / 2.;
        let line = self.font_size() * 1.33;
        let lines = send(self.composer, EM_GETLINECOUNT, 0, 0).clamp(1, 9) as f32;
        let box_h = (lines * line + 66.).min((h * 0.5).max(90.));
        let y = h - FOOT - box_h - 30.;
        Geometry {
            w,
            h,
            side,
            panel,
            column: rect(x, TOP + 1., width, (y - TOP - 11.).max(40.)),
            composer: rect(x, y, width, box_h),
        }
    }
    /// The list of conversations, by day: position of each line, and a conversation or a title.
    fn rows(&self) -> (Vec<Row>, f32) {
        let today = midnight();
        let (mut out, mut y, mut last) = (Vec::new(), 0., "");
        for i in &self.filtered {
            let updated = self.conversations[*i].updated;
            let day = if updated >= today {
                tr::TODAY
            } else if updated + 86400 >= today {
                tr::YESTERDAY
            } else {
                tr::EARLIER
            };
            if day != last {
                out.push((y, None, day));
                y += 28.;
                last = day;
            }
            out.push((y, Some(*i), ""));
            y += 36.;
        }
        (out, y)
    }
    fn place(&self, hwnd: HWND, r: Rect, visible: bool) {
        let s = self.dpi / 96.;
        if visible {
            // SAFETY: hwnd is a child window owned by this thread.
            unsafe {
                let _ = MoveWindow(
                    hwnd,
                    (r.x * s) as i32,
                    (r.y * s) as i32,
                    (r.w * s).max(1.) as i32,
                    (r.h * s).max(1.) as i32,
                    true,
                );
            }
        }
        show(hwnd, visible);
    }
    fn layout(&mut self) {
        // SAFETY: the window is owned by this thread.
        let visible = !unsafe { IsIconic(self.hwnd) }.as_bool();
        self.watching.store(visible && self.page == Page::Live, Ordering::Relaxed);
        let g = self.geometry();
        self.place(self.search, rect(46., TOP + 59., g.side - 68., 20.), g.side > 0.);
        let c = g.composer;
        self.place(
            self.composer,
            rect(c.x + 14., c.y + 12., c.w - 28., c.h - 62.),
            self.page == Page::Chat && !self.loading_shown(),
        );
        let row = self
            .renaming
            .and_then(|i| self.rows().0.iter().find(|r| r.1 == Some(i)).map(|r| r.0));
        let y = LIST + row.unwrap_or(0.) - self.side_scroll;
        self.place(
            self.rename,
            rect(24., y + 8., g.side - 48., 20.),
            row.is_some() && g.side > 0. && y >= LIST && y + 34. < g.h - FOOT - self.models_height(),
        );
        invalidate(self.hwnd);
    }

    // ---- Conversations ----

    fn filter(&mut self) {
        let query = window_text(self.search).to_lowercase();
        self.filtered = (0..self.conversations.len())
            .filter(|i| {
                let c = &self.conversations[*i];
                c.title.to_lowercase().contains(&query)
                    || c.messages
                        .iter()
                        .any(|m| m.content.to_lowercase().contains(&query))
            })
            .collect();
        self.filtered
            .sort_by_key(|i| std::cmp::Reverse(self.conversations[*i].updated));
        self.layout();
    }
    fn persist(&mut self) {
        if let Some(i) = self.active {
            self.conversations[i].updated = data::timestamp();
            let _ = self.disk.send(Disk::Save(self.conversations[i].clone()));
        }
    }
    fn save_settings(&mut self) {
        if self.ready {
            let _ = self.disk.send(Disk::Settings(self.settings.clone()));
        }
    }
    fn cancel(&mut self) {
        self.session.stop();
        if let Some((_, connection)) = self.generation.take() {
            let mut connection = connection.lock().unwrap();
            connection.0 = true;
            if let Some(socket) = connection.1.take() {
                let _ = socket.shutdown(Shutdown::Both);
            }
            drop(connection);
            if let Some(i) = self.active
                && let Some(m) = self.conversations[i].messages.last_mut()
            {
                m.stopped = true;
            }
            self.persist();
        }
    }
    fn reset_view(&mut self) {
        self.items.clear();
        self.thoughts.clear();
        self.selection = None;
        self.failure = None;
        self.last_speed = None;
        self.scroll = 0.;
        self.stick = true;
    }
    fn go(&mut self, page: Page) {
        self.page = page;
        self.page_scroll = 0.;
        self.keyboard = None;
        self.layout();
        if page == Page::Chat {
            focus(self.composer);
        } else {
            focus(self.hwnd);
        }
    }
    fn select(&mut self, index: usize) {
        if self.active != Some(index) {
            self.cancel();
            self.active = Some(index);
            self.session.select(self.conversations[index].id.clone());
            self.reset_view();
        }
        self.deleting = None;
        self.go(Page::Chat);
    }
    fn create_conversation(&mut self) {
        self.cancel();
        // An empty one is used again.
        if let Some(i) = self.conversations.iter().position(|c| c.messages.is_empty()) {
            self.select(i);
            return;
        }
        let now = data::timestamp();
        self.conversations.insert(
            0,
            Conversation {
                version: 1,
                id: data::new_id(),
                title: tr::DEFAULT_CONVERSATION.into(),
                created: now,
                updated: now,
                messages: Vec::new(),
            },
        );
        self.active = None;
        set_text(self.search, EMPTY);
        self.side_scroll = 0.;
        self.filter();
        self.select(0);
    }
    fn delete(&mut self, index: usize) {
        if self.active == Some(index) {
            self.cancel();
            self.active = None;
            self.reset_view();
        }
        let c = self.conversations.remove(index);
        let _ = self.disk.send(Disk::Delete(c.id));
        self.deleting = None;
        self.renaming = None;
        if let Some(a) = self.active
            && a > index
        {
            self.active = Some(a - 1);
        }
        self.filter();
    }
    fn finish_rename(&mut self, keep: bool) {
        if let Some(i) = self.renaming.take() {
            let title = window_text(self.rename).trim().to_owned();
            if keep && !title.is_empty() && i < self.conversations.len() {
                self.conversations[i].title = title;
                let _ = self.disk.send(Disk::Save(self.conversations[i].clone()));
            }
            self.layout();
            focus(self.composer);
        }
    }

    // ---- Answers ----

    fn state(&self) -> &str {
        self.raw["state"].as_str().unwrap_or("")
    }
    fn can_send(&self) -> bool {
        self.ready && self.online && matches!(self.state(), "idle" | "decode" | "prefill")
    }
    fn begin(&mut self, regenerate: bool) {
        if self.generation.is_some() {
            return;
        }
        if !self.can_send() {
            self.toast = Some((tr::NOT_READY, Instant::now()));
            invalidate(self.hwnd);
            return;
        }
        let prompt = if regenerate {
            None
        } else {
            let value = window_text(self.composer).trim().to_owned();
            if value.is_empty() {
                return;
            }
            Some(value)
        };
        if self.active.is_none() {
            self.create_conversation();
        }
        let mode = self.mode().to_owned();
        let c = &mut self.conversations[self.active.unwrap()];
        if let Some(text) = &prompt
            && c.messages.is_empty()
            && c.title == tr::DEFAULT_CONVERSATION
        {
            let line = text.lines().next().unwrap_or("");
            c.title = line.chars().take(60).collect();
        }
        let sent = prompt.is_some();
        let Some(id) = self.session.start(c, prompt, &mode) else {
            return;
        };
        let messages: Vec<_> = c
            .messages
            .iter()
            .take(c.messages.len() - 1)
            .filter(|m| m.role != "assistant" || !m.content.is_empty())
            .map(|m| {
                let mut message = json!({"role":m.role,"content":m.content});
                if let Some(reasoning) = &m.reasoning {
                    message["reasoning_content"] = json!(reasoning);
                }
                message
            })
            .collect();
        let mut request = json!({"messages":messages,"stream":true,"x_mode":mode,
            "temperature":self.settings.temperature,"top_p":self.settings.top_p,
            "reasoning_effort":if self.settings.reasoning_effort == 0 { json!("none") } else { json!(self.settings.reasoning_effort) }});
        if let Some(limit) = self.settings.max_tokens {
            request["max_completion_tokens"] = json!(limit);
        }
        if sent {
            set_text(self.composer, EMPTY);
        }
        let last = c.messages.len() - 1;
        self.items.truncate(last);
        self.thoughts.remove(&last);
        self.selection = None;
        self.failure = None;
        self.stick = true;
        self.started = Instant::now();
        self.recent.clear();
        self.smooth.remove("decode_tps");
        self.last_speed = None;
        self.persist();
        self.filter();
        let cancel: Cancel = Arc::new(Mutex::new((false, None)));
        self.generation = Some((id, Arc::clone(&cancel)));
        let client = Arc::clone(&self.client);
        let tx = self.tx.clone();
        let handle = self.hwnd.0 as isize;
        thread::spawn(move || {
            let result = (|| -> std::io::Result<()> {
                let models = client.get("/v1/models")?;
                request["model"] = json!(loaded_model(&models));
                let body = client.request("/v1/chat/completions", Some(&request), |socket| {
                    let mut state = cancel.lock().unwrap();
                    if state.0 {
                        return Err(std::io::Error::other("cancelled"));
                    }
                    state.1 = Some(socket.try_clone()?);
                    Ok(())
                })?;
                // Pieces of the same kind are joined, so that a fast answer posts few updates.
                let mut pending = (String::new(), false);
                let mut frame = Instant::now();
                let flush = |pending: &mut (String, bool)| {
                    if !pending.0.is_empty() {
                        let _ = notify(
                            &tx,
                            handle,
                            Update::Text(id, std::mem::take(&mut pending.0), pending.1),
                        );
                    }
                };
                let result = body.events(|event| {
                    let (text, reasoning) = match event {
                        StreamEvent::Content(text) => (text, false),
                        StreamEvent::Reasoning(text) => (text, true),
                        StreamEvent::Done => return,
                    };
                    if pending.1 != reasoning {
                        flush(&mut pending);
                    }
                    pending.1 = reasoning;
                    pending.0.push_str(&text);
                    if frame.elapsed() >= FRAME {
                        flush(&mut pending);
                        frame = Instant::now();
                    }
                });
                flush(&mut pending);
                result
            })();
            let _ = notify(
                &tx,
                handle,
                Update::Finished(id, result.map_err(|e| e.to_string())),
            );
        });
    }
    fn average(&mut self) {
        let now = Instant::now();
        let values = tr::FIELDS
            .iter()
            .filter_map(|k| Some((*k, self.raw[*k].as_f64()?)))
            .collect();
        self.recent.push_back((now, values));
        while self.recent.front().is_some_and(|r| now - r.0 > SMOOTHING) {
            self.recent.pop_front();
        }
        self.smooth = tr::FIELDS
            .iter()
            .filter_map(|k| {
                let last = self.recent.back()?.1.get(k)?;
                // Counters and limits are shown as they are.
                if matches!(*k, "context_tokens" | "context_max" | "vram_total" | "ram_total" | "ttft_ms") {
                    return Some((*k, *last));
                }
                let all: Vec<f64> = self.recent.iter().filter_map(|r| r.1.get(k).copied()).collect();
                Some((*k, all.iter().sum::<f64>() / all.len() as f64))
            })
            .collect();
    }
    /// Keeps what the graphs show.
    fn record(&mut self, raw: &Value) {
        let at = Instant::now();
        self.follow_loading(raw);
        self.follows = (raw.get("cycles").is_some(), raw.get("timeline").is_some());
        let write = self.smooth.get("decode_tps").copied().filter(|_| self.state() == "decode");
        // One mark each time a question has just been read.
        let read = raw["prefill_tps"].as_f64().filter(|v| self.last_read != Some(*v));
        if read.is_some() {
            self.last_read = read;
        }
        self.samples.push_back(Sample { at, write, read });
        while self.samples.front().is_some_and(|s| at - s.at > MEMORY) {
            self.samples.pop_front();
        }
        if let Some(timeline) = Timeline::read(&raw["timeline"]) {
            self.timelines.push_back((at, timeline));
        }
        // The last one stays when the engine stops giving it.
        while self.timelines.len() > 1 && at - self.timelines[0].0 > Duration::from_millis(1900) {
            self.timelines.pop_front();
        }
        for c in raw["cycles"].as_array().into_iter().flatten() {
            let (Some(n), Some(ms), Some(rows), Some(kept)) =
                (c["n"].as_u64(), c["ms"].as_f64(), c["rows"].as_u64(), c["kept"].as_u64())
            else {
                continue;
            };
            match self.cycles.back() {
                // Already read.
                Some(last) if n <= last.n && last.n - n < 1000 => continue,
                // Another engine counts from the start.
                Some(last) if n < last.n => self.cycles.clear(),
                _ => {}
            }
            self.cycles.push_back(Cycle {
                n,
                ms,
                rows: rows.min(64) as usize,
                kept: kept.min(64) as usize,
            });
            if self.cycles.len() > 256 {
                self.cycles.pop_front();
            }
        }
    }
    /// Height of the models under the list of conversations: all of them, up to four.
    fn models_height(&self) -> f32 {
        34. + 36. * self.models.len().clamp(1, 4) as f32
    }
    /// The mode to use: the one of the settings, or the first of a model that does not have it.
    fn mode(&self) -> &str {
        let modes = self.models.iter().find(|m| m.loaded).map_or(&[][..], |m| &m.modes);
        match modes.first() {
            Some(first) if !modes.contains(&self.settings.mode) => first,
            _ => &self.settings.mode,
        }
    }
    /// The modes that can be chosen now, among those asked for.
    fn modes(&self, wanted: &[(&'static str, &'static str)]) -> Vec<(&'static str, bool, Act)> {
        let known = self.models.iter().find(|m| m.loaded).map_or(&[][..], |m| &m.modes);
        wanted
            .iter()
            .filter(|w| known.is_empty() || known.iter().any(|m| m == w.0))
            .map(|(name, text)| (*text, self.mode() == *name, Act::Mode(name)))
            .collect()
    }
    /// True when the engine in use does not have this measure at all.
    fn lacks(&self, key: &str) -> bool {
        self.raw.as_object().is_some_and(|raw| !raw.contains_key(key))
    }
    /// What the engine says of one of its models.
    fn model(&self, k: usize) -> Option<&Model> {
        self.models.get(k)
    }
    /// Starts or stops the server. Returns at once; `Update::Server` brings the result.
    fn move_server(&mut self, up: bool) {
        self.doubt = false;
        let Some(keeper) = self.keeper.as_ref().filter(|_| self.moving.is_none()) else {
            return;
        };
        let launcher = keeper.launcher.clone();
        if !up {
            self.cancel();
        }
        self.moving = Some(up);
        self.opened = Instant::now();
        let (tx, handle) = (self.tx.clone(), self.hwnd.0 as isize);
        thread::spawn(move || {
            let order = if up { "charger" } else { "decharger" };
            let result = match std::process::Command::new(launcher).args([order, "muet"]).status() {
                Ok(status) if status.success() => Ok(()),
                Ok(_) => Err(if up { tr::START_FAILED } else { tr::STOP_FAILED }.into()),
                Err(error) => Err(error.to_string()),
            };
            let _ = notify(&tx, handle, Update::Server(up, result));
        });
    }
    /// Whether the server can be stopped from here now.
    fn can_unload(&self) -> bool {
        self.online && self.keeper.is_some() && self.moving.is_none()
    }
    fn load_model(&mut self, k: usize) {
        if !self.online {
            self.move_server(true);
            return;
        }
        let Some(Model { id, loaded, found, .. }) = self.model(k).cloned() else {
            self.toast = Some((tr::MODEL_ABSENT, Instant::now()));
            return;
        };
        if !found {
            self.go(Page::Models);
            return;
        }
        if loaded || self.awaited.is_some() || self.state() == "loading" {
            return;
        }
        self.cancel();
        self.awaited = Some(id.clone());
        self.opened = Instant::now();
        let (client, tx, handle) = (Arc::clone(&self.client), self.tx.clone(), self.hwnd.0 as isize);
        thread::spawn(move || {
            // The engine refuses while the answer just stopped is still closing.
            let mut result = client.load(&id);
            for _ in 0..20 {
                if !matches!(&result, Err(e) if e.kind() == std::io::ErrorKind::WouldBlock) {
                    break;
                }
                thread::sleep(Duration::from_millis(250));
                result = client.load(&id);
            }
            if let Err(error) = result {
                let _ = notify(&tx, handle, Update::ModelFailed(error.to_string()));
            }
        });
    }
    /// Lets the user look for the folder of a model; the engine checks it and remembers it.
    fn browse(&mut self, k: usize) {
        let Some(Model { id, name, folder, .. }) = self.model(k).cloned() else {
            self.toast = Some((tr::MODEL_ABSENT, Instant::now()));
            return;
        };
        self.refused = None;
        let (client, tx, handle) = (Arc::clone(&self.client), self.tx.clone(), self.hwnd.0 as isize);
        // On its own thread: the dialog runs a message loop, and this state must stay free meanwhile.
        thread::spawn(move || {
            let title = format!("{} {}", tr::FOLDER_OF, name);
            match pick_folder(handle, &title, folder.as_deref()) {
                Ok(Some(path)) => {
                    let result = client.set_folder(&id, &path).map_err(|e| e.to_string());
                    let _ = notify(&tx, handle, Update::Folder(result));
                }
                Ok(None) => {}
                Err(error) => {
                    let _ = notify(&tx, handle, Update::Folder(Err(error.to_string())));
                }
            }
        });
    }
    fn speed(&self) -> Option<String> {
        self.smooth
            .get("decode_tps")
            .map(|v| format!("{} tokens/s", rate(*v)))
    }
    fn remember_error(&mut self, error: String) {
        if self.errors.len() == 12 {
            self.errors.pop_front();
        }
        self.errors.push_back(error);
    }
    fn updates(&mut self) {
        let mut changed = false;
        // Bounded, so that keys and clicks are handled between two series.
        for _ in 0..256 {
            let Ok(update) = self.rx.try_recv() else {
                break;
            };
            match update {
                Update::Loaded(settings, conversations, errors) => {
                    self.settings = settings;
                    let bounds = &self.settings.window;
                    // SAFETY: the window is owned by this thread and the dimensions are clamped.
                    unsafe {
                        let r = RECT {
                            left: bounds.x,
                            top: bounds.y,
                            right: bounds.x + 100,
                            bottom: bounds.y + 60,
                        };
                        // Only where a screen still exists.
                        if !MonitorFromRect(&r, MONITOR_DEFAULTTONULL).is_invalid() {
                            let _ = SetWindowPos(
                                self.hwnd,
                                None,
                                bounds.x,
                                bounds.y,
                                bounds.w.clamp(320, 8192) as i32,
                                bounds.h.clamp(240, 8192) as i32,
                                SWP_NOZORDER | SWP_NOACTIVATE,
                            );
                        }
                        if bounds.maximized {
                            let _ = ShowWindow(self.hwnd, SW_MAXIMIZE);
                        }
                    }
                    self.conversations = conversations;
                    for error in errors {
                        self.remember_error(error);
                    }
                    self.ready = true;
                    self.apply_theme();
                    self.filter();
                    if self.conversations.is_empty() {
                        focus(self.composer);
                    } else {
                        self.select(0);
                    }
                    changed = true;
                }
                Update::Server(up, result) => {
                    // Once started, the server has still to answer: `Metrics` ends the wait.
                    if !up || self.online || result.is_err() {
                        self.moving = None;
                    }
                    self.refused = result.err();
                    if let Some(error) = self.refused.clone() {
                        self.toast = Some((if up { tr::MODEL_FAILED } else { tr::STOP_FAILED }, Instant::now()));
                        self.remember_error(error);
                    }
                    changed = true;
                }
                Update::Metrics(raw) => {
                    self.online = true;
                    if self.moving == Some(true) {
                        self.moving = None;
                    }
                    let kept: serde_json::Map<_, _> = tr::FIELDS
                        .iter()
                        .filter_map(|key| {
                            // A key that is not there stays out: this engine does not have the measure.
                            let v = raw.get(*key)?;
                            let known = v.is_number()
                                || matches!(
                                    v.as_str(),
                                    Some("idle" | "loading" | "decode" | "prefill" | "error" | "exact" | "performance" | "approx")
                                );
                            Some(((*key).to_owned(), if known { v.clone() } else { Value::Null }))
                        })
                        .collect();
                    self.raw = Value::Object(kept);
                    self.average();
                    self.record(&raw);
                    changed = true;
                }
                Update::Models(models) => {
                    let resized = models.len() != self.models.len();
                    let loaded = |list: &[Model]| list.iter().find(|m| m.loaded).map(|m| m.id.clone());
                    if let Some(new) = loaded(&models)
                        && loaded(&self.models).is_some_and(|old| old != new)
                    {
                        // The measures of one engine are not mixed with those of the other.
                        self.recent.clear();
                        self.cycles.clear();
                        self.timelines.clear();
                        self.last_speed = None;
                    }
                    changed |= models != self.models;
                    self.models = models;
                    if resized {
                        self.layout();
                    }
                    let awaited = self.awaited.as_deref();
                    if awaited.is_some_and(|id| self.models.iter().any(|m| m.loaded && m.id == id))
                        || self.state() == "error"
                    {
                        self.awaited = None;
                        changed = true;
                    }
                }
                Update::Folder(result) => {
                    self.refused = result.err();
                    if self.refused.is_none() {
                        self.toast = Some((tr::FOLDER_SAVED, Instant::now()));
                    }
                    changed = true;
                }
                Update::ModelFailed(error) => {
                    self.awaited = None;
                    self.toast = Some((tr::MODEL_FAILED, Instant::now()));
                    self.remember_error(error);
                    changed = true;
                }
                Update::Offline => {
                    // A server that stops by itself while it starts must not be awaited for ever.
                    if self.moving == Some(true) && self.opened.elapsed() > Duration::from_secs(60) {
                        self.moving = None;
                        self.refused = Some(tr::START_FAILED.into());
                        changed = true;
                    }
                    changed |= self.online || self.moving.is_some();
                    self.online = false;
                    self.doubt = false;
                    self.raw = Value::Null;
                    let before = self.models.len();
                    self.models = self.keeper.iter().map(|k| k.model.clone()).collect();
                    changed |= before != self.models.len();
                    if before != self.models.len() {
                        self.layout();
                    }
                    self.timelines.clear();
                    if self.loading.take().is_some() {
                        self.layout();
                    }
                    self.recent.clear();
                    self.smooth.clear();
                }
                Update::Text(id, text, reasoning) => {
                    if let Some(i) = self.active {
                        // The other pages do not show the text.
                        changed |= self
                            .session
                            .apply(id, &mut self.conversations[i], &text, reasoning)
                            && self.page == Page::Chat;
                    }
                }
                Update::Finished(id, result) => {
                    if self.generation.as_ref().is_some_and(|v| v.0 == id) {
                        self.generation = None;
                        self.session.stop();
                        self.last_speed = self.speed();
                        if let Err(error) = result {
                            self.failure = Some(error.clone());
                            self.remember_error(error);
                        }
                        self.persist();
                        changed = true;
                    }
                }
                Update::Error(error) => self.remember_error(error),
            }
        }
        if changed {
            let wait = FRAME.saturating_sub(self.frame.elapsed());
            if wait.is_zero() {
                invalidate(self.hwnd);
            } else {
                // SAFETY: this timer posts only to the live UI window.
                unsafe {
                    SetTimer(self.hwnd, 1, wait.as_millis().max(1) as u32, None);
                }
            }
        }
    }

    // ---- Actions ----

    fn copy_text(&mut self, text: &str) {
        if copy(self.hwnd, text) {
            self.toast = Some((tr::COPIED, Instant::now()));
        }
        invalidate(self.hwnd);
    }
    fn selected_text(&self) -> Option<String> {
        let (a, b) = self.selected()?;
        let mut out = String::new();
        for (i, item) in self.items.iter().enumerate().take(b.item + 1).skip(a.item) {
            for (k, piece) in item.pieces.iter().enumerate() {
                let Some((start, end)) = self.range(i, k, piece.text.len() as u32, a, b) else {
                    continue;
                };
                if !out.is_empty() {
                    let cell = matches!(piece.kind, Kind::Cell(_, false));
                    out.push(if cell { '\t' } else { '\n' });
                }
                if start == 0
                    && let Some(bullet) = &piece.bullet
                {
                    out.push_str(bullet);
                    out.push(' ');
                }
                out.push_str(&String::from_utf16_lossy(
                    &piece.text[start as usize..(end as usize).min(piece.text.len())],
                ));
            }
        }
        (!out.is_empty()).then_some(out)
    }
    fn selected(&self) -> Option<(Place, Place)> {
        let (a, b) = self.selection?;
        (a != b).then_some(if a <= b { (a, b) } else { (b, a) })
    }
    fn range(&self, item: usize, piece: usize, len: u32, a: Place, b: Place) -> Option<(u32, u32)> {
        let here = (item, piece);
        if here < (a.item, a.piece) || here > (b.item, b.piece) {
            return None;
        }
        let start = if here == (a.item, a.piece) { a.offset } else { 0 };
        let end = if here == (b.item, b.piece) { b.offset } else { len };
        Some((start.min(len), end.min(len)))
    }
    fn report(&self) -> String {
        format!(
            "Kroll Engine\n{}\n{}\n\n{}\n\n{}",
            self.addr,
            self.status().0,
            if self.errors.is_empty() {
                tr::NO_ERROR.into()
            } else {
                self.errors.iter().cloned().collect::<Vec<_>>().join("\n")
            },
            serde_json::to_string_pretty(&self.raw).unwrap_or_default()
        )
    }
    fn act(&mut self, act: Act) {
        if self.renaming.is_some() && !matches!(act, Act::Rename(_)) {
            self.finish_rename(true);
        }
        match act {
            Act::New if self.ready => self.create_conversation(),
            Act::New => {}
            Act::Open(i) if i < self.conversations.len() => self.select(i),
            Act::Rename(i) if i < self.conversations.len() => {
                self.renaming = Some(i);
                set_text(self.rename, &self.conversations[i].title);
                self.layout();
                focus(self.rename);
                send(self.rename, EM_SETSEL, 0, -1);
            }
            Act::AskDelete(i) => self.deleting = Some(i),
            Act::Delete(i) if i < self.conversations.len() => self.delete(i),
            Act::Keep => self.deleting = None,
            Act::Go(page) => self.go(page),
            Act::Send => self.begin(false),
            Act::Stop => self.cancel(),
            Act::Retry => self.begin(true),
            Act::CopyMessage(i) => {
                if let Some(a) = self.active
                    && let Some(m) = self.conversations[a].messages.get(i)
                {
                    let text = m.content.clone();
                    self.copy_text(&text);
                }
            }
            Act::CopyCode(i, k) => {
                if let Some(p) = self.items.get(i).and_then(|item| item.pieces.get(k)) {
                    let text = String::from_utf16_lossy(&p.text);
                    self.copy_text(&text);
                }
            }
            Act::Thought(i) => {
                let open = self.thought_open(i);
                self.thoughts.insert(i, !open);
                self.selection = None;
            }
            Act::Panel => {
                self.panel = !self.panel;
                self.layout();
            }
            Act::Bottom => self.stick = true,
            Act::Compose => focus(self.composer),
            Act::CopyReport => {
                let text = self.report();
                self.copy_text(&text);
            }
            Act::Mode(m) => {
                self.settings.mode = m.into();
                self.save_settings();
            }
            Act::Effort(v) => {
                self.settings.reasoning_effort = v;
                self.save_settings();
            }
            Act::NextEffort => {
                let next = tr::EFFORT_NAMES
                    .iter()
                    .find(|e| e.0 > self.settings.reasoning_effort)
                    .map_or(0, |e| e.0);
                self.settings.reasoning_effort = next;
                self.save_settings();
            }
            Act::Temperature(d) => {
                let v = (self.settings.temperature * 10.).round() as i32 + d;
                self.settings.temperature = v.clamp(0, 20) as f32 / 10.;
                self.save_settings();
            }
            Act::TopP(d) => {
                let v = (self.settings.top_p * 20.).round() as i32 + d;
                self.settings.top_p = v.clamp(1, 20) as f32 / 20.;
                self.save_settings();
            }
            Act::Limit(v) => {
                self.settings.max_tokens = v;
                self.save_settings();
            }
            Act::Theme(name) => {
                self.settings.theme = name.into();
                self.apply_theme();
                self.save_settings();
            }
            Act::Font(d) => {
                self.settings.font_size = (self.settings.font_size as i32 + d).clamp(10, 28) as u32;
                self.apply_theme();
                self.layout();
                self.save_settings();
            }
            Act::Model(k) => self.load_model(k),
            Act::Unload if matches!(self.state(), "idle" | "error") => self.move_server(false),
            Act::Unload => {
                self.go(Page::Models);
                self.doubt = true;
            }
            Act::UnloadAnyway => self.move_server(false),
            Act::KeepLoaded => self.doubt = false,
            Act::HideLoading => {
                if let Some(l) = &mut self.loading {
                    l.hidden = true;
                }
                self.go(Page::Chat);
            }
            Act::Browse(k) => self.browse(k),
            Act::Span(minutes) => self.span = minutes,
            Act::Open(_) | Act::Rename(_) | Act::Delete(_) => {}
        }
        invalidate(self.hwnd);
    }
    /// Shown while the model thinks and has not answered yet, then folded unless opened by hand.
    fn thought_open(&self, i: usize) -> bool {
        self.thoughts.get(&i).copied().unwrap_or_else(|| {
            self.generation.is_some()
                && self.active.is_some_and(|a| {
                    let m = &self.conversations[a].messages;
                    i + 1 == m.len() && m[i].content.is_empty()
                })
        })
    }
    fn hit(&self, x: f32, y: f32) -> Option<Act> {
        self.zones.iter().rev().find(|z| z.0.has(x, y)).map(|z| z.1)
    }
    fn text_at(&self, x: f32, y: f32) -> Option<Place> {
        let g = self.geometry();
        let y = y - g.column.y + self.scroll;
        let x = x - g.column.x;
        let i = self
            .items
            .iter()
            .rposition(|item| item.top <= y && !item.pieces.is_empty())
            .or_else(|| self.items.iter().position(|item| !item.pieces.is_empty()))?;
        let item = &self.items[i];
        let k = item
            .pieces
            .iter()
            .rposition(|p| item.top + p.y <= y)
            .unwrap_or(0);
        // The cells of a row share their top.
        let k = (0..=k)
            .rev()
            .take_while(|i| item.pieces[*i].y == item.pieces[k].y)
            .find(|i| item.pieces[*i].x <= x)
            .unwrap_or(k);
        let p = &item.pieces[k];
        Some(Place {
            item: i,
            piece: k,
            offset: p.offset(x - p.x, y - item.top - p.y),
        })
    }
    fn max_scroll(&self, g: &Geometry) -> f32 {
        (self.content - g.column.h).max(0.)
    }
    fn scroll_by(&mut self, dy: f32) {
        let g = self.geometry();
        let max = self.max_scroll(&g);
        self.scroll = (self.scroll + dy).clamp(0., max);
        self.stick = self.scroll >= max - 2.;
        invalidate(self.hwnd);
    }
    fn wheel(&mut self, delta: f32) {
        let g = self.geometry();
        let dy = -delta / 120. * 90.;
        if self.mouse.0 < g.side {
            let max = (self.rows().1 - (g.h - FOOT - self.models_height() - LIST)).max(0.);
            self.side_scroll = (self.side_scroll + dy).clamp(0., max);
            self.layout();
        } else if self.page == Page::Chat {
            self.scroll_by(dy);
        } else {
            self.page_scroll = (self.page_scroll + dy).max(0.);
        }
        invalidate(self.hwnd);
    }
    fn point_at(&self, at: LPARAM) -> (f32, f32) {
        let mut p = POINT {
            x: i32::from(at.0 as i16),
            y: i32::from((at.0 >> 16) as i16),
        };
        // SAFETY: valid storage and a live window.
        unsafe {
            let _ = ScreenToClient(self.hwnd, &mut p);
        }
        (p.x as f32 * 96. / self.dpi, p.y as f32 * 96. / self.dpi)
    }
    /// The part of the frame at a point of the screen, given that Windows sees the inside of the window.
    fn frame_hit(&self, at: LPARAM) -> u32 {
        let (x, y) = self.point_at(at);
        let g = self.geometry();
        // SAFETY: the window is owned by this thread.
        if y < 5. && !unsafe { IsZoomed(self.hwnd) }.as_bool() {
            return HTTOP;
        }
        for (i, part) in [HTMINBUTTON, HTMAXBUTTON, HTCLOSE].into_iter().enumerate() {
            if self.caption(&g, i).has(x, y) {
                return part;
            }
        }
        if y < TOP && self.hit(x, y).is_none() { HTCAPTION } else { HTCLIENT }
    }
    fn mouse_down(&mut self, x: f32, y: f32, double: bool) {
        self.keyboard = None;
        let g = self.geometry();
        if let Some(act) = self.hit(x, y) {
            self.pressed = Some(act);
            return;
        }
        if self.renaming.is_some() {
            self.finish_rename(true);
        }
        self.deleting = None;
        let area = rect(g.side, g.column.y, g.w - g.side - g.panel, g.column.h);
        if self.page != Page::Chat || !area.has(x, y) {
            return;
        }
        focus(self.hwnd);
        if x > g.w - g.panel - 14. && self.max_scroll(&g) > 0. {
            let (top, size) = self.thumb(&g);
            self.drag = Drag::Scroll(if y >= top && y < top + size { y - top } else { size / 2. });
            self.mouse_drag(x, y);
        } else if let Some(at) = self.text_at(x, y) {
            self.selection = Some((at, at));
            self.drag = Drag::Select;
            if double && let Some(p) = self.items.get(at.item).and_then(|i| i.pieces.get(at.piece)) {
                let word = |i: usize| {
                    p.text
                        .get(i)
                        .and_then(|u| char::from_u32(u32::from(*u)))
                        .is_some_and(|c| c.is_alphanumeric() || c == '_')
                };
                let (mut a, mut b) = (at.offset as usize, at.offset as usize);
                while a > 0 && word(a - 1) {
                    a -= 1;
                }
                while word(b) {
                    b += 1;
                }
                self.selection = Some((
                    Place {
                        offset: a as u32,
                        ..at
                    },
                    Place {
                        offset: b as u32,
                        ..at
                    },
                ));
                self.drag = Drag::None;
            }
        }
        invalidate(self.hwnd);
    }
    fn mouse_drag(&mut self, x: f32, y: f32) {
        let g = self.geometry();
        match self.drag {
            Drag::Select => {
                if y < g.column.y {
                    self.scroll_by(y - g.column.y);
                } else if y > g.column.y + g.column.h {
                    self.scroll_by(y - g.column.y - g.column.h);
                }
                if let Some(at) = self.text_at(x, y)
                    && let Some(s) = &mut self.selection
                {
                    s.1 = at;
                }
            }
            Drag::Scroll(grab) => {
                let (_, size) = self.thumb(&g);
                let max = self.max_scroll(&g);
                let share = (y - grab - g.column.y) / (g.column.h - size).max(1.);
                self.scroll = (share * max).clamp(0., max);
                self.stick = self.scroll >= max - 2.;
            }
            Drag::None => {}
        }
        invalidate(self.hwnd);
    }
    fn thumb(&self, g: &Geometry) -> (f32, f32) {
        let size = (g.column.h * g.column.h / self.content.max(1.)).clamp(36., g.column.h);
        let max = self.max_scroll(g).max(1.);
        (g.column.y + (g.column.h - size) * self.scroll / max, size)
    }
    /// Returns true when the key is used.
    fn key(&mut self, target: HWND, key: u32) -> bool {
        // SAFETY: reads the keyboard state of this thread.
        let down = |k: VIRTUAL_KEY| unsafe { GetKeyState(i32::from(k.0)) } < 0;
        let (ctrl, shift) = (down(VK_CONTROL) && !down(VK_MENU), down(VK_SHIFT));
        let key = VIRTUAL_KEY(key as u16);
        let window = target == self.hwnd;
        match key {
            VK_ESCAPE => {
                if self.renaming.is_some() {
                    self.finish_rename(false);
                } else if self.deleting.is_some() {
                    self.act(Act::Keep);
                } else if self.page != Page::Chat {
                    self.go(Page::Chat);
                } else {
                    self.cancel();
                    invalidate(self.hwnd);
                }
            }
            VK_RETURN if target == self.rename => self.finish_rename(true),
            VK_RETURN if target == self.composer && !shift => self.begin(false),
            VK_RETURN if target == self.search => {
                if let Some(i) = self.filtered.first().copied() {
                    self.act(Act::Open(i));
                }
            }
            VK_RETURN | VK_SPACE if window && self.keyboard.is_some() => {
                self.act(self.keyboard.unwrap());
            }
            VK_TAB if !ctrl => self.tab(target, shift),
            VK_N if ctrl => self.act(Act::New),
            VK_F if ctrl => focus(self.search),
            VK_1 if ctrl => self.act(Act::Go(Page::Chat)),
            VK_2 if ctrl => self.act(Act::Go(Page::Live)),
            VK_3 if ctrl => self.act(Act::Go(Page::Models)),
            VK_4 | VK_OEM_COMMA if ctrl => self.act(Act::Go(Page::Settings)),
            VK_C if ctrl && window => {
                if let Some(text) = self.selected_text() {
                    self.copy_text(&text);
                }
            }
            VK_A if ctrl && window && self.page == Page::Chat => {
                if let Some(last) = self.items.iter().rposition(|i| !i.pieces.is_empty()) {
                    let piece = self.items[last].pieces.len() - 1;
                    let offset = self.items[last].pieces[piece].text.len() as u32;
                    self.selection = Some((
                        Place::default(),
                        Place {
                            item: last,
                            piece,
                            offset,
                        },
                    ));
                    invalidate(self.hwnd);
                }
            }
            VK_PRIOR | VK_NEXT if self.page == Page::Chat => {
                let page = self.geometry().column.h * 0.9;
                self.scroll_by(if key == VK_PRIOR { -page } else { page });
            }
            VK_HOME | VK_END | VK_UP | VK_DOWN if window && self.page == Page::Chat => {
                self.scroll_by(match key {
                    VK_HOME => -1e9,
                    VK_END => 1e9,
                    VK_UP => -45.,
                    _ => 45.,
                });
            }
            _ => return false,
        }
        true
    }
    fn tab(&mut self, target: HWND, back: bool) {
        let mut acts: Vec<Act> = Vec::new();
        for (_, act) in &self.zones {
            if !acts.contains(act) {
                acts.push(*act);
            }
        }
        if !acts.contains(&Act::Compose) && self.page == Page::Chat {
            acts.push(Act::Compose);
        }
        if acts.is_empty() {
            return;
        }
        let here = if target == self.composer {
            Some(Act::Compose)
        } else {
            self.keyboard
        };
        let at = here.and_then(|h| acts.iter().position(|a| *a == h));
        let n = acts.len();
        let next = acts[match (at, back) {
            (Some(i), false) => (i + 1) % n,
            (Some(i), true) => (i + n - 1) % n,
            (None, false) => 0,
            (None, true) => n - 1,
        }];
        if next == Act::Compose {
            self.keyboard = None;
            focus(self.composer);
        } else {
            self.keyboard = Some(next);
            focus(self.hwnd);
        }
        invalidate(self.hwnd);
    }

    // ---- Drawing ----

    fn paint(&mut self) {
        let mut r = RECT::default();
        // SAFETY: valid output storage.
        unsafe {
            let _ = GetClientRect(self.hwnd, &mut r);
        }
        let size = D2D_SIZE_U {
            width: r.right.max(1) as u32,
            height: r.bottom.max(1) as u32,
        };
        if self.gfx.is_none() {
            self.gfx = Gfx::new(&self.factory, self.text.clone(), self.hwnd, size, self.dpi).ok();
        }
        let Some(g) = self.gfx.clone() else { return };
        self.zones.clear();
        self.frame = Instant::now();
        // SAFETY: drawing calls are paired on the thread that owns the target.
        let result = unsafe {
            g.target
                .Resize(&size)
                .and_then(|()| {
                    g.target.BeginDraw();
                    self.draw(&g);
                    g.target.EndDraw(None, None)
                })
        };
        if result.is_err() {
            self.gfx = None;
            invalidate(self.hwnd);
        }
    }
    fn draw(&mut self, g: &Gfx) {
        let t = self.theme();
        let at = self.geometry();
        g.clear(if self.page == Page::Chat && !self.loading_shown() { t.mid } else { t.back });
        match self.page {
            Page::Chat | Page::Models if self.loading_shown() => self.draw_loading(g, &t, &at),
            Page::Chat => self.draw_chat(g, &t, &at),
            Page::Live => self.draw_live(g, &t, &at),
            Page::Models => self.draw_models(g, &t, &at),
            Page::Settings => self.draw_settings(g, &t, &at),
            Page::Diagnostic => self.draw_diagnostic(g, &t, &at),
        }
        if at.side > 0. {
            self.draw_side(g, &t, &at);
        }
        if at.panel > 0. {
            self.draw_panel(g, &t, &at);
        }
        self.draw_header(g, &t, &at);
        self.draw_foot(g, &t, &at);
        if let Some((text, since)) = self.toast {
            if since.elapsed() < Duration::from_millis(1800) {
                let w = g.width(text, 13., Face::Normal) + 32.;
                let r = rect(at.column.x + (at.column.w - w) / 2., at.composer.y - 46., w, 32.);
                g.fill(r, 16., t.text);
                g.label(text, r, 13., Face::Normal, t.back, Align::Center);
            } else {
                self.toast = None;
            }
        }
        if let Some(act) = self.keyboard
            && let Some(z) = self.zones.iter().find(|z| z.1 == act)
        {
            g.frame(z.0, 6., t.accent, 2.);
        }
    }
    fn hovered(&self, r: Rect) -> bool {
        self.drag == Drag::None && r.has(self.mouse.0, self.mouse.1)
    }
    /// An icon, a text, or both; returns the right edge.
    #[allow(clippy::too_many_arguments)]
    fn button(&mut self, g: &Gfx, t: &Theme, r: Rect, glyph: &str, text: &str, on: bool, act: Act) -> f32 {
        let over = self.hovered(r);
        if on {
            g.fill(r, 8., t.fill);
        } else if over {
            g.fill(r, 8., t.hover);
        }
        let ink = if on {
            t.on_accent
        } else if over {
            t.text
        } else {
            t.muted
        };
        if text.is_empty() {
            g.icon(glyph, r, 14., ink);
        } else if glyph.is_empty() {
            g.label(text, r.inset(4.), 13., Face::Normal, ink, Align::Center);
        } else {
            g.icon(glyph, rect(r.x + 8., r.y, 16., r.h), 13., ink);
            g.label(
                text,
                rect(r.x + 30., r.y, r.w - 34., r.h),
                13.,
                Face::Normal,
                ink,
                Align::Left,
            );
        }
        self.zones.push((r, act));
        r.x + r.w
    }
    /// The width that `button` needs.
    fn fit(g: &Gfx, glyph: &str, text: &str) -> f32 {
        g.width(text, 13., Face::Normal) + if glyph.is_empty() { 24. } else { 42. }
    }
    fn status(&self) -> (String, u8) {
        if self.moving == Some(false) {
            return (tr::UNLOADING.into(), 1);
        }
        if !self.online {
            return match (self.moving, &self.keeper) {
                (Some(_), _) => (format!("{} ({} s)", tr::STARTING, self.opened.elapsed().as_secs()), 1),
                (None, Some(_)) => (tr::UNLOADED.into(), 3),
                (None, None) => (tr::OFFLINE.into(), 2),
            };
        }
        match self.state() {
            "loading" => (format!("{} ({} s)", tr::LOADING, self.opened.elapsed().as_secs()), 1),
            "idle" => (tr::READY.into(), 0),
            "prefill" => (tr::READING.into(), 1),
            "decode" => (
                match self.speed() {
                    Some(v) => format!("{}, {v}", tr::WRITING),
                    None => tr::WRITING.into(),
                },
                1,
            ),
            "error" => (tr::ENGINE_ERROR.into(), 2),
            _ => (tr::OFFLINE.into(), 2),
        }
    }
    fn mark(g: &Gfx, x: f32, y: f32, unit: f32, c: u32) {
        for m in MARK {
            g.square(rect(x + m.0 * unit, y + m.1 * unit, m.2 * unit, m.3 * unit), c);
        }
    }
    /// Choices side by side, one of them raised; returns the right edge.
    fn segments(&mut self, g: &Gfx, t: &Theme, x: f32, y: f32, h: f32, options: &[(&str, bool, Act)]) -> f32 {
        let widths: Vec<f32> = options.iter().map(|o| g.width(o.0, 13., Face::Bold) + 26.).collect();
        let total = widths.iter().sum::<f32>() + 6.;
        g.fill(rect(x, y, total, h), 8., t.card);
        let mut left = x + 3.;
        for (o, w) in options.iter().zip(widths) {
            let r = rect(left, y + 3., w, h - 6.);
            let over = self.hovered(r);
            if o.1 {
                g.fill(r, 6., t.back);
                g.frame(r, 6., t.line, 1.);
            } else if over {
                g.fill(r, 6., t.hover);
            }
            let ink = if o.1 || over { t.text } else { t.muted };
            g.label(o.0, r, 13., if o.1 { Face::Bold } else { Face::Normal }, ink, Align::Center);
            self.zones.push((r, o.2));
            left += w;
        }
        x + total
    }
    fn caption(&self, at: &Geometry, i: usize) -> Rect {
        rect(at.w - CAPTION * (3 - i) as f32, 0., CAPTION, TOP - 1.)
    }
    fn draw_header(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        g.fill(rect(0., 0., at.w, TOP), 0., t.back);
        g.line((0., TOP - 0.5), (at.w, TOP - 0.5), t.line, 1.);
        Self::mark(g, 16., 12., 2., t.fill);
        let mut x = 48.;
        if at.side > 0. {
            g.label(tr::TITLE, rect(48., 0., at.side - 56., TOP - 1.), 14., Face::Bold, t.text, Align::Left);
            x = at.side + 12.;
        } else {
            x = self.button(g, t, rect(x, 7., 32., 30.), "\u{e710}", "", false, Act::New) + 6.;
        }
        let page = self.page;
        let pages = [
            (tr::CHAT, page == Page::Chat, Act::Go(Page::Chat)),
            (tr::LIVE, page == Page::Live, Act::Go(Page::Live)),
            (tr::MODELS_PAGE, page == Page::Models, Act::Go(Page::Models)),
            (tr::SETTINGS, matches!(page, Page::Settings | Page::Diagnostic), Act::Go(Page::Settings)),
        ];
        x = self.segments(g, t, x, 6., 32., &pages) + 16.;
        let mut end = at.w - 3. * CAPTION - 8.;
        if page == Page::Chat {
            if at.w - at.side >= 760. {
                let w = Self::fit(g, "\u{e9d9}", tr::METRICS);
                end -= w;
                self.button(g, t, rect(end, 7., w, 30.), "\u{e9d9}", tr::METRICS, false, Act::Panel);
                end -= 12.;
            }
            if let Some(a) = self.active
                && end - x > 60.
            {
                let title = &self.conversations[a].title;
                g.label(title, rect(x, 0., end - x, TOP - 1.), 13.5, Face::Bold, t.text, Align::Center);
            }
        }
        // SAFETY: the window is owned by this thread.
        let zoomed = unsafe { IsZoomed(self.hwnd) }.as_bool();
        let glyphs = ["\u{e921}", if zoomed { "\u{e923}" } else { "\u{e922}" }, "\u{e8bb}"];
        for (i, glyph) in glyphs.into_iter().enumerate() {
            let r = self.caption(at, i);
            let over = self.hovered(r);
            if over {
                g.fill(r, 0., if i == 2 { 0xc42b1c } else { t.hover });
            }
            g.icon(glyph, r, 10., if over && i == 2 { 0xffffff } else { t.text });
        }
        if page != Page::Chat && !self.loading_shown() {
            self.draw_head(g, t, at);
        }
    }
    /// The way back, the name of the page, and what applies to all of it.
    fn draw_head(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        g.fill(rect(at.side + 1., TOP, at.w - at.side - 1., HEAD - TOP - 12.), 0., t.back);
        let w = Self::fit(g, "\u{e72b}", tr::BACK);
        let left = at.side + 24.;
        let x = self.button(g, t, rect(left, TOP + 14., w, 32.), "\u{e72b}", tr::BACK, true, Act::Go(Page::Chat)) + 16.;
        let title = match self.page {
            Page::Live => tr::LIVE,
            Page::Models => tr::MODELS_PAGE,
            Page::Diagnostic => tr::DIAGNOSTIC,
            _ => tr::SETTINGS,
        };
        let row = rect(x, TOP + 14., (at.w - x - 24.).max(1.), 32.);
        let wide = g.label(title, row, 18., Face::Bold, t.accent, Align::Left);
        if self.page == Page::Live && row.w > 330. {
            let hint = rect(x + wide + 12., row.y + 2., 130., 32.);
            g.label(tr::LIVE_HINT, hint, 13., Face::Normal, t.muted, Align::Left);
            let spans = [1, 5, 15].map(|m| (m, format!("{m} min")));
            let options = spans.each_ref().map(|(m, s)| (s.as_str(), self.span == *m, Act::Span(*m)));
            let need = options.iter().map(|o| g.width(o.0, 13., Face::Bold) + 26.).sum::<f32>() + 6.;
            self.segments(g, t, at.w - 24. - need, TOP + 14., 32., &options);
        }
    }
    fn draw_foot(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        let bar = rect(0., at.h - FOOT, at.w, FOOT);
        g.fill(bar, 0., t.back);
        g.line((0., bar.y + 0.5), (at.w, bar.y + 0.5), t.line, 1.);
        let (text, level) = self.status();
        let ink = [t.fill, t.fill, t.danger, t.muted][usize::from(level)];
        g.fill(rect(17., bar.y + 10.5, 8., 8.), 4., ink);
        let left = g.label(&text, rect(33., bar.y + 1., at.w * 0.5, FOOT), 12.5, Face::Normal, t.muted, Align::Left);
        let gib = |key: &str, what: &str| {
            let v = self.smooth.get(key)?;
            Some(format!("{:.0} Go {what}", v / GIB))
        };
        let parts = [
            Some(self.addr.clone()),
            gib("ram_used", "RAM"),
            gib("vram_used", "carte"),
        ];
        let mut right = at.w - 16.;
        for part in parts.into_iter().flatten() {
            let w = g.width(&part, 12., Face::Mono);
            if right - w < 33. + left + 20. {
                break;
            }
            g.label(&part, rect(right - w, bar.y + 1., w + 2., FOOT), 12., Face::Mono, t.muted, Align::Left);
            right -= w + 24.;
        }
    }
    fn draw_side(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        g.fill(rect(0., TOP, at.side, at.h - TOP), 0., t.side);
        g.line((at.side + 0.5, TOP), (at.side + 0.5, at.h), t.line, 1.);
        let new = rect(12., TOP + 12., at.side - 24., 34.);
        if self.hovered(new) {
            g.fill(new, 7., t.hover);
        }
        g.icon("\u{e710}", rect(new.x + 8., new.y, 18., new.h), 12.5, t.accent);
        g.label(tr::NEW, rect(new.x + 34., new.y, new.w - 40., new.h), 13.5, Face::Normal, t.text, Align::Left);
        self.zones.push((new, Act::New));
        g.fill(rect(12., TOP + 52., at.side - 24., 34.), 7., t.card);
        g.icon("\u{e721}", rect(20., TOP + 52., 18., 34.), 12., t.muted);

        let area = rect(0., LIST, at.side, (at.h - FOOT - self.models_height() - LIST).max(0.));
        g.clip(area, || {
            for (y, conversation, day) in self.rows().0 {
                let r = rect(12., LIST + y - self.side_scroll, at.side - 24., 34.);
                if r.y + r.h < area.y || r.y > area.y + area.h {
                    continue;
                }
                let Some(i) = conversation else {
                    g.label(day, rect(24., r.y + 4., r.w - 24., 22.), 12., Face::Normal, t.muted, Align::Left);
                    continue;
                };
                let over = self.hovered(r) && area.has(self.mouse.0, self.mouse.1);
                if self.active == Some(i) || self.renaming == Some(i) {
                    g.fill(r, 7., t.card);
                } else if over {
                    g.fill(r, 7., t.hover);
                }
                if self.renaming == Some(i) {
                    continue;
                }
                if self.deleting == Some(i) {
                    let text = rect(r.x + 12., r.y, r.w - 100., r.h);
                    g.label(tr::DELETE_CONFIRM, text, 13., Face::Normal, t.danger, Align::Left);
                    let y = rect(r.x + r.w - 92., r.y + 3., 42., 28.);
                    self.button(g, t, y, "", tr::YES, false, Act::Delete(i));
                    let n = rect(r.x + r.w - 48., r.y + 3., 44., 28.);
                    self.button(g, t, n, "", tr::NO, false, Act::Keep);
                    continue;
                }
                let tools = if over { 60. } else { 0. };
                let here = self.active == Some(i);
                g.label(
                    &self.conversations[i].title,
                    rect(r.x + 12., r.y, r.w - 20. - tools, r.h),
                    13.5,
                    if here { Face::Bold } else { Face::Normal },
                    t.text,
                    Align::Left,
                );
                // Only the visible part can be clicked.
                let top = r.y.max(area.y);
                let bottom = (r.y + r.h).min(area.y + area.h);
                self.zones
                    .push((rect(r.x, top, r.w, bottom - top), Act::Open(i)));
                if over {
                    let e = rect(r.x + r.w - 62., r.y + 3., 28., 28.);
                    self.button(g, t, e, "\u{e70f}", "", false, Act::Rename(i));
                    let d = rect(r.x + r.w - 32., r.y + 3., 28., 28.);
                    self.button(g, t, d, "\u{e74d}", "", false, Act::AskDelete(i));
                }
            }
        });

        let y = at.h - FOOT - self.models_height();
        g.line((12., y + 0.5), (at.side - 12., y + 0.5), t.line, 1.);
        g.label(tr::MODEL, rect(24., y + 6., 120., 22.), 12., Face::Normal, t.muted, Align::Left);
        if self.models.is_empty() {
            g.label(tr::NONE, rect(24., y + 30., 120., 34.), 13.5, Face::Normal, t.muted, Align::Left);
        }
        for (k, name) in self.models.iter().take(4).map(|m| m.name.clone()).enumerate().collect::<Vec<_>>() {
            let r = rect(12., y + 30. + k as f32 * 36., at.side - 24., 34.);
            let (word, loaded) = self.model_word(k);
            if loaded {
                g.fill(r, 7., t.card);
            } else if self.hovered(r) {
                g.fill(r, 7., t.hover);
            }
            let dot = rect(r.x + 12., r.y + 13., 8., 8.);
            if loaded {
                g.fill(dot, 4., t.fill);
            } else {
                g.frame(dot, 4., t.muted, 1.);
            }
            let (face, ink) = if loaded { (Face::Bold, t.text) } else { (Face::Normal, t.muted) };
            let power = loaded && self.can_unload();
            let aside = if power { 34. } else { 12. };
            g.label(&name, rect(r.x + 30., r.y, r.w - 88. - aside, r.h), 13.5, face, ink, Align::Left);
            g.label(word, rect(r.x, r.y, r.w - aside, r.h), 12.5, Face::Normal, t.muted, Align::Right);
            self.zones.push((r, Act::Model(k)));
            if power {
                self.button(g, t, rect(r.x + r.w - 31., r.y + 3., 28., 28.), "\u{e7e8}", "", false, Act::Unload);
            }
        }
    }
    /// What to say of a model, and whether it can be used now.
    fn model_word(&self, k: usize) -> (&'static str, bool) {
        let loading = self.state() == "loading";
        match self.moving {
            Some(true) => return (tr::LOADING_MODEL, false),
            Some(false) => return (tr::UNLOADING, false),
            None => {}
        }
        match self.model(k) {
            Some(m) if self.awaited.as_deref() == Some(m.id.as_str()) => (tr::LOADING_MODEL, false),
            Some(m) if !m.found => (tr::ABSENT, false),
            Some(m) if m.loaded && self.awaited.is_none() && loading => (tr::LOADING_MODEL, false),
            Some(m) if m.loaded && self.awaited.is_none() => (tr::LOADED, true),
            Some(_) => (tr::LOAD, false),
            None => (tr::NONE, false),
        }
    }

    fn arrange(&mut self, at: &Geometry) {
        let mut y = 20.;
        let size = self.font_size();
        let count = self
            .active
            .map_or(0, |a| self.conversations[a].messages.len());
        self.items.truncate(count);
        self.items.resize_with(count, Item::default);
        for i in 0..count {
            let open = self.thought_open(i);
            let message = &self.conversations[self.active.unwrap()].messages[i];
            let item = &mut self.items[i];
            item.update(&self.text, message, open, at.column.w, size);
            item.top = y;
            // The buttons under an answer.
            y += item.height + if item.user { 22. } else { 48. };
        }
        self.content = y;
        let max = self.max_scroll(at);
        if self.stick {
            self.scroll = max;
        }
        self.scroll = self.scroll.clamp(0., max);
    }
    fn draw_chat(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        self.arrange(at);
        let c = at.column;
        if self.items.is_empty() {
            let y = c.y + c.h * 0.42;
            Self::mark(g, c.x + c.w / 2. - 30., y - 88., 6., t.fill);
            g.label(tr::WELCOME, rect(c.x, y, c.w, 40.), 26., Face::Bold, t.text, Align::Center);
            let (state, level) = self.status();
            let hint = if level == 0 { tr::WELCOME_HINT.into() } else { state };
            g.label(&hint, rect(c.x, y + 44., c.w, 24.), 14., Face::Normal, t.muted, Align::Center);
            if let Some(keeper) = self.keeper.as_ref().filter(|_| !self.online && self.moving.is_none()) {
                let text = format!("{} {}", tr::LOAD_NAMED, keeper.model.name);
                let wide = Self::fit(g, "\u{e7e8}", &text);
                let r = rect(c.x + (c.w - wide) / 2., y + 84., wide, 36.);
                self.button(g, t, r, "\u{e7e8}", &text, true, Act::Model(0));
            }
        }
        let area = rect(at.side, c.y, at.w - at.side - at.panel, c.h);
        g.clip(area, || self.draw_messages(g, t, at));
        if self.max_scroll(at) > 0. {
            let (top, size) = self.thumb(at);
            let x = at.w - at.panel - 9.;
            g.fill(rect(x, top, 5., size), 2.5, t.line);
        }
        if !self.stick {
            let r = rect(c.x + c.w / 2. - 17., c.y + c.h - 42., 34., 34.);
            g.fill(r, 17., t.card);
            g.frame(r, 17., t.line, 1.);
            g.icon("\u{e74b}", r, 13., t.text);
            self.zones.push((r, Act::Bottom));
        }
        self.draw_composer(g, t, at);
    }
    fn draw_messages(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        let c = at.column;
        let area = rect(at.side, c.y, at.w - at.side - at.panel, c.h);
        let first_zone = self.zones.len();
        let items = std::mem::take(&mut self.items);
        let selected = self.selected();
        let live = self.generation.is_some();
        for (i, item) in items.iter().enumerate() {
            let top = c.y + item.top - self.scroll;
            if top > area.y + area.h || top + item.height + 48. < area.y {
                continue;
            }
            let last = i + 1 == items.len();
            let message = &self.conversations[self.active.unwrap()].messages[i];
            let (stopped, empty) = (message.stopped, message.content.is_empty());
            if item.user
                && let Some(p) = item.pieces.first()
            {
                let w = c.w - p.x + PAD;
                g.fill(rect(c.x + p.x - PAD, top, w, item.height), 14., t.bubble);
            }
            if let Some(y) = item.thought_bar {
                let open = self.thought_open(i);
                let text = if live && last && empty {
                    format!("{} ({} s)", tr::THINKING, self.started.elapsed().as_secs())
                } else {
                    tr::THOUGHT.into()
                };
                let r = rect(c.x - 8., top + y - 2., Self::fit(g, " ", &text), 26.);
                let glyph = if open { "\u{e70d}" } else { "\u{e76c}" };
                self.button(g, t, r, glyph, &text, false, Act::Thought(i));
                let end = item
                    .pieces
                    .iter()
                    .filter(|p| p.kind == Kind::Thought)
                    .map(|p| p.y + p.h)
                    .fold(0., f32::max);
                if end > 0. {
                    g.fill(rect(c.x + 2., top + y + 30., 2., end - y - 30.), 1., t.fill);
                }
            }
            for (k, p) in item.pieces.iter().enumerate() {
                let (x, y) = (c.x + p.x, top + p.y);
                if y > area.y + area.h || y + p.h + PAD < area.y {
                    continue;
                }
                if let Kind::Code(name) = &p.kind {
                    let r = rect(c.x, y - CODE_HEAD, c.w, p.h + CODE_HEAD + PAD - 2.);
                    g.fill(r, 9., t.code);
                    g.frame(r, 9., t.line, 1.);
                    let name = if name.is_empty() { tr::CODE } else { name };
                    let head = rect(r.x + PAD, r.y, r.w - 120., CODE_HEAD);
                    g.label(name, head, 12., Face::Normal, t.muted, Align::Left);
                    let w = Self::fit(g, " ", tr::COPY);
                    let b = rect(r.x + r.w - w - 4., r.y + 3., w, 24.);
                    self.button(g, t, b, "\u{e8c8}", tr::COPY, false, Act::CopyCode(i, k));
                }
                if p.kind == Kind::Cell(true, true) || p.kind == Kind::Cell(false, true) {
                    let below = item.pieces[k + 1..]
                        .iter()
                        .take_while(|q| matches!(q.kind, Kind::Cell(..)))
                        .any(|q| q.kind == Kind::Cell(false, true));
                    if below {
                        let y = (y + p.h + ROW_PAD).round() + 0.5;
                        g.line((c.x, y), (c.x + c.w, y), t.line, 1.);
                    }
                }
                if let Some(bullet) = &p.bullet {
                    let r = rect(x - 34., y, 28., self.font_size() * 1.5);
                    g.label(bullet, r, self.font_size(), Face::Normal, t.muted, Align::Right);
                }
                if let Some((a, b)) = selected
                    && let Some((start, end)) = self.range(i, k, p.text.len() as u32, a, b)
                {
                    p.highlight(g, x, y, start, end, t.select);
                }
                let ink = if p.kind == Kind::Thought { t.muted } else { t.text };
                g.draw(&p.layout, x, y, ink);
            }
            if item.user {
                continue;
            }
            let y = top + item.height + 8.;
            if live && last {
                if empty && item.thought_bar.is_none() {
                    g.label(tr::WAITING, rect(c.x, y, c.w, 26.), 14., Face::Normal, t.muted, Align::Left);
                } else {
                    g.fill(rect(c.x, y + 9., 9., 9.), 2., t.fill);
                    if self.state() == "decode"
                        && let Some(speed) = self.speed()
                    {
                        let r = rect(c.x + 18., y, c.w, 26.);
                        g.label(&speed, r, 13., Face::Figure, t.accent, Align::Left);
                    }
                }
                continue;
            }
            let mut x = c.x - 8.;
            if !empty {
                let w = Self::fit(g, " ", tr::COPY);
                x = self.button(g, t, rect(x, y, w, 26.), "\u{e8c8}", tr::COPY, false, Act::CopyMessage(i)) + 4.;
            }
            if last {
                let w = Self::fit(g, " ", tr::RETRY);
                x = self.button(g, t, rect(x, y, w, 26.), "\u{e72c}", tr::RETRY, false, Act::Retry) + 12.;
            }
            let failure = self.failure.as_ref().filter(|_| last);
            let note = match failure {
                Some(e) => format!("{} : {e}", tr::FAILED),
                None if stopped => tr::STOPPED.into(),
                None if last => self.last_speed.clone().unwrap_or_default(),
                None => String::new(),
            };
            let ink = if failure.is_some() { t.danger } else { t.muted };
            g.label(&note, rect(x, y, c.x + c.w - x, 26.), 13., Face::Normal, ink, Align::Left);
        }
        self.items = items;
        // Nothing outside the visible area can be clicked.
        let mut k = first_zone;
        while k < self.zones.len() {
            let r = &mut self.zones[k].0;
            let bottom = (r.y + r.h).min(area.y + area.h);
            r.y = r.y.max(area.y);
            r.h = bottom - r.y;
            if r.h <= 0. {
                self.zones.remove(k);
            } else {
                k += 1;
            }
        }
    }
    fn draw_composer(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        let c = at.composer;
        g.fill(c, 12., t.back);
        g.frame(c, 12., t.line, 1.);
        self.zones.push((c, Act::Compose));
        let y = c.y + c.h - 44.;
        let mut modes = self.modes(&[("approx", tr::FAST), ("exact", tr::EXACT)]);
        if modes.is_empty() {
            modes = self.modes(&[("performance", tr::PERFORMANCE)]);
        }
        let mut x = self.segments(g, t, c.x + 12., y, 32., &modes);
        let effort = tr::EFFORT_NAMES
            .iter()
            .rev()
            .find(|e| e.0 <= self.settings.reasoning_effort)
            .map_or("", |e| e.1);
        let text = format!("{} : {}", tr::EFFORT, effort.to_lowercase());
        let w = Self::fit(g, "\u{e82f}", &text);
        x += 8.;
        if x + w < c.x + c.w - 60. {
            self.button(g, t, rect(x, y, w, 30.), "\u{e82f}", &text, false, Act::NextEffort);
        }
        let r = rect(c.x + c.w - 46., y - 1., 34., 34.);
        if self.generation.is_some() {
            self.button(g, t, r, "\u{e71a}", "", true, Act::Stop);
        } else if self.can_send() {
            self.button(g, t, r, "\u{e724}", "", true, Act::Send);
        } else {
            g.fill(r, 8., t.hover);
            g.icon("\u{e724}", r, 14., t.muted);
            self.zones.push((r, Act::Send));
        }
        let hint = if self.generation.is_some() { tr::HINT_BUSY } else { tr::HINT };
        g.label(hint, rect(c.x, c.y + c.h + 3., c.w, 24.), 12., Face::Normal, t.muted, Align::Center);
    }

    fn choices(&mut self, g: &Gfx, t: &Theme, x: f32, y: f32, options: &[(&str, bool, Act)]) {
        self.segments(g, t, x, y, 36., options);
    }
    #[allow(clippy::too_many_arguments)]
    fn stepper(&mut self, g: &Gfx, t: &Theme, x: f32, y: f32, value: &str, less: Act, more: Act) {
        g.fill(rect(x, y, 150., 36.), 9., t.card);
        self.button(g, t, rect(x + 3., y + 3., 40., 30.), "\u{e738}", "", false, less);
        g.label(value, rect(x + 44., y, 62., 36.), 14., Face::Bold, t.text, Align::Center);
        self.button(g, t, rect(x + 107., y + 3., 40., 30.), "\u{e710}", "", false, more);
    }
    fn draw_models(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        let (x, w) = (at.side + 24., (at.w - at.side - 48.).min(860.));
        let start = HEAD - self.page_scroll;
        let mut y = start + g.paragraph(tr::MODELS_HELP, x, start - 4., w, 13., Face::Normal, t.muted) + 22.;
        if self.models.is_empty() {
            y += g.paragraph(tr::NO_MODELS, x, y, w, 14., Face::Normal, t.text) + 12.;
        }
        for (k, model) in self.models.clone().into_iter().enumerate() {
            let (word, loaded) = self.model_word(k);
            let r = rect(x, y, w, 132.);
            let size = model.bytes.map(|b| format!("{:.0} Go", b / GIB));
            g.panel(t, r, &model.name, size.as_deref().unwrap_or(""));
            g.fill(rect(x + 16., y + 25., 8., 8.), 4., if loaded { t.fill } else { t.empty });
            let state = if word == tr::LOAD { tr::READY_TO_LOAD } else { word };
            g.label(state, rect(x + 34., y + 16., w - 60., 26.), 13.5, Face::Bold, t.text, Align::Left);
            let folder = model.folder.as_deref().unwrap_or(tr::NO_FOLDER);
            g.label(tr::FOLDER, rect(x + 16., y + 48., 70., 22.), 13., Face::Normal, t.muted, Align::Left);
            g.label(folder, rect(x + 86., y + 48., w - 102., 22.), 12.5, Face::Mono, t.text, Align::Left);
            let wide = Self::fit(g, "\u{e838}", tr::BROWSE);
            let b = rect(x + 16., y + 84., wide, 32.);
            // The folder is asked of the engine, which has to be there.
            let left = if self.online {
                g.fill(b, 8., t.card);
                self.button(g, t, b, "\u{e838}", tr::BROWSE, false, Act::Browse(k)) + 10.
            } else {
                b.x
            };
            if loaded && self.can_unload() && !self.doubt {
                let r = rect(left, b.y, Self::fit(g, "\u{e7e8}", tr::UNLOAD), 32.);
                g.fill(r, 8., t.card);
                self.button(g, t, r, "\u{e7e8}", tr::UNLOAD, false, Act::Unload);
            }
            if word == tr::LOAD && self.awaited.is_none() && self.state() != "loading" {
                let wide = Self::fit(g, "", tr::LOAD_THIS);
                self.button(g, t, rect(left, b.y, wide, 32.), "", tr::LOAD_THIS, true, Act::Model(k));
            }
            y += r.h + 24.;
        }
        if self.doubt {
            y += g.paragraph(tr::UNLOAD_CONFIRM, x, y, w, 14., Face::Normal, t.text) + 10.;
            let yes = rect(x, y, Self::fit(g, "", tr::UNLOAD_ANYWAY), 32.);
            let left = self.button(g, t, yes, "", tr::UNLOAD_ANYWAY, true, Act::UnloadAnyway) + 10.;
            let no = rect(left, y, Self::fit(g, "", tr::KEEP_LOADED), 32.);
            g.fill(no, 8., t.card);
            self.button(g, t, no, "", tr::KEEP_LOADED, false, Act::KeepLoaded);
            y += 50.;
        }
        if let Some(error) = &self.refused {
            y += g.paragraph(error, x, y, w, 13., Face::Normal, t.danger) + 12.;
        }
        self.limit_page(y - start, at);
    }
    fn draw_settings(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        let (x, w) = (at.column.x, at.column.w);
        let start = HEAD - self.page_scroll;
        let mut y = start;
        let head = |y: f32, name: &str, help: &str| -> f32 {
            g.label(name, rect(x, y, w, 24.), 15., Face::Bold, t.text, Align::Left);
            if help.is_empty() {
                return y + 30.;
            }
            y + 26. + g.paragraph(help, x, y + 24., w, 13., Face::Normal, t.muted) + 6.
        };
        let s = self.settings.clone();
        y = head(y, tr::MODE, tr::MODE_HELP);
        let modes = self.modes(&[
            ("approx", tr::FAST),
            ("performance", tr::PERFORMANCE),
            ("exact", tr::EXACT),
        ]);
        self.choices(g, t, x, y, &modes);
        y = head(y + 58., tr::EFFORT, tr::EFFORT_HELP);
        let efforts = tr::EFFORT_NAMES.map(|(v, name)| (name, s.reasoning_effort == v, Act::Effort(v)));
        self.choices(g, t, x, y, &efforts);
        y = head(y + 58., tr::LIMIT, tr::LIMIT_HELP);
        self.choices(g, t, x, y, &[
            (tr::NO_LIMIT, s.max_tokens.is_none(), Act::Limit(None)),
            ("512", s.max_tokens == Some(512), Act::Limit(Some(512))),
            ("2048", s.max_tokens == Some(2048), Act::Limit(Some(2048))),
            ("8192", s.max_tokens == Some(8192), Act::Limit(Some(8192))),
        ]);
        y = head(y + 58., tr::TEMPERATURE, tr::TEMPERATURE_HELP);
        let value = comma(f64::from(s.temperature), 1);
        self.stepper(g, t, x, y, &value, Act::Temperature(-1), Act::Temperature(1));
        y = head(y + 58., tr::TOP_P, tr::TOP_P_HELP);
        let value = comma(f64::from(s.top_p), 2);
        self.stepper(g, t, x, y, &value, Act::TopP(-1), Act::TopP(1));
        y = head(y + 58., tr::THEME, "");
        let themes = tr::THEME_NAMES.map(|(v, name)| (name, s.theme == v, Act::Theme(v)));
        self.choices(g, t, x, y, &themes);
        y = head(y + 58., tr::FONT, "");
        self.stepper(g, t, x, y, &s.font_size.to_string(), Act::Font(-1), Act::Font(1));
        y += 58.;
        let width = Self::fit(g, "\u{e9d9}", tr::SEE_DIAGNOSTIC);
        let r = rect(x, y, width, 34.);
        g.fill(r, 7., t.card);
        self.button(g, t, r, "\u{e9d9}", tr::SEE_DIAGNOSTIC, false, Act::Go(Page::Diagnostic));
        self.limit_page(y + 60. - start, at);
    }
    fn limit_page(&mut self, height: f32, at: &Geometry) {
        let max = (height - (at.h - FOOT - HEAD)).max(0.);
        if self.page_scroll > max {
            self.page_scroll = max;
            invalidate(self.hwnd);
        }
        self.zones
            .retain(|z| z.0.y >= HEAD - 12. && z.0.y + z.0.h <= at.h - FOOT);
    }
    fn draw_diagnostic(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        let (x, w) = (at.column.x, at.column.w);
        let start = HEAD - self.page_scroll;
        let width = Self::fit(g, "\u{e8c8}", tr::COPY_REPORT);
        let r = rect(x, start, width, 34.);
        g.fill(r, 7., t.card);
        self.button(g, t, r, "\u{e8c8}", tr::COPY_REPORT, false, Act::CopyReport);
        let y = start + 46.;
        let y = y + g.paragraph(tr::REPORT_HELP, x, y, w, 13., Face::Normal, t.muted) + 16.;
        let y = y + g.paragraph(&self.report(), x, y, w, 13., Face::Mono, t.text);
        self.limit_page(y + 40. - start, at);
    }
}

/// The folder dialog of Windows. None when it is closed without a choice.
fn pick_folder(owner: isize, title: &str, from: Option<&str>) -> windows::core::Result<Option<String>> {
    // SAFETY: COM is opened and closed on this thread, around all uses of its objects; strings outlive the calls.
    unsafe {
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
        let result = (|| {
            let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
            dialog.SetOptions(dialog.GetOptions()? | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)?;
            dialog.SetTitle(PCWSTR(wide(title).as_ptr()))?;
            if let Some(from) = from
                && let Ok(item) = SHCreateItemFromParsingName::<_, _, IShellItem>(PCWSTR(wide(from).as_ptr()), None)
            {
                let _ = dialog.SetFolder(&item);
            }
            match dialog.Show(HWND(owner as *mut _)) {
                Err(e) if e.code() == ERROR_CANCELLED.to_hresult() => return Ok(None),
                other => other?,
            }
            let name = dialog.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
            let path = name.to_string();
            CoTaskMemFree(Some(name.0.cast()));
            Ok(path.ok())
        })();
        CoUninitialize();
        result
    }
}
/// Asks for a message when the mouse leaves.
fn track(hwnd: HWND, flags: TRACKMOUSEEVENT_FLAGS) {
    let mut track = TRACKMOUSEEVENT {
        cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
        dwFlags: flags,
        hwndTrack: hwnd,
        dwHoverTime: 0,
    };
    // SAFETY: the structure is complete and read during the call.
    unsafe {
        let _ = TrackMouseEvent(&mut track);
    }
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, kind: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    // SAFETY: the callback handles messages for our registered top-level window.
    unsafe {
        match kind {
            WM_CLOSE => {
                UI.with(|ui| {
                    if let Ok(mut ui) = ui.try_borrow_mut()
                        && let Some(ui) = ui.as_mut()
                    {
                        ui.finish_rename(true);
                        ui.cancel();
                        let mut bounds = RECT::default();
                        if GetWindowRect(hwnd, &mut bounds).is_ok() {
                            ui.settings.window.maximized = IsZoomed(hwnd).as_bool();
                            if !ui.settings.window.maximized && !IsIconic(hwnd).as_bool() {
                                ui.settings.window.x = bounds.left;
                                ui.settings.window.y = bounds.top;
                                ui.settings.window.w = (bounds.right - bounds.left).max(320) as u32;
                                ui.settings.window.h = (bounds.bottom - bounds.top).max(240) as u32;
                            }
                        }
                        ui.save_settings();
                    }
                });
                let _ = DestroyWindow(hwnd);
                return LRESULT(0);
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                return LRESULT(0);
            }
            WM_ERASEBKGND => return LRESULT(1),
            // The window draws its own title bar: only the borders on the sides and below stay outside.
            WM_NCCALCSIZE if wparam.0 != 0 => {
                let area = lparam.0 as *mut RECT;
                let top = (*area).top;
                DefWindowProcW(hwnd, kind, wparam, lparam);
                (*area).top = top;
                if IsZoomed(hwnd).as_bool() {
                    // A maximized window is larger than the screen by its border.
                    let dpi = GetDpiForWindow(hwnd);
                    (*area).top += GetSystemMetricsForDpi(SM_CYSIZEFRAME, dpi)
                        + GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi);
                }
                return LRESULT(0);
            }
            WM_NCHITTEST => {
                let usual = DefWindowProcW(hwnd, kind, wparam, lparam);
                if usual.0 != HTCLIENT as isize {
                    return usual;
                }
                let place = UI.with(|ui| ui.try_borrow().ok().and_then(|ui| Some(ui.as_ref()?.frame_hit(lparam))));
                return LRESULT(place.unwrap_or(HTCLIENT) as isize);
            }
            // The three buttons are drawn here, but Windows is told where they are, for its layout menu.
            WM_NCLBUTTONDOWN | WM_NCLBUTTONDBLCLK if matches!(wparam.0 as u32, HTMINBUTTON | HTMAXBUTTON | HTCLOSE) => {
                return LRESULT(0);
            }
            WM_NCLBUTTONUP if matches!(wparam.0 as u32, HTMINBUTTON | HTMAXBUTTON | HTCLOSE) => {
                let command = match wparam.0 as u32 {
                    HTMINBUTTON => SC_MINIMIZE,
                    HTCLOSE => SC_CLOSE,
                    _ if IsZoomed(hwnd).as_bool() => SC_RESTORE,
                    _ => SC_MAXIMIZE,
                };
                let _ = PostMessageW(hwnd, WM_SYSCOMMAND, WPARAM(command as usize), LPARAM(0));
                return LRESULT(0);
            }
            WM_CTLCOLOREDIT => {
                let (text, back, brush) = EDIT.get();
                let dc = HDC(wparam.0 as *mut _);
                SetTextColor(dc, text);
                SetBkColor(dc, back);
                return LRESULT(brush.0 as isize);
            }
            WM_GETMINMAXINFO => {
                let info = &mut *(lparam.0 as *mut MINMAXINFO);
                info.ptMinTrackSize.x = 480;
                info.ptMinTrackSize.y = 420;
                return LRESULT(0);
            }
            WM_DPICHANGED => {
                UI.with(|ui| {
                    if let Ok(mut ui) = ui.try_borrow_mut()
                        && let Some(ui) = ui.as_mut()
                    {
                        ui.dpi = (wparam.0 & 0xffff) as f32;
                        ui.gfx = None;
                        ui.apply_theme();
                    }
                });
                let proposed = *(lparam.0 as *const RECT);
                let _ = SetWindowPos(
                    hwnd,
                    None,
                    proposed.left,
                    proposed.top,
                    proposed.right - proposed.left,
                    proposed.bottom - proposed.top,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
                return LRESULT(0);
            }
            WM_PAINT => {
                let mut paint = PAINTSTRUCT::default();
                BeginPaint(hwnd, &mut paint);
                UI.with(|ui| {
                    if let Ok(mut ui) = ui.try_borrow_mut()
                        && let Some(ui) = ui.as_mut()
                    {
                        ui.paint();
                    }
                });
                let _ = EndPaint(hwnd, &paint);
                return LRESULT(0);
            }
            _ => {}
        }
        let handled = UI.with(|ui| {
            let Ok(mut ui) = ui.try_borrow_mut() else {
                return false;
            };
            let Some(ui) = ui.as_mut() else { return false };
            let scale = 96. / ui.dpi;
            let x = f32::from(lparam.0 as i16) * scale;
            let y = f32::from((lparam.0 >> 16) as i16) * scale;
            match kind {
                WM_COMMAND if (wparam.0 >> 16) & 0xffff == EN_CHANGE => match wparam.0 & 0xffff {
                    SEARCH => ui.filter(),
                    COMPOSER => ui.layout(),
                    _ => {}
                },
                WM_SIZE => ui.layout(),
                WM_SETTINGCHANGE => {
                    ui.apply_theme();
                    return false;
                }
                WAKE => ui.updates(),
                WM_TIMER if wparam.0 == 1 => {
                    let _ = KillTimer(hwnd, 1);
                    invalidate(hwnd);
                }
                WM_NCMOUSEMOVE => {
                    track(hwnd, TME_LEAVE | TME_NONCLIENT);
                    ui.mouse = ui.point_at(lparam);
                    invalidate(hwnd);
                    return false;
                }
                WM_NCMOUSELEAVE => {
                    ui.mouse = (-1., -1.);
                    invalidate(hwnd);
                }
                WM_MOUSEMOVE => {
                    track(hwnd, TME_LEAVE);
                    ui.mouse = (x, y);
                    if ui.drag != Drag::None {
                        ui.mouse_drag(x, y);
                    }
                    invalidate(hwnd);
                }
                WM_MOUSELEAVE => {
                    ui.mouse = (-1., -1.);
                    invalidate(hwnd);
                }
                WM_LBUTTONDOWN | WM_LBUTTONDBLCLK => {
                    SetCapture(hwnd);
                    ui.mouse = (x, y);
                    ui.mouse_down(x, y, kind == WM_LBUTTONDBLCLK);
                }
                WM_LBUTTONUP => {
                    ui.drag = Drag::None;
                    let _ = ReleaseCapture();
                    if let Some(act) = ui.pressed.take()
                        && ui.hit(x, y) == Some(act)
                    {
                        ui.act(act);
                    }
                }
                WM_CAPTURECHANGED => ui.drag = Drag::None,
                WM_MOUSEWHEEL => ui.wheel(f32::from((wparam.0 >> 16) as i16)),
                WM_SETCURSOR if (lparam.0 & 0xffff) as u32 == HTCLIENT && HWND(wparam.0 as *mut _) == hwnd => {
                    let g = ui.geometry();
                    let over = ui.hit(ui.mouse.0, ui.mouse.1);
                    let text = ui.page == Page::Chat
                        && g.column.has(ui.mouse.0, ui.mouse.1)
                        && !ui.items.is_empty();
                    let name = match over {
                        Some(Act::Compose) => IDC_IBEAM,
                        Some(_) => IDC_HAND,
                        None if text => IDC_IBEAM,
                        None => IDC_ARROW,
                    };
                    if let Ok(cursor) = LoadCursorW(None, name) {
                        SetCursor(cursor);
                    }
                }
                _ => return false,
            }
            true
        });
        if handled {
            LRESULT(0)
        } else {
            DefWindowProcW(hwnd, kind, wparam, lparam)
        }
    }
}

pub fn startup_error(error: &str) {
    // SAFETY: both UTF-16 strings live through the synchronous dialog.
    unsafe {
        MessageBoxW(
            None,
            PCWSTR(wide(error).as_ptr()),
            PCWSTR(wide(tr::TITLE).as_ptr()),
            MB_OK | MB_ICONERROR,
        );
    }
}
pub fn run() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let mut url = String::from("http://127.0.0.1:8080");
    let mut root = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(tr::BAD_ARGUMENT)?;
        match flag.to_str() {
            Some("--url") => url = value.into_string().map_err(|_| tr::BAD_ARGUMENT)?,
            Some("--data-dir") => root = Some(PathBuf::from(value)),
            _ => return Err(tr::BAD_ARGUMENT.into()),
        }
    }
    let root = root
        .or_else(|| std::env::var_os("APPDATA").map(|p| PathBuf::from(p).join("KrollEngine")))
        .ok_or(tr::DATA_PATH)?;
    let endpoint = Endpoint::parse(&url)?;
    let client = Arc::new(Client::new(
        endpoint.clone(),
        std::env::var("ENG_API_KEY").ok(),
    )?);
    // SAFETY: all window registration, creation and message dispatch happen on this thread.
    unsafe {
        let _rich_edit = LoadLibraryW(w!("Msftedit.dll"))?;
        let instance = HINSTANCE(GetModuleHandleW(None)?.0);
        let class = w!("KrollEngineWindow");
        let wc = WNDCLASSW {
            style: CS_DBLCLKS,
            hInstance: instance,
            lpszClassName: class,
            lpfnWndProc: Some(wnd_proc),
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            hIcon: icon().unwrap_or_default(),
            ..Default::default()
        };
        if RegisterClassW(&wc) == 0 {
            return Err(windows::core::Error::from_win32().into());
        }
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class,
            PCWSTR(wide(tr::TITLE).as_ptr()),
            WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            1280,
            820,
            None,
            None,
            instance,
            None,
        )?;
        // Applies the frame without a title bar, which is not asked for at the creation.
        let _ = SetWindowPos(hwnd, None, 0, 0, 0, 0, SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER);
        let mut ui = Ui::create(hwnd, root, endpoint, client)?;
        ui.layout();
        UI.with(|state| *state.borrow_mut() = Some(ui));
        let _ = ShowWindow(hwnd, SW_SHOW);
        let mut msg = MSG::default();
        loop {
            let result = GetMessageW(&mut msg, None, 0, 0).0;
            if result == -1 {
                return Err(windows::core::Error::from_win32().into());
            }
            if result == 0 {
                break;
            }
            if msg.message == WM_KEYDOWN
                && UI.with(|ui| {
                    ui.try_borrow_mut()
                        .is_ok_and(|mut ui| ui.as_mut().is_some_and(|ui| ui.key(msg.hwnd, msg.wParam.0 as u32)))
                })
            {
                continue;
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        let ui = UI.with(|state| state.borrow_mut().take());
        if let Some(mut ui) = ui {
            let disk_thread = ui.disk_thread.take();
            drop(ui);
            if let Some(worker) = disk_thread {
                let _ = worker.join();
            }
        }
    }
    Ok(())
}
