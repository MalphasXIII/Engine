//! Direct2D drawing and the text of messages, laid out piece by piece. All units are DIPs.
use eng_ui::data::Message;
use eng_ui::markup::{self, Block, Inline};
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::rc::Rc;
use windows::Win32::Foundation::{BOOL, HWND};
use windows::Win32::Graphics::Direct2D::Common::*;
use windows::Win32::Graphics::Direct2D::*;
use windows::Win32::Graphics::DirectWrite::*;
use windows::core::{PCWSTR, Result, w};

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}
pub const fn rect(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect { x, y, w, h }
}
impl Rect {
    pub fn has(&self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }
    pub fn inset(&self, d: f32) -> Rect {
        rect(self.x + d, self.y + d, self.w - 2. * d, self.h - 2. * d)
    }
    fn d2d(&self) -> D2D_RECT_F {
        D2D_RECT_F {
            left: self.x,
            top: self.y,
            right: self.x + self.w.max(0.),
            bottom: self.y + self.h.max(0.),
        }
    }
}

/// 0xRRGGBB. Grays and one gold.
#[derive(Clone, Copy)]
pub struct Theme {
    pub dark: bool,
    /// Under panels and pages.
    pub back: u32,
    /// Under the messages.
    pub mid: u32,
    pub side: u32,
    pub card: u32,
    pub hover: u32,
    pub line: u32,
    pub text: u32,
    pub muted: u32,
    /// Gold to read or to draw thin lines.
    pub accent: u32,
    /// Gold to fill shapes, and its quieter shade.
    pub fill: u32,
    pub pale: u32,
    /// A square of a gauge with nothing in it.
    pub empty: u32,
    pub on_accent: u32,
    pub bubble: u32,
    pub code: u32,
    pub select: u32,
    pub danger: u32,
}
pub const DARK: Theme = Theme {
    dark: true,
    back: 0x0e0e0f,
    mid: 0x19191b,
    side: 0x121213,
    card: 0x242427,
    hover: 0x2e2e32,
    line: 0x3a3a3e,
    text: 0xececee,
    muted: 0x97979c,
    accent: 0xedbf4d,
    fill: 0xedbf4d,
    pale: 0x8a6d2a,
    empty: 0x2a2a2d,
    on_accent: 0x141414,
    bubble: 0x2a2a2d,
    code: 0x0e0e0f,
    select: 0x5e4b1a,
    danger: 0xff7b72,
};
pub const LIGHT: Theme = Theme {
    dark: false,
    back: 0xffffff,
    mid: 0xffffff,
    side: 0xf6f6f7,
    card: 0xebebed,
    hover: 0xdfdfe2,
    line: 0xcfcfd3,
    text: 0x1a1a1c,
    muted: 0x66666b,
    accent: 0x8a6300,
    fill: 0xcc9924,
    pale: 0xe8ca78,
    empty: 0xe6e6e9,
    on_accent: 0x1a1400,
    bubble: 0xebebed,
    code: 0xf6f6f7,
    select: 0xf6e2a8,
    danger: 0xc62828,
};
/// Between two colours, for a gauge that brightens towards its end.
pub fn blend(a: u32, b: u32, share: f32) -> u32 {
    let mix = |shift: u32| {
        let (a, b) = (((a >> shift) & 255) as f32, ((b >> shift) & 255) as f32);
        ((a + (b - a) * share.clamp(0., 1.)).round() as u32) << shift
    };
    mix(16) | mix(8) | mix(0)
}

/// Distance between two dots of a graph.
pub const DOT: f32 = 6.;

#[derive(Clone, Copy, PartialEq)]
pub enum Align {
    Left,
    Center,
    Right,
}

#[derive(Clone)]
pub struct Gfx {
    pub target: ID2D1HwndRenderTarget,
    brush: ID2D1SolidColorBrush,
    pub text: Text,
}
/// Creation of text layouts, independent of the device.
#[derive(Clone)]
pub struct Text {
    writer: IDWriteFactory,
    /// The families of Windows 11, or those of Windows 10.
    normal: PCWSTR,
    mono: PCWSTR,
    icon: PCWSTR,
    /// Lines already laid out, by text, size, face and width: an animation asks for the same ones at each frame.
    lines: Rc<RefCell<Lines>>,
}
type Lines = HashMap<(String, u32, Face, u32), IDWriteTextLayout>;
impl Text {
    pub fn new() -> Result<Self> {
        // SAFETY: shared factory with the matching interface type.
        unsafe {
            let writer: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
            let mut fonts = None;
            writer.GetSystemFontCollection(&mut fonts, false)?;
            let pick = |wanted: PCWSTR, other: PCWSTR| {
                let (mut index, mut found) = (0, BOOL(0));
                let known = fonts
                    .as_ref()
                    .is_some_and(|f| f.FindFamilyName(wanted, &mut index, &mut found).is_ok());
                if known && found.as_bool() { wanted } else { other }
            };
            Ok(Self {
                normal: pick(w!("Segoe UI Variable Text"), w!("Segoe UI")),
                mono: pick(w!("Cascadia Mono"), w!("Consolas")),
                icon: pick(w!("Segoe Fluent Icons"), w!("Segoe MDL2 Assets")),
                writer,
                lines: Rc::default(),
            })
        }
    }
    fn layout(&self, text: &[u16], size: f32, face: Face, width: f32) -> Result<IDWriteTextLayout> {
        // SAFETY: the text outlives the call and DirectWrite copies it.
        unsafe {
            let name = match face {
                Face::Mono | Face::Figure => self.mono,
                Face::Icon => self.icon,
                _ => self.normal,
            };
            let weight = if matches!(face, Face::Bold | Face::Figure) {
                DWRITE_FONT_WEIGHT_SEMI_BOLD
            } else {
                DWRITE_FONT_WEIGHT_NORMAL
            };
            let format = self.writer.CreateTextFormat(
                name,
                None,
                weight,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                size,
                w!("fr-FR"),
            )?;
            self.writer
                .CreateTextLayout(text, &format, width.max(1.), 1e6)
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Face {
    Normal,
    Bold,
    Mono,
    /// Numbers that matter: fixed pitch and bold.
    Figure,
    Icon,
}
fn color(value: u32) -> D2D1_COLOR_F {
    let part = |shift: u32| ((value >> shift) & 255) as f32 / 255.;
    D2D1_COLOR_F {
        r: part(16),
        g: part(8),
        b: part(0),
        a: 1.,
    }
}
fn measure(layout: &IDWriteTextLayout) -> (f32, f32) {
    let mut m = DWRITE_TEXT_METRICS::default();
    // SAFETY: valid output storage.
    unsafe {
        let _ = layout.GetMetrics(&mut m);
    }
    (m.widthIncludingTrailingWhitespace, m.height)
}

impl Gfx {
    pub fn new(factory: &ID2D1Factory, text: Text, hwnd: HWND, size: D2D_SIZE_U, dpi: f32) -> Result<Self> {
        // SAFETY: the window belongs to this thread; descriptors are initialized.
        unsafe {
            let target = factory.CreateHwndRenderTarget(
                &D2D1_RENDER_TARGET_PROPERTIES {
                    dpiX: dpi,
                    dpiY: dpi,
                    ..Default::default()
                },
                &D2D1_HWND_RENDER_TARGET_PROPERTIES {
                    hwnd,
                    pixelSize: size,
                    ..Default::default()
                },
            )?;
            let brush = target.CreateSolidColorBrush(&color(0), None)?;
            Ok(Self { target, brush, text })
        }
    }
    fn ink(&self, c: u32) -> &ID2D1SolidColorBrush {
        // SAFETY: the brush belongs to the current target.
        unsafe { self.brush.SetColor(&color(c)) };
        &self.brush
    }
    pub fn clear(&self, c: u32) {
        // SAFETY: between BeginDraw and EndDraw, as all drawing below.
        unsafe { self.target.Clear(Some(&color(c))) }
    }
    pub fn fill(&self, r: Rect, radius: f32, c: u32) {
        // SAFETY: see clear.
        unsafe {
            let shape = D2D1_ROUNDED_RECT {
                rect: r.d2d(),
                radiusX: radius,
                radiusY: radius,
            };
            self.target.FillRoundedRectangle(&shape, self.ink(c));
        }
    }
    /// Without rounding nor smoothing: for the many small squares of gauges and graphs.
    pub fn square(&self, r: Rect, c: u32) {
        // SAFETY: see clear.
        unsafe { self.target.FillRectangle(&r.d2d(), self.ink(c)) };
    }
    /// A row of small squares filled up to `share`.
    pub fn meter(&self, t: &Theme, x: f32, y: f32, w: f32, share: Option<f64>) {
        let count = ((w + 2.) / 10.).floor().max(1.) as usize;
        let step = (w + 2.) / count as f32;
        let share = share.unwrap_or(0.).clamp(0., 1.);
        // Anything at all fills one square.
        let filled = if share > 0. { ((share * count as f64).round() as usize).max(1) } else { 0 };
        for i in 0..count {
            let c = if i < filled {
                blend(t.pale, t.fill, i as f32 / (filled.max(2) - 1) as f32)
            } else {
                t.empty
            };
            self.fill(rect(x + i as f32 * step, y, step - 2., 8.), 1.5, c);
        }
    }
    /// Columns of dots, scaled on the largest value; None leaves a hole.
    pub fn dots(&self, t: &Theme, r: Rect, values: &[Option<f64>], full: f64) {
        self.line((r.x, r.y + r.h - 0.5), (r.x + r.w, r.y + r.h - 0.5), t.line, 1.);
        let rows = (r.h / DOT).floor().max(1.);
        let step = r.w / values.len().max(1) as f32;
        for (i, v) in values.iter().enumerate() {
            let Some(v) = v else { continue };
            let n = ((v / full.max(1e-9)) as f32 * rows).round().clamp(0., rows) as usize;
            for k in 0..n {
                let c = if k + 2 >= n { t.fill } else { t.pale };
                let dot = rect(r.x + i as f32 * step, r.y + r.h - (k + 1) as f32 * DOT - 1., (step - 1.6).min(DOT - 1.6), DOT - 1.6);
                self.square(dot, c);
            }
        }
    }
    /// A box whose title sits in its border, with a detail at the other end.
    pub fn panel(&self, t: &Theme, r: Rect, title: &str, detail: &str) {
        self.frame(r, 7., t.line, 1.);
        let w = self.width(title, 13.5, Face::Bold);
        self.square(rect(r.x + 9., r.y - 2., w + 12., 5.), t.back);
        self.label(title, rect(r.x + 15., r.y - 11., r.w - 30., 22.), 13.5, Face::Bold, t.accent, Align::Left);
        if !detail.is_empty() {
            let d = self.width(detail, 12., Face::Normal);
            self.square(rect(r.x + r.w - d - 21., r.y - 2., d + 12., 5.), t.back);
            self.label(detail, rect(r.x + r.w - d - 15., r.y - 11., d + 2., 22.), 12., Face::Normal, t.muted, Align::Left);
        }
    }
    pub fn frame(&self, r: Rect, radius: f32, c: u32, thickness: f32) {
        // SAFETY: see clear.
        unsafe {
            let shape = D2D1_ROUNDED_RECT {
                rect: r.inset(thickness / 2.).d2d(),
                radiusX: radius,
                radiusY: radius,
            };
            self.target
                .DrawRoundedRectangle(&shape, self.ink(c), thickness, None);
        }
    }
    pub fn line(&self, a: (f32, f32), b: (f32, f32), c: u32, thickness: f32) {
        // SAFETY: see clear.
        unsafe {
            self.target.DrawLine(
                D2D_POINT_2F { x: a.0, y: a.1 },
                D2D_POINT_2F { x: b.0, y: b.1 },
                self.ink(c),
                thickness,
                None,
            );
        }
    }
    pub fn clip(&self, r: Rect, draw: impl FnOnce()) {
        // SAFETY: the push and the pop are paired.
        unsafe {
            self.target
                .PushAxisAlignedClip(&r.d2d(), D2D1_ANTIALIAS_MODE_ALIASED);
            draw();
            self.target.PopAxisAlignedClip();
        }
    }
    pub fn draw(&self, layout: &IDWriteTextLayout, x: f32, y: f32, c: u32) {
        // SAFETY: see clear.
        unsafe {
            self.target.DrawTextLayout(
                D2D_POINT_2F { x, y },
                layout,
                self.ink(c),
                D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
            );
        }
    }
    /// One line, cut with an ellipsis, centred vertically. Returns the width of the text.
    pub fn label(&self, text: &str, r: Rect, size: f32, face: Face, c: u32, align: Align) -> f32 {
        let Some(layout) = self.line_layout(text, size, face, r.w) else {
            return 0.;
        };
        let (w, h) = measure(&layout);
        let x = match align {
            Align::Left => r.x,
            Align::Center => r.x + (r.w - w).max(0.) / 2.,
            Align::Right => r.x + (r.w - w).max(0.),
        };
        self.draw(&layout, x, r.y + (r.h - h) / 2., c);
        w.min(r.w)
    }
    fn line_layout(&self, text: &str, size: f32, face: Face, width: f32) -> Option<IDWriteTextLayout> {
        let key = (text.to_owned(), size.to_bits(), face, width.to_bits());
        if let Some(layout) = self.text.lines.borrow().get(&key) {
            return Some(layout.clone());
        }
        let units: Vec<u16> = text.encode_utf16().collect();
        let layout = self.text.layout(&units, size, face, width).ok()?;
        // SAFETY: the layout is alive; a failure only loses the ellipsis.
        unsafe {
            let _ = layout.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
            if face != Face::Icon
                && let Ok(format) = self.text.writer.CreateTextFormat(
                    w!("Segoe UI"),
                    None,
                    DWRITE_FONT_WEIGHT_NORMAL,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    size,
                    w!("fr-FR"),
                )
                && let Ok(sign) = self.text.writer.CreateEllipsisTrimmingSign(&format)
            {
                let trim = DWRITE_TRIMMING {
                    granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
                    ..Default::default()
                };
                let _ = layout.SetTrimming(&trim, &sign);
            }
        }
        let mut lines = self.text.lines.borrow_mut();
        if lines.len() >= 1000 {
            lines.clear();
        }
        lines.insert(key, layout.clone());
        Some(layout)
    }
    pub fn icon(&self, glyph: &str, r: Rect, size: f32, c: u32) {
        self.label(glyph, r, size, Face::Icon, c, Align::Center);
    }
    pub fn width(&self, text: &str, size: f32, face: Face) -> f32 {
        let units: Vec<u16> = text.encode_utf16().collect();
        self.text
            .layout(&units, size, face, 1e6)
            .map_or(0., |l| measure(&l).0)
    }
    /// Wrapped text; returns its height.
    #[allow(clippy::too_many_arguments)]
    pub fn paragraph(&self, text: &str, x: f32, y: f32, w: f32, size: f32, face: Face, c: u32) -> f32 {
        let units: Vec<u16> = text.encode_utf16().collect();
        let Ok(layout) = self.text.layout(&units, size, face, w) else {
            return 0.;
        };
        self.draw(&layout, x, y, c);
        measure(&layout).1
    }
}

#[derive(Clone, PartialEq)]
pub enum Kind {
    Plain,
    Thought,
    Code(String),
    /// One cell of a table: in the first row, in the first column.
    Cell(bool, bool),
}
pub struct Piece {
    key: u64,
    pub kind: Kind,
    pub text: Vec<u16>,
    pub layout: IDWriteTextLayout,
    /// Text origin and size, relative to the message.
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub bullet: Option<String>,
}
#[derive(Clone, Copy, PartialEq, Default)]
pub struct Stamp {
    content: usize,
    reasoning: usize,
    open: bool,
    width: f32,
    size: f32,
}
#[derive(Default)]
pub struct Item {
    stamp: Stamp,
    pub user: bool,
    pub pieces: Vec<Piece>,
    /// Without the footer.
    pub height: f32,
    pub top: f32,
    /// Position of the line that opens and closes the reasoning.
    pub thought_bar: Option<f32>,
}

struct Spec {
    text: String,
    runs: Vec<(u32, u32, Run)>,
    kind: Kind,
    size: f32,
    face: Face,
    indent: f32,
    gap: f32,
    bullet: Option<String>,
    /// Of a table, which has no text of its own.
    rows: Vec<Vec<Spec>>,
}
#[derive(Clone, Copy, Hash)]
enum Run {
    Bold,
    Italic,
    Code,
}
impl Spec {
    fn plain(text: &str, size: f32) -> Self {
        Self {
            text: text.replace("\r\n", "\n"),
            runs: Vec::new(),
            kind: Kind::Plain,
            size,
            face: Face::Normal,
            indent: 0.,
            gap: size * 0.6,
            bullet: None,
            rows: Vec::new(),
        }
    }
    fn inline(runs: &[Inline], size: f32) -> Self {
        let mut spec = Self::plain("", size);
        let mut units = 0;
        for run in runs {
            let (text, style) = match run {
                Inline::Text(s) => (*s, None),
                Inline::Bold(s) => (*s, Some(Run::Bold)),
                Inline::Italic(s) => (*s, Some(Run::Italic)),
                Inline::Code(s) => (*s, Some(Run::Code)),
            };
            let count = text.encode_utf16().count() as u32;
            if let Some(style) = style {
                spec.runs.push((units, count, style));
            }
            units += count;
            spec.text.push_str(text);
        }
        spec
    }
    fn code(text: &str, name: &str, size: f32) -> Self {
        Self {
            kind: Kind::Code(name.into()),
            face: Face::Mono,
            gap: size * 0.8,
            ..Self::plain(text.trim_end_matches('\n'), size * 0.93)
        }
    }
}
fn table(rows: &[&str], size: f32) -> Spec {
    let rule = |r: &str| r.contains('-') && r.chars().all(|c| matches!(c, '-' | ':' | '|' | ' '));
    let head = rows.get(1).is_some_and(|r| rule(r));
    let mut cells: Vec<Vec<Spec>> = rows
        .iter()
        .filter(|r| !rule(r))
        .enumerate()
        .map(|(i, r)| {
            let r = r.strip_prefix('|').unwrap_or(r);
            r.strip_suffix('|')
                .unwrap_or(r)
                .split('|')
                .enumerate()
                .map(|(k, c)| Spec {
                    kind: Kind::Cell(i == 0, k == 0),
                    face: if head && i == 0 { Face::Bold } else { Face::Normal },
                    ..Spec::inline(&markup::inline(c.trim()), size)
                })
                .collect()
        })
        .collect();
    let columns = cells.iter().map(Vec::len).max().unwrap_or(0);
    for (i, row) in cells.iter_mut().enumerate() {
        for k in row.len()..columns {
            row.push(Spec {
                kind: Kind::Cell(i == 0, k == 0),
                ..Spec::plain("", size)
            });
        }
    }
    Spec {
        rows: cells,
        gap: size,
        ..Spec::plain("", size)
    }
}
/// Widths of the columns: what the text needs when there is room, less for the widest ones otherwise.
fn columns(rows: &[Vec<Spec>], width: f32) -> Vec<f32> {
    let n = rows.first().map_or(0, Vec::len);
    if n == 0 {
        return Vec::new();
    }
    let room = (width - COLUMN_GAP * (n - 1) as f32).max(1.);
    // An estimate from the number of characters, so that nothing has to be laid out twice.
    let need: Vec<f32> = (0..n)
        .map(|k| {
            rows.iter()
                .map(|r| r[k].text.chars().count() as f32 * r[k].size * 0.6 + 4.)
                .fold(24., f32::max)
        })
        .collect();
    let total: f32 = need.iter().sum();
    if total <= room {
        let extra = (room - total) / n as f32;
        return need.iter().map(|w| w + extra).collect();
    }
    let fair = room / n as f32;
    let small: f32 = need.iter().filter(|w| **w <= fair).sum();
    let large: f32 = need.iter().filter(|w| **w > fair).sum();
    need.iter()
        .map(|w| if *w <= fair { *w } else { (room - small) * w / large })
        .collect()
}
const COLUMN_GAP: f32 = 24.;
/// Under a row of a table, on each side of its line.
pub const ROW_PAD: f32 = 7.;
fn specs(content: &str, size: f32) -> Vec<Spec> {
    markup::parse(content)
        .into_iter()
        .map(|block| match block {
            Block::Paragraph(runs) => Spec::inline(&runs, size),
            Block::Heading(level, runs) => Spec {
                face: Face::Bold,
                gap: size * 1.1,
                ..Spec::inline(&runs, size + (8. - 2. * f32::from(level)).max(1.))
            },
            Block::ListItem(runs) => Spec {
                indent: 20.,
                gap: size * 0.3,
                bullet: Some("•".into()),
                ..Spec::inline(&runs, size)
            },
            Block::Item(level, number, runs) => Spec {
                indent: 20. * (level + 1) as f32 + if number.len() > 1 { 8. } else { 0. },
                gap: size * 0.3,
                bullet: Some(if number.is_empty() {
                    "◦".into()
                } else {
                    format!("{number}.")
                }),
                ..Spec::inline(&runs, size)
            },
            Block::Table(rows) => table(&rows, size),
            Block::Code { language, text, .. } => Spec::code(text, language, size),
        })
        .collect()
}

pub const CODE_HEAD: f32 = 30.;
pub const PAD: f32 = 14.;

/// Lays a text out, unless `old` already holds the same one.
fn piece(text: &Text, spec: Spec, room: f32, old: Option<Piece>) -> Option<Piece> {
    let mut hash = DefaultHasher::new();
    (&spec.text, &spec.runs, spec.face, spec.size.to_bits(), room.to_bits()).hash(&mut hash);
    let key = hash.finish();
    if let Some(mut p) = old.filter(|p| p.key == key && p.kind == spec.kind) {
        // The height of a cell was the one of its row.
        p.h = measure(&p.layout).1;
        p.bullet = spec.bullet;
        return Some(p);
    }
    let units: Vec<u16> = spec.text.encode_utf16().collect();
    let layout = text.layout(&units, spec.size, spec.face, room).ok()?;
    for (start, length, run) in &spec.runs {
        let range = DWRITE_TEXT_RANGE {
            startPosition: *start,
            length: *length,
        };
        // SAFETY: ranges lie in the text; failures only lose the style.
        unsafe {
            let _ = match run {
                Run::Bold => layout.SetFontWeight(DWRITE_FONT_WEIGHT_SEMI_BOLD, range),
                Run::Italic => layout.SetFontStyle(DWRITE_FONT_STYLE_ITALIC, range),
                Run::Code => layout.SetFontFamilyName(text.mono, range),
            };
        }
    }
    if !matches!(spec.kind, Kind::Code(_)) {
        // SAFETY: plain setter; default spacing is kept on failure.
        unsafe {
            let _ = layout.SetLineSpacing(DWRITE_LINE_SPACING_METHOD_UNIFORM, spec.size * 1.55, spec.size * 1.17);
        }
    }
    let (w, h) = measure(&layout);
    Some(Piece {
        key,
        kind: spec.kind,
        text: units,
        layout,
        x: 0.,
        y: 0.,
        w,
        h,
        bullet: spec.bullet,
    })
}

impl Item {
    /// Lays the message out again if something changed. Pieces whose text did not change are kept, so a
    /// long answer costs only its last paragraph at each update.
    pub fn update(&mut self, text: &Text, message: &Message, open: bool, width: f32, size: f32) {
        let reasoning = message.reasoning.as_deref().unwrap_or("");
        let stamp = Stamp {
            content: message.content.len(),
            reasoning: reasoning.len(),
            open,
            width,
            size,
        };
        if stamp == self.stamp {
            return;
        }
        self.stamp = stamp;
        self.user = message.role == "user";
        let mut old = std::mem::take(&mut self.pieces).into_iter();
        let mut y = 0.;
        self.thought_bar = None;
        let mut list = Vec::new();
        if self.user {
            list.push(Spec::plain(message.content.trim_end(), size));
        } else {
            if !reasoning.trim().is_empty() {
                self.thought_bar = Some(0.);
                y = 28.;
                if open {
                    // By paragraph, for the same reason as above.
                    for part in reasoning.split('\n').filter(|p| !p.trim().is_empty()) {
                        list.push(Spec {
                            kind: Kind::Thought,
                            indent: 16.,
                            ..Spec::plain(part, size * 0.92)
                        });
                    }
                }
            }
            list.extend(specs(&message.content, size));
        }
        let mut first = true;
        for spec in list {
            let code = matches!(spec.kind, Kind::Code(_));
            let room = if self.user {
                width * 0.78 - 2. * PAD
            } else {
                width - spec.indent - if code { 2. * PAD } else { 0. }
            };
            if !first {
                y += spec.gap;
            }
            first = false;
            if !spec.rows.is_empty() {
                let widths = columns(&spec.rows, width);
                for row in spec.rows {
                    let start = self.pieces.len();
                    let (mut x, mut h) = (0., 0f32);
                    for (cell, w) in row.into_iter().zip(&widths) {
                        if let Some(mut p) = piece(text, cell, *w, old.next()) {
                            (p.x, p.y) = (x, y);
                            h = h.max(p.h);
                            self.pieces.push(p);
                        }
                        x += w + COLUMN_GAP;
                    }
                    // Every cell is as high as its row.
                    for p in &mut self.pieces[start..] {
                        p.h = h;
                    }
                    y += h + 2. * ROW_PAD;
                }
                y -= 2. * ROW_PAD;
                continue;
            }
            let indent = spec.indent;
            let Some(mut p) = piece(text, spec, room, old.next()) else {
                continue;
            };
            p.x = if code { PAD } else { indent };
            if code {
                y += CODE_HEAD;
            }
            p.y = y;
            y += p.h + if code { PAD } else { 0. };
            self.pieces.push(p);
        }
        if self.user {
            // The bubble is aligned on the right.
            for p in &mut self.pieces {
                p.x = width - PAD - p.w.min(width * 0.78 - 2. * PAD);
                p.y += 10.;
            }
            y += 20.;
        }
        self.height = y;
    }
}
impl Piece {
    /// Offset in UTF-16 units of the character boundary nearest to a point relative to the text origin.
    pub fn offset(&self, x: f32, y: f32) -> u32 {
        let (mut trailing, mut inside) = (BOOL(0), BOOL(0));
        let mut m = DWRITE_HIT_TEST_METRICS::default();
        // SAFETY: valid output storage.
        unsafe {
            let _ = self
                .layout
                .HitTestPoint(x, y, &mut trailing, &mut inside, &mut m);
        }
        m.textPosition + if trailing.as_bool() { m.length } else { 0 }
    }
    pub fn highlight(&self, g: &Gfx, x: f32, y: f32, start: u32, end: u32, c: u32) {
        if end <= start {
            return;
        }
        let mut count = 0;
        let mut m = vec![DWRITE_HIT_TEST_METRICS::default(); 64];
        // SAFETY: the slice length is passed by the wrapper; a short buffer is grown once.
        unsafe {
            if self
                .layout
                .HitTestTextRange(start, end - start, x, y, Some(&mut m), &mut count)
                .is_err()
                && count as usize > m.len()
            {
                m.resize(count as usize, Default::default());
                let _ = self
                    .layout
                    .HitTestTextRange(start, end - start, x, y, Some(&mut m), &mut count);
            }
        }
        for r in m.iter().take(count as usize) {
            g.fill(rect(r.left, r.top, r.width.max(3.), r.height), 0., c);
        }
    }
}
