//! The loading screen: a bar for each piece of the model. Bars follow the bytes that the engine has read
//! and never run ahead of them; only the shaking and the lights are invented.
use super::*;

/// How long the finished screen stays.
const FAREWELL: Duration = Duration::from_millis(2600);
/// Colours of the lights that run along the edges.
const LIGHTS: [u32; 4] = [0x4fd8ff, 0xff5fa8, 0xffffff, 0xff9a3d];

struct Piece {
    name: String,
    done: f64,
    total: f64,
    /// Share drawn, that catches up with the real one.
    shown: f32,
    /// Position of the lights, in turns.
    turn: f32,
    loaded: Option<Instant>,
    /// Last time bytes arrived.
    moved: Option<Instant>,
}
impl Piece {
    fn advance(&mut self, dt: f32, now: Instant) {
        let real = if self.total > 0. { (self.done / self.total).clamp(0., 1.) as f32 } else { 0. };
        self.shown += (real - self.shown).max(0.) * (1. - (-dt * 9.).exp());
        if real >= 1. && self.shown > 0.985 {
            self.shown = 1.;
            self.loaded.get_or_insert(now);
        }
        // The lights go faster and faster.
        self.turn = (self.turn + dt * (0.2 + 2.6 * self.shown * self.shown)).fract();
    }
}
pub(super) struct Loading {
    model: String,
    pieces: Vec<Piece>,
    whole: Piece,
    frame: Instant,
    count: u32,
    ended: Option<Instant>,
    pub(super) hidden: bool,
    /// Bytes read lately, for the speed.
    recent: VecDeque<(Instant, f64)>,
}

/// Invented numbers between -1 and 1, the same for the same seed.
fn noise(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    (x & 0xffff) as f32 / 32767.5 - 1.
}
/// The point at a share of the way round a box.
fn around(r: Rect, share: f32) -> (f32, f32) {
    let mut d = share.rem_euclid(1.) * 2. * (r.w + r.h);
    if d < r.w {
        return (r.x + d, r.y);
    }
    d -= r.w;
    if d < r.h {
        return (r.x + r.w, r.y + d);
    }
    d -= r.h;
    if d < r.w {
        return (r.x + r.w - d, r.y + r.h);
    }
    (r.x, r.y + r.h - (d - r.w))
}

/// One bar. `strength` is the shaking at the very end, in pixels.
fn bar(g: &Gfx, t: &Theme, r: Rect, piece: &Piece, seed: u32, strength: f32, now: Instant) {
    let p = piece.shown;
    if let Some(at) = piece.loaded {
        // A flash that calms down into plain gold.
        let calm = ((now - at).as_secs_f32() / 0.55).min(1.);
        g.fill(r, 2., blend(0xffffff, t.fill, calm));
        if calm < 1. {
            let ring = r.inset(-1. - 7. * calm);
            g.frame(ring, 3., blend(t.fill, t.back, calm), 1.5);
        }
        return;
    }
    if p <= 0. {
        g.fill(r, 2., t.empty);
        return;
    }
    let shake = strength * p * p * p;
    let r = rect(r.x + noise(seed) * shake, r.y + noise(seed ^ 0x55aa) * shake, r.w, r.h);
    g.fill(r, 2., t.empty);
    let filled = r.w * p;
    // From pale to gold to nearly white at the tip.
    let parts = (filled / 9.).ceil().max(1.) as usize;
    for i in 0..parts {
        let (a, b) = (i as f32 / parts as f32, (i + 1) as f32 / parts as f32);
        let gold = blend(t.pale, t.fill, a);
        let ink = blend(gold, 0xffffff, ((a - 0.8) * 5.).max(0.) * p * 0.8);
        g.square(rect(r.x + a * filled, r.y, (b - a) * filled + 0.5, r.h), ink);
    }
    // Sparks thrown back by the tip.
    let tip = r.x + filled;
    for k in 0..(2. + 6. * p) as u32 {
        let s = seed.wrapping_add(k * 977);
        let back = (noise(s) + 1.) * (4. + 12. * p);
        let up = noise(s ^ 0x1234) * (r.h * 0.5 + 5. * p);
        let ink = LIGHTS[(k % 4) as usize];
        g.square(rect(tip - back, r.y + r.h / 2. + up, 1.6, 1.6), ink);
    }
    // Lights that run along the edges, each with a tail that fades.
    let edge = r.inset(-1.);
    let length = 2. * (edge.w + edge.h);
    let tail = (14. + 26. * p).min(length / 10.) as usize;
    for (k, ink) in LIGHTS.iter().enumerate() {
        for i in 0..tail {
            let (x, y) = around(edge, piece.turn + k as f32 / 4. - i as f32 * 2. / length);
            let faded = blend(*ink, t.back, i as f32 / tail as f32);
            g.square(rect(x - 1., y - 1., 2., 2.), faded);
        }
    }
}

impl Ui {
    pub(super) fn loading_shown(&self) -> bool {
        matches!(self.page, Page::Chat | Page::Models) && self.loading.as_ref().is_some_and(|l| !l.hidden)
    }
    /// Takes the progress out of a reading of the engine.
    pub(super) fn follow_loading(&mut self, raw: &Value) {
        let now = Instant::now();
        let before = self.loading_shown();
        let list = &raw["loading"]["items"];
        if let Some(items) = list.as_array().filter(|l| !l.is_empty()) {
            let id = raw["loading"]["model"].as_str().unwrap_or("");
            let same = self
                .loading
                .as_ref()
                .is_some_and(|l| l.ended.is_none() && l.model == id && l.pieces.len() == items.len().min(400));
            if !same {
                let hidden = self.loading.as_ref().is_some_and(|l| l.hidden && l.model == id);
                self.loading = Some(Loading {
                    model: id.into(),
                    pieces: Vec::new(),
                    whole: piece(String::new()),
                    frame: now,
                    count: 0,
                    ended: None,
                    hidden,
                    recent: VecDeque::new(),
                });
            }
            let Some(l) = &mut self.loading else { return };
            for (i, item) in items.iter().take(400).enumerate() {
                if i == l.pieces.len() {
                    let id = item["id"].as_str().unwrap_or("?");
                    let general = tr::PIECES.iter().find(|p| p.0 == id).map_or(id, |p| p.1);
                    let name = item["name"].as_str().unwrap_or(general);
                    let name = match item["n"].as_u64() {
                        Some(n) => format!("{name} {n}"),
                        None => name.into(),
                    };
                    l.pieces.push(piece(name));
                }
                l.pieces[i].total = item["total"].as_f64().unwrap_or(0.);
                let done = item["done"].as_f64().unwrap_or(0.);
                if done > l.pieces[i].done {
                    l.pieces[i].done = done;
                    l.pieces[i].moved = Some(now);
                }
            }
            l.whole.total = l.pieces.iter().map(|p| p.total).sum();
            l.whole.done = l.pieces.iter().map(|p| p.done.min(p.total)).sum();
            l.recent.push_back((now, l.whole.done));
            while l.recent.front().is_some_and(|r| now - r.0 > Duration::from_secs(2)) {
                l.recent.pop_front();
            }
        } else if let Some(l) = &mut self.loading {
            if matches!(raw["state"].as_str(), Some("idle" | "prefill" | "decode")) {
                // The engine answers: everything is there.
                if l.ended.is_none() {
                    l.ended = Some(now);
                    for p in l.pieces.iter_mut().chain([&mut l.whole]) {
                        p.total = p.total.max(1.);
                        p.done = p.total;
                    }
                }
                if l.hidden || l.ended.is_some_and(|e| now - e > FAREWELL) {
                    self.loading = None;
                }
            } else if raw["state"] == "error" {
                self.loading = None;
            }
        }
        if before != self.loading_shown() {
            self.layout();
        }
    }
    pub(super) fn draw_loading(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        let now = Instant::now();
        let Some(mut l) = self.loading.take() else { return };
        let dt = (now - l.frame).as_secs_f32().min(0.1);
        l.frame = now;
        l.count = l.count.wrapping_add(1);
        for p in l.pieces.iter_mut().chain([&mut l.whole]) {
            p.advance(dt, now);
        }
        let count = l.count;
        let full = rect(at.side + 28., TOP + 20., at.w - at.side - 56., at.h - TOP - FOOT - 36.);
        g.fill(rect(at.side, TOP, at.w - at.side, at.h - TOP - FOOT), 0., t.back);

        // The whole model.
        let over = l.whole.loaded.is_some();
        let known = self.models.iter().find(|m| m.id == l.model);
        let name = known.map_or(known_name(&l.model), |m| &m.name);
        g.label(name, rect(full.x, full.y, full.w * 0.6, 44.), 30., Face::Bold, t.text, Align::Left);
        let figure = if over {
            tr::LOADED_WORD.into()
        } else {
            // Never 100 before the end.
            format!("{:.0} %", (l.whole.shown * 100.).floor().min(99.))
        };
        let push = if over { 0. } else { 3. * l.whole.shown.powi(3) };
        let place = rect(full.x + noise(count) * push, full.y + noise(count ^ 77) * push, full.w, 44.);
        g.label(&figure, place, 36., Face::Figure, t.accent, Align::Right);
        let main = rect(full.x, full.y + 56., full.w, 24.);
        bar(g, t, main, &l.whole, count.wrapping_mul(31), 4.5, now);

        let speed = l.recent.front().zip(l.recent.back()).and_then(|(a, b)| {
            let time = (b.0 - a.0).as_secs_f64();
            (time > 0.4).then_some((b.1 - a.1) / time / 1e9)
        });
        let line = if over {
            tr::EVERYTHING_LOADED.into()
        } else {
            let busy = l
                .pieces
                .iter()
                .filter(|p| p.loaded.is_none() && p.moved.is_some_and(|m| now - m < Duration::from_millis(700)));
            busy.take(5).map(|p| p.name.as_str()).collect::<Vec<_>>().join(", ")
        };
        let mut sizes = format!("{:.1} / {:.1} Go", l.whole.done / GIB, l.whole.total / GIB).replace('.', ",");
        if let Some(v) = speed.filter(|_| !over) {
            sizes = format!("{sizes}   {} Go/s", comma(v, 1));
        }
        let under = rect(full.x, full.y + 90., full.w, 24.);
        let wide = g.label(&sizes, under, 13., Face::Mono, t.text, Align::Right);
        let left = rect(under.x, under.y, (under.w - wide - 20.).max(1.), under.h);
        g.label(&line, left, 14., Face::Normal, t.muted, Align::Left);

        // Every piece, in columns, all visible when the window allows it.
        let button = Self::fit(g, "", tr::HIDE_LOADING);
        let grid = rect(full.x, full.y + 130., full.w, (full.h - 130. - 44.).max(40.));
        let most = ((grid.w + 28.) / 250.).floor().max(1.) as usize;
        let n = l.pieces.len().max(1);
        let across = (1..=most)
            .find(|c| grid.h / n.div_ceil(*c) as f32 >= 21.)
            .unwrap_or(most);
        let down = n.div_ceil(across);
        let row = (grid.h / down as f32).clamp(15., 30.);
        let wide = (grid.w + 28.) / across as f32 - 28.;
        // When they do not fit, the piece being read stays in sight.
        let current = l.pieces.iter().position(|p| p.loaded.is_none()).unwrap_or(n - 1) % down;
        let hidden = (down as f32 * row - grid.h).max(0.);
        let shift = ((current as f32 + 0.5) * row - grid.h / 2.).clamp(0., hidden);
        let size = (row * 0.58).clamp(9.5, 13.);
        let names = (size * 8.6).min(wide * 0.45);
        let words = size * 4.4;
        // An engine that does not count its layers has a single piece, which the large bar already shows.
        let shown = if l.pieces.len() > 1 { &l.pieces[..] } else { &[] };
        g.clip(rect(at.side, grid.y - 6., at.w - at.side, grid.h + 12.), || {
            for (i, p) in shown.iter().enumerate() {
                let x = grid.x + (i / down) as f32 * (wide + 28.);
                let y = grid.y + (i % down) as f32 * row - shift;
                if y + row < grid.y - 6. || y > grid.y + grid.h + 6. {
                    continue;
                }
                let begun = p.shown > 0. || p.loaded.is_some();
                let ink = if begun { t.text } else { t.muted };
                g.label(&p.name, rect(x, y, names - 6., row), size, Face::Normal, ink, Align::Left);
                let h = (row * 0.42).clamp(5., 11.);
                let r = rect(x + names, y + (row - h) / 2., (wide - names - words - 10.).max(20.), h);
                bar(g, t, r, p, count.wrapping_mul(31).wrapping_add(i as u32 * 7919), 2.8, now);
                let end = rect(x, y, wide, row);
                if let Some(since) = p.loaded {
                    let calm = ((now - since).as_secs_f32() / 0.7).min(1.);
                    g.label(tr::LOADED_WORD, end, size, Face::Bold, blend(t.text, t.accent, calm), Align::Right);
                } else if begun {
                    let share = format!("{:.0} %", (p.shown * 100.).floor().min(99.));
                    g.label(&share, end, size, Face::Mono, t.text, Align::Right);
                }
            }
        });
        let r = rect(full.x + full.w - button, full.y + full.h - 30., button, 32.);
        self.button(g, t, r, "", tr::HIDE_LOADING, false, Act::HideLoading);
        self.loading = Some(l);
        // SAFETY: the window is owned by this thread; the timer asks for the next frame.
        unsafe {
            SetTimer(self.hwnd, 1, FRAME.as_millis() as u32, None);
        }
    }
}
fn piece(name: String) -> Piece {
    Piece {
        name,
        done: 0.,
        total: 0.,
        shown: 0.,
        turn: 0.,
        loaded: None,
        moved: None,
    }
}
