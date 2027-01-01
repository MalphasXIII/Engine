//! The measures: the panel beside the discussion, and the Live page.
use super::*;

/// A line of a panel: a name, a value, and the share that a gauge shows under them.
struct Line {
    name: &'static str,
    value: String,
    gauge: Option<Option<f64>>,
    main: bool,
    /// The engine does not have this measure.
    missing: bool,
}
fn line(name: &'static str, value: Option<String>) -> Line {
    Line {
        name,
        value: value.unwrap_or_else(|| tr::NONE.into()),
        gauge: None,
        main: false,
        missing: false,
    }
}
impl Line {
    fn main(self) -> Self {
        Self { main: true, ..self }
    }
    fn gauge(self, share: Option<f64>) -> Self {
        Self {
            gauge: Some(share),
            ..self
        }
    }
    fn height(&self) -> f32 {
        if self.gauge.is_some() { 38. } else { 25. }
    }
    fn draw(&self, g: &Gfx, t: &Theme, x: f32, y: f32, w: f32) {
        let (size, face, ink) = if self.missing {
            (12.5, Face::Normal, t.muted)
        } else if self.main {
            (15., Face::Figure, t.accent)
        } else {
            (13., Face::Mono, t.text)
        };
        let value = g.width(&self.value, size, face);
        let name = rect(x, y, (w - value - 10.).max(1.), 20.);
        g.label(self.name, name, 13., Face::Normal, t.muted, Align::Left);
        g.label(&self.value, rect(x, y, w, 20.), size, face, ink, Align::Right);
        if let Some(share) = self.gauge {
            g.meter(t, x, y + 23., w, share);
        }
    }
}
/// The lines that several places show, from the smoothed measures.
struct Measures<'a>(HashMap<&'static str, f64>, &'a Ui);
impl Measures<'_> {
    /// A line about this measure: its value, a dash before the first one, or that the engine does not have it.
    fn line(&self, name: &'static str, key: &str, value: Option<String>) -> Line {
        let out = line(name, value);
        if self.1.lacks(key) {
            return Line { missing: true, value: tr::UNAVAILABLE.into(), ..out };
        }
        out
    }
    fn get(&self, key: &str) -> Option<f64> {
        self.0.get(key).copied()
    }
    fn share(&self, a: &str, b: &str) -> Option<f64> {
        let total = self.get(b).filter(|v| *v > 0.)?;
        Some(self.get(a)? / total)
    }
    fn percent(&self, name: &'static str, key: &str, scale: f64) -> Line {
        let v = self.get(key);
        self.line(name, key, v.map(|v| format!("{:.0} %", v * 100. / scale))).gauge(v.map(|v| v / scale))
    }
    fn memory(&self, name: &'static str, used: &str, total: &str) -> Line {
        let text = self
            .get(used)
            .zip(self.get(total))
            .map(|(a, b)| format!("{:.0} / {:.0} Go", a / GIB, b / GIB));
        self.line(name, used, text).gauge(self.share(used, total))
    }
    fn speed(&self, name: &'static str, key: &str) -> Line {
        self.line(name, key, self.get(key).map(|v| format!("{} tokens/s", rate(v))))
    }
    fn count(&self, name: &'static str, key: &str, unit: &str) -> Line {
        self.line(name, key, self.get(key).map(|v| format!("{}{unit}", thousands(v))))
    }
    fn first_word(&self) -> Line {
        self.line(tr::FIRST_WORD, "ttft_ms", self.get("ttft_ms").map(|v| format!("{} s", comma(v / 1000., 1))))
    }
    fn ssd(&self) -> Line {
        let v = self.get("ssd_read_bytes_per_s").map(|v| v / 1e9);
        // Full scale: about what the fastest disk of this machine reads.
        self.line(tr::SSD, "ssd_read_bytes_per_s", v.map(|v| format!("{} Go/s", comma(v, 1)))).gauge(v.map(|v| v / 2.5))
    }
}
/// What fills the height that the lines leave.
#[derive(Clone, Copy, PartialEq)]
enum Picture {
    None,
    Write,
    Read,
    Cycles,
}
struct Block {
    title: &'static str,
    above: Vec<Line>,
    picture: Picture,
    below: Vec<Line>,
}
impl Block {
    fn height(&self) -> f32 {
        let lines: f32 = self.above.iter().chain(&self.below).map(Line::height).sum();
        lines
            + 24.
            + match self.picture {
                Picture::None => 0.,
                Picture::Cycles => 130.,
                _ => 74.,
            }
    }
}

impl Ui {
    /// The last `span` in `count` columns, each the mean of what it covers.
    fn columns(&self, span: Duration, count: usize, value: impl Fn(&Sample) -> Option<f64>) -> Vec<Option<f64>> {
        let step = span.as_secs_f64() / count.max(1) as f64;
        // Columns start at fixed times, so that a graph moves by whole columns and does not flicker.
        let index = |at: Instant| ((at - self.born).as_secs_f64() / step) as i64;
        let last = index(Instant::now());
        let mut sums = vec![(0., 0u32); count];
        for sample in self.samples.iter().rev() {
            let back = last - index(sample.at);
            if back >= count as i64 {
                break;
            }
            if let Some(v) = value(sample)
                && back >= 0
            {
                let sum = &mut sums[count - 1 - back as usize];
                *sum = (sum.0 + v, sum.1 + 1);
            }
        }
        sums.iter()
            .map(|(sum, n)| (*n > 0).then(|| sum / f64::from(*n)))
            .collect()
    }
    fn graph(&self, g: &Gfx, t: &Theme, r: Rect, span: Duration, value: impl Fn(&Sample) -> Option<f64>) {
        // Not narrower than two readings, or empty columns would appear between them.
        let count = ((r.w / DOT) as usize).min((span.as_secs_f64() / 1.2) as usize);
        let values = self.columns(span, count, value);
        let full = values.iter().flatten().copied().fold(0., f64::max);
        g.dots(t, r, &values, full);
    }
    fn draw_cycles(&self, g: &Gfx, t: &Theme, r: Rect) {
        if self.cycles.is_empty() {
            let why = if self.follows.0 { tr::NOTHING_YET } else { tr::NO_CYCLES };
            g.paragraph(why, r.x, r.y + 6., r.w, 13., Face::Normal, t.muted);
            return;
        }
        let step = 11.;
        let count = (((r.w + 2.) / step) as usize).max(1);
        let shown = self.cycles.iter().skip(self.cycles.len().saturating_sub(count));
        let longest = shown.clone().map(|c| c.ms).fold(1e-9, f64::max);
        let rows = shown.clone().map(|c| c.rows.max(c.kept)).max().unwrap_or(1).clamp(1, 8);
        let base = r.y + r.h - rows as f32 * 9. - 6.;
        for (i, c) in shown.enumerate() {
            let x = r.x + i as f32 * step;
            let h = (c.ms / longest) as f32 * (base - r.y);
            g.square(rect(x, base - h, step - 2., h), t.fill);
            for k in 0..c.rows.max(c.kept).min(rows) {
                let ink = if k < c.kept { t.fill } else { t.empty };
                g.square(rect(x, base + 6. + k as f32 * 9., step - 2., 7.), ink);
            }
        }
    }
    fn draw_block(&self, g: &Gfx, t: &Theme, r: Rect, block: &Block) {
        g.panel(t, r, block.title, "");
        let (x, w) = (r.x + 15., r.w - 30.);
        let mut top = r.y + 15.;
        for l in &block.above {
            l.draw(g, t, x, top, w);
            top += l.height();
        }
        let mut bottom = r.y + r.h - 9. - block.below.iter().map(Line::height).sum::<f32>();
        let middle = rect(x, top + 6., w, bottom - top - 14.);
        let span = Duration::from_secs(self.span * 60);
        match block.picture {
            Picture::None => bottom = top,
            Picture::Write => self.graph(g, t, middle, span, |s| s.write),
            Picture::Read => self.graph(g, t, middle, span, |s| s.read),
            Picture::Cycles => self.draw_cycles(g, t, middle),
        }
        for l in &block.below {
            l.draw(g, t, x, bottom, w);
            bottom += l.height();
        }
    }
    fn timeline_height(&self) -> f32 {
        match self.timelines.back() {
            None => 62.,
            Some((_, t)) => 66. + t.parts.len() as f32 * 26. + t.steps.len() as f32 * 20.,
        }
    }
    /// Work and wait of each part of the machine during a cycle, and the steps on the same scale of time.
    fn draw_timeline(&self, g: &Gfx, t: &Theme, r: Rect) {
        let all: Vec<&Timeline> = self.timelines.iter().map(|x| &x.1).collect();
        let Some(mean) = Timeline::mean(&all) else {
            g.panel(t, r, tr::ONE_CYCLE, "");
            let why = if self.follows.1 { tr::NOTHING_YET } else { tr::NO_TIMELINE };
            g.paragraph(why, r.x + 15., r.y + 22., r.w - 30., 13., Face::Normal, t.muted);
            return;
        };
        let detail = if mean.example { tr::EXAMPLE } else { tr::TWO_SECONDS };
        g.panel(t, r, tr::ONE_CYCLE, detail);
        let (x, w) = (r.x + 15., r.w - 30.);
        let names = (w * 0.24).clamp(158., 165.);
        let (left, wide) = (x + names, (w - names - 78.).max(40.));
        let strip = |y: f32, h: f32, busy: &[f64]| {
            // Never narrower than three pixels: neighbours are then put together.
            let group = (busy.len() as f32 * 3. / wide).ceil().max(1.) as usize;
            let count = busy.len().div_ceil(group).max(1);
            let step = wide / count as f32;
            for (i, part) in busy.chunks(group).enumerate() {
                let share = part.iter().sum::<f64>() / part.len() as f64;
                // Whole pixels, so that all lines stay aligned and sharp.
                let (a, b) = ((left + i as f32 * step).round(), (left + (i + 1) as f32 * step).round());
                g.square(rect(a, y, b - a - 1., h), blend(t.empty, t.fill, share as f32));
            }
        };
        let name = |of: &Track| {
            let general = tr::TIMELINE.iter().find(|n| n.0 == of.id).map_or(of.id.as_str(), |n| n.1);
            of.name.clone().unwrap_or_else(|| general.into())
        };
        let mut y = r.y + 14.;
        // Legend on the left, name of the last column on the right.
        let mut at = left;
        for (word, ink) in [(tr::WORK, t.fill), (tr::WAIT, t.empty)] {
            g.square(rect(at, y + 5., 9., 9.), ink);
            at += 15. + g.label(word, rect(at + 15., y, 90., 18.), 12., Face::Normal, t.muted, Align::Left) + 16.;
        }
        g.label(tr::LOAD_SHARE, rect(x, y, w, 18.), 12., Face::Normal, t.muted, Align::Right);
        y += 22.;
        for part in &mean.parts {
            let used = g.label(&name(part), rect(x, y, names - 8., 20.), 13., Face::Normal, t.text, Align::Left);
            if part.computed && names - used > 62. {
                let note = rect(x + used + 7., y + 1., names - used - 12., 20.);
                g.label(tr::COMPUTED, note, 11.5, Face::Normal, t.muted, Align::Left);
            }
            if part.busy.is_empty() {
                g.label(tr::UNAVAILABLE, rect(left, y, wide.max(100.), 20.), 12.5, Face::Normal, t.muted, Align::Left);
                y += 26.;
                continue;
            }
            strip(y + 2., 16., &part.busy);
            let load = part.value.map_or(tr::NONE.into(), |v| format!("{:.0} %", v * 100.));
            g.label(&load, rect(x, y, w, 20.), 13., Face::Figure, t.accent, Align::Right);
            y += 26.;
        }
        // The scale of time, between the parts and the steps.
        g.label("0", rect(left, y - 3., 40., 18.), 11.5, Face::Mono, t.muted, Align::Left);
        let end = format!("{} ms", rate(mean.ms));
        g.label(&end, rect(left, y - 3., wide, 18.), 11.5, Face::Mono, t.muted, Align::Right);
        y += 19.;
        for step in &mean.steps {
            g.label(&name(step), rect(x, y, names - 8., 18.), 12.5, Face::Normal, t.muted, Align::Left);
            strip(y + 5., 8., &step.busy);
            let ms = step.value.map_or(tr::NONE.into(), |v| match v {
                v if v < 0.01 => "<0,01 ms".into(),
                v if v < 1. => format!("{} ms", comma(v, 2)),
                v => format!("{} ms", rate(v)),
            });
            g.label(&ms, rect(x, y, w, 18.), 12.5, Face::Mono, t.text, Align::Right);
            y += 20.;
        }
    }
    fn blocks(&self) -> [Block; 6] {
        let m = Measures(self.smooth.clone(), self);
        let n = self.cycles.len().min(100);
        let recent = || self.cycles.iter().rev().take(n);
        let mean = |sum: f64| (n > 0).then_some(sum / n as f64);
        let length = mean(recent().map(|c| c.ms).sum());
        let kept = mean(recent().map(|c| c.kept as f64).sum());
        let context = m.share("context_tokens", "context_max");
        let cycle = |name, value| {
            let out = line(name, value);
            if self.follows.0 {
                return out;
            }
            Line { missing: true, value: tr::UNAVAILABLE.into(), ..out }
        };
        [
            Block {
                title: tr::WRITE,
                above: vec![m.speed(tr::NOW, "decode_tps").main()],
                picture: Picture::Write,
                below: vec![m.speed(tr::AVERAGE, "average_tps")],
            },
            Block {
                title: tr::READ,
                above: vec![m.speed(tr::LAST_QUESTION, "prefill_tps").main()],
                picture: Picture::Read,
                below: vec![m.first_word()],
            },
            Block {
                title: tr::CYCLES,
                above: Vec::new(),
                picture: Picture::Cycles,
                below: vec![
                    cycle(tr::CYCLE_TIME, length.map(|v| format!("{v:.0} ms"))).main(),
                    cycle(tr::CYCLE_KEPT, kept.map(|v| comma(v, 1))),
                    m.percent(tr::DRAFT, "speculative_accept_rate", 1.),
                ],
            },
            Block {
                title: tr::LOAD_AND_MEMORY,
                above: vec![
                    m.memory(tr::CARD_MEMORY, "vram_used", "vram_total").main(),
                    m.memory(tr::RAM, "ram_used", "ram_total"),
                    m.percent(tr::CARD, "gpu_percent", 100.),
                    m.percent(tr::CPU, "cpu_percent", 100.),
                    m.ssd(),
                ],
                picture: Picture::None,
                below: Vec::new(),
            },
            Block {
                title: tr::CHAT,
                above: vec![
                    m.line(tr::CONTEXT, "context_max", context.map(|v| format!("{:.0} %", v * 100.))).main().gauge(context),
                    m.count(tr::LENGTH, "context_tokens", " tokens"),
                    m.count(tr::LIMIT_SHORT, "context_max", " tokens"),
                ],
                picture: Picture::None,
                below: Vec::new(),
            },
            Block {
                title: tr::EXPERTS,
                above: vec![
                    m.percent(tr::FOUND, "cache_hit_rate", 1.).main(),
                    m.count(tr::ON_CARD, "experts_vram", ""),
                    m.count(tr::IN_RAM, "experts_ram", ""),
                ],
                picture: Picture::None,
                below: Vec::new(),
            },
        ]
    }
    pub(super) fn draw_live(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        const GAP: f32 = 22.;
        let (x, w) = (at.side + 24., at.w - at.side - 48.);
        let room = at.h - FOOT - HEAD - 18.;
        let start = HEAD + 4. - self.page_scroll;
        let across = if w >= 620. { 2 } else { 1 };
        let wide = (w - GAP * (across - 1) as f32) / across as f32;
        let blocks = self.blocks();
        let rows: Vec<&[Block]> = blocks.chunks(across).collect();
        let heights: Vec<f32> = rows
            .iter()
            .map(|row| row.iter().map(Block::height).fold(0., f32::max))
            .collect();
        let total = heights.iter().sum::<f32>() + GAP * (rows.len() - 1) as f32;
        // The pictures share the height that is left.
        let grows = |row: &[Block]| row.iter().any(|b| b.picture != Picture::None);
        let extra = (room - total - self.timeline_height() - GAP).max(0.) / rows.iter().filter(|r| grows(r)).count().max(1) as f32;
        let mut y = start;
        let tall = self.timeline_height();
        self.draw_timeline(g, t, rect(x, y, w, tall));
        y += tall + GAP;
        for (row, h) in rows.iter().zip(heights) {
            let h = h + if grows(row) { extra.min(150.) } else { 0. };
            for (k, block) in row.iter().enumerate() {
                self.draw_block(g, t, rect(x + k as f32 * (wide + GAP), y, wide, h), block);
            }
            y += h + GAP;
        }
        self.limit_page(y - GAP + 18. - start, at);
    }
    pub(super) fn draw_panel(&mut self, g: &Gfx, t: &Theme, at: &Geometry) {
        let left = at.w - at.panel;
        g.fill(rect(left, TOP, at.panel, at.h - TOP), 0., t.back);
        g.line((left + 0.5, TOP), (left + 0.5, at.h), t.line, 1.);
        let (x, w) = (left + 16., at.panel - 32.);
        let m = Measures(self.smooth.clone(), self);
        let end = at.h - FOOT - 8.;

        let first = rect(x, TOP + 20., w, 168.);
        g.panel(t, first, tr::WRITE, tr::TWO_MINUTES);
        let speed = m.get("decode_tps").map_or(tr::NONE.into(), rate);
        let wide = g.label(&speed, rect(x + 14., first.y + 11., w, 46.), 38., Face::Figure, t.accent, Align::Left);
        let unit = rect(x + 24. + wide, first.y + 26., 100., 26.);
        g.label(tr::LAST_SPEED, unit, 13., Face::Normal, t.muted, Align::Left);
        let graph = rect(x + 14., first.y + 64., w - 28., 66.);
        self.graph(g, t, graph, Duration::from_secs(120), |s| s.write);
        m.first_word().draw(g, t, x + 14., first.y + 138., w - 28.);

        let draft = m.percent(tr::DRAFT, "speculative_accept_rate", 1.);
        let context = m.share("context_tokens", "context_max");
        let boxes = [
            (tr::ACTIVITY, tr::TEN_SECONDS, vec![
                m.percent(tr::CARD, "gpu_percent", 100.),
                m.percent(tr::CPU, "cpu_percent", 100.),
                m.ssd(),
            ]),
            (tr::MEMORY, "", vec![
                m.memory(tr::CARD_SHORT, "vram_used", "vram_total"),
                m.memory(tr::RAM, "ram_used", "ram_total"),
                m.count(tr::CHAT, "context_tokens", " tokens").gauge(context),
            ]),
            (tr::EXPERTS, "", vec![
                m.percent(tr::FOUND, "cache_hit_rate", 1.),
                m.percent(tr::SKIPPED, "skipped_weight", 1.),
                draft,
            ]),
        ];
        let mut y = first.y + first.h + 20.;
        for (title, detail, lines) in boxes {
            let h = lines.iter().map(Line::height).sum::<f32>() + 20.;
            // Nothing half drawn when the window is low: the Live page has it all.
            if y + h > end {
                break;
            }
            g.panel(t, rect(x, y, w, h), title, detail);
            let mut top = y + 14.;
            for l in &lines {
                l.draw(g, t, x + 14., top, w - 28.);
                top += l.height();
            }
            y += h + 20.;
        }
    }
}
