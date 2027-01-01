#[path = "../../ui/src/client.rs"]
pub mod client;
#[path = "../../common/digest.rs"]
mod digest;

use client::{Client, Endpoint};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader};
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Deserialize)]
pub struct Suite {
    pub version: u32,
    pub name: String,
    pub warmup: usize,
    pub repeat: usize,
    pub cases: Vec<Case>,
}
#[derive(Deserialize)]
pub struct Case {
    pub id: String,
    pub kind: String,
    pub prompt: Option<String>,
    pub prompt_fill: Option<Fill>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub seed: Option<u64>,
    pub reasoning_effort: Option<Value>,
    pub check: Option<Check>,
}
#[derive(Deserialize)]
pub struct Fill {
    pub words: usize,
    pub seed: u64,
    pub question: String,
}
#[derive(Deserialize)]
#[serde(tag = "type", content = "expected", rename_all = "snake_case")]
pub enum Check {
    Number(f64),
    Exact(String),
    ContainsAll(Vec<String>),
    Choice(String),
}
fn normalized(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}
impl Check {
    pub fn passes(&self, answer: &str) -> bool {
        let text = normalized(answer);
        match self {
            Self::Number(expected) => text
                .split(|c: char| !c.is_ascii_digit() && !matches!(c, '-' | '+' | '.' | ','))
                .filter_map(|s| {
                    s.trim_end_matches(['.', ','])
                        .replace(',', ".")
                        .parse::<f64>()
                        .ok()
                })
                .next_back()
                .is_some_and(|x| (x - expected).abs() <= 1e-9 * expected.abs().max(1.)),
            Self::Exact(expected) => text == normalized(expected),
            Self::ContainsAll(words) => words.iter().all(|word| text.contains(&normalized(word))),
            Self::Choice(expected) => {
                let mut letters = text
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .filter(|s| matches!(*s, "a" | "b" | "c" | "d"));
                match (letters.next(), letters.next()) {
                    (Some(letter), None) => letter.eq_ignore_ascii_case(expected),
                    _ => false,
                }
            }
        }
    }
}
impl Case {
    fn prompt(&self) -> io::Result<String> {
        match (&self.prompt, &self.prompt_fill) {
            (Some(text), None) => Ok(text.clone()),
            (None, Some(fill)) if fill.words <= 1_000_000 => {
                let words = [
                    "route", "atelier", "papier", "source", "manteau", "pierre", "arbre", "page",
                    "lampe", "vitre",
                ];
                let mut seed = fill.seed;
                let mut text = String::new();
                for _ in 0..fill.words {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    text.push_str(words[((seed >> 32) % words.len() as u64) as usize]);
                    text.push(' ');
                }
                text.push_str("\n\n");
                text.push_str(&fill.question);
                Ok(text)
            }
            _ => Err(io::Error::other(
                "Chaque cas doit définir une seule question",
            )),
        }
    }
}
fn quantile(mut data: Vec<f64>, q: f64) -> Option<f64> {
    if data.is_empty() {
        return None;
    }
    data.sort_by(f64::total_cmp);
    let at = q * (data.len() - 1) as f64;
    let left = at.floor() as usize;
    let right = at.ceil() as usize;
    Some(data[left] + (data[right] - data[left]) * at.fract())
}
fn summary(data: Vec<f64>) -> Value {
    let median = quantile(data.clone(), 0.5);
    json!({"median":median,"min":quantile(data.clone(),0.),"max":quantile(data.clone(),1.),
        "mad":median.and_then(|m| quantile(data.iter().map(|n|(n-m).abs()).collect(),0.5))})
}
#[derive(Default)]
pub struct Timing {
    first: Option<f64>,
    last: Option<f64>,
    gaps: Vec<f64>,
}
impl Timing {
    pub fn arrival(&mut self, elapsed_ms: f64) {
        self.first.get_or_insert(elapsed_ms);
        if let Some(last) = self.last.replace(elapsed_ms) {
            self.gaps.push(elapsed_ms - last);
        }
    }
    pub fn rate(&self, tokens: Option<u64>) -> Option<f64> {
        let span = self.last? - self.first?;
        let n = tokens?;
        (n > 1 && span > 0.).then(|| (n - 1) as f64 * 1000. / span)
    }
}
fn run_case(client: &Client, request: &Value, check: Option<&Check>) -> io::Result<Value> {
    let start = Instant::now();
    let body = client.request("/v1/chat/completions", Some(request), |_| Ok(()))?;
    if body.status != 200 {
        return Err(io::Error::other(format!("HTTP {}", body.status)));
    }
    let mut body = BufReader::new(body);
    let (mut text, mut event) = (String::new(), String::new());
    let mut timing = Timing::default();
    let mut usage = Value::Null;
    let mut reason = Value::Null;
    loop {
        let mut line = Vec::new();
        if (&mut body).take(1 << 20).read_until(b'\n', &mut line)? == 0 {
            return Err(io::Error::other("Flux interrompu avant [DONE]"));
        }
        if line.len() >= 1 << 20 || !line.ends_with(b"\n") {
            return Err(io::Error::other("Ligne SSE invalide"));
        }
        let line = std::str::from_utf8(&line)
            .map_err(io::Error::other)?
            .trim_end_matches(['\r', '\n']);
        if let Some(value) = line.strip_prefix("data:") {
            if !event.is_empty() {
                event.push('\n');
            }
            event.push_str(value.strip_prefix(' ').unwrap_or(value));
            if event.len() > 1 << 20 {
                return Err(io::Error::other("Événement SSE trop grand"));
            }
        }
        if !line.is_empty() || event.is_empty() {
            continue;
        }
        if event == "[DONE]" {
            break;
        }
        let value: Value = serde_json::from_str(&event)?;
        event.clear();
        if value.get("error").is_some() {
            return Err(io::Error::other("Erreur de génération SSE"));
        }
        if let Some(u) = value.get("usage").filter(|u| u.is_object()) {
            usage = u.clone();
        }
        let choice = &value["choices"][0];
        if choice["finish_reason"].is_string() {
            reason = choice["finish_reason"].clone();
        }
        let delta = &choice["delta"];
        let content = delta["content"].as_str().unwrap_or_default();
        let thinking = delta["reasoning_content"].as_str().unwrap_or_default();
        if !content.is_empty() || !thinking.is_empty() {
            timing.arrival(start.elapsed().as_secs_f64() * 1000.);
        }
        if text.len() + content.len() > 16 << 20 {
            return Err(io::Error::other("Réponse trop longue"));
        }
        text.push_str(content);
    }
    let elapsed = start.elapsed().as_secs_f64() * 1000.;
    let tokens = usage["completion_tokens"].as_u64();
    let rate = timing.rate(tokens);
    Ok(
        json!({"ok":true,"error":null,"ttft_ms":timing.first,"total_ms":elapsed,
        "prompt_tokens":usage["prompt_tokens"],"completion_tokens":tokens,"client_decode_tps":rate,
        "gap_p50_ms":quantile(timing.gaps.clone(),0.5),"gap_p99_ms":quantile(timing.gaps,0.99),
        "finish_reason":reason,"output_sha256":digest::sha256(text.as_bytes())?,"output":text,
        "passed":check.map(|c|c.passes(&text))}),
    )
}
use std::io::Read;

pub struct RunOptions<'a> {
    pub suite: &'a Path,
    pub out: &'a Path,
    pub url: &'a str,
    pub mode: &'a str,
    pub repeat: Option<usize>,
    pub label: &'a str,
}
pub fn run(options: RunOptions<'_>) -> io::Result<bool> {
    let raw = std::fs::read(options.suite)?;
    let suite: Suite = serde_json::from_slice(&raw)?;
    let repeat = options.repeat.unwrap_or(suite.repeat);
    let ids: std::collections::BTreeSet<_> = suite.cases.iter().map(|c| &c.id).collect();
    if suite.version != 1
        || repeat == 0
        || repeat > 10000
        || suite.warmup > 10000
        || suite.cases.is_empty()
        || ids.len() != suite.cases.len()
        || !matches!(options.mode, "exact" | "performance" | "approx")
    {
        return Err(io::Error::other("Suite ou paramètres invalides"));
    }
    let client = Arc::new(Client::new(
        Endpoint::parse(options.url)?,
        std::env::var("ENG_API_KEY").ok(),
    )?);
    let model = client.get("/v1/models")?["data"][0]["id"]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| io::Error::other("Identifiant de modèle absent"))?;
    std::fs::create_dir_all(options.out)?;
    let mut report = json!({"version":1,"label":options.label,"suite":suite.name,"suite_sha256":digest::sha256(&raw[..])?,
        "started":SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs(),
        "model":model,"mode":options.mode,"machine":{"cpu":std::env::var("PROCESSOR_IDENTIFIER").ok(),
        "logical_processors":std::thread::available_parallelism().ok().map(|n|n.get()),"ram_bytes":null,"windows":null,"gpus":null},"cases":[]});
    let mut success = true;
    for case in suite.cases {
        let prompt = case.prompt()?;
        let mut request = json!({"model":model,"messages":[{"role":"user","content":prompt}],
            "stream":true,"stream_options":{"include_usage":true},"temperature":case.temperature,
            "max_completion_tokens":case.max_tokens,"x_mode":options.mode,
            "reasoning_effort":case.reasoning_effort.unwrap_or(json!("none"))});
        if let Some(seed) = case.seed {
            request["seed"] = json!(seed);
        }
        let mut runs = Vec::new();
        for index in 0..suite.warmup + repeat {
            let latest = Mutex::new(None);
            let (done, stop) = mpsc::channel();
            let result = std::thread::scope(|scope| {
                let sample = &latest;
                let poll_client = &client;
                scope.spawn(move || {
                    loop {
                        if let Ok(metrics) = poll_client.get("/metrics") {
                            *sample.lock().unwrap() = Some(metrics);
                        }
                        if !matches!(
                            stop.recv_timeout(Duration::from_millis(500)),
                            Err(mpsc::RecvTimeoutError::Timeout)
                        ) {
                            break;
                        }
                    }
                });
                let result = run_case(&client, &request, case.check.as_ref());
                let _ = done.send(());
                result
            });
            let mut result = result.unwrap_or_else(|e| {
                success = false;
                json!({"ok":false,"error":e.to_string(),"ttft_ms":null,"total_ms":null,"prompt_tokens":null,
                    "completion_tokens":null,"client_decode_tps":null,"gap_p50_ms":null,"gap_p99_ms":null,
                    "finish_reason":null,"output_sha256":null,"output":null,"passed":null})
            });
            result["warmup"] = json!(index < suite.warmup);
            result["metrics"] = json!(latest.into_inner().unwrap());
            result["server_decode_tps"] = result["metrics"]["decode_tps"].clone();
            runs.push(result);
        }
        let measured = &runs[suite.warmup..];
        let field = |key| {
            measured
                .iter()
                .filter_map(|r| r[key].as_f64())
                .collect::<Vec<_>>()
        };
        let mut outputs = measured.iter().filter_map(|r| r["output"].as_str());
        let deterministic = if case.temperature == 0. {
            outputs
                .next()
                .map(|first| outputs.all(|text| text == first))
        } else {
            None
        };
        let measured_failed = measured.iter().filter(|r| r["ok"] != true).count();
        let decode = summary(field("client_decode_tps"));
        let ttft = summary(field("ttft_ms"));
        let passed = case
            .check
            .as_ref()
            .map(|_| measured.iter().filter(|r| r["passed"] == true).count());
        let row = json!({"id":case.id,"kind":case.kind,"runs":runs,"summary":{"runs":repeat,
            "failed":measured_failed,"decode_tps":decode,
            "ttft_ms":ttft,"deterministic":deterministic,"passed":passed}});
        report["cases"].as_array_mut().unwrap().push(row);
        let tmp = options.out.join("report.json.tmp");
        let file = std::fs::File::create(&tmp)?;
        serde_json::to_writer_pretty(&file, &report)?;
        file.sync_all()?;
        std::fs::rename(tmp, options.out.join("report.json"))?;
    }
    Ok(success)
}

fn shown(value: &Value) -> String {
    value
        .as_f64()
        .map_or_else(|| "non mesuré".into(), |x| format!("{x:.2}"))
}
fn safe(value: &Value) -> String {
    value
        .as_str()
        .unwrap_or("non mesuré")
        .replace('|', "\\|")
        .replace(['\r', '\n'], " ")
}
pub fn markdown(reports: &[Value]) -> String {
    use std::fmt::Write;
    let mut out = String::from("# Banc de mesure Kroll Engine\n\n");
    let mut modes = Vec::new();
    for report in reports {
        let mode = safe(&report["mode"]);
        let _ = writeln!(
            out,
            "## {mode} · {}\n\nSuite {} · modèle {} · étiquette {}\n\nMachine `{}`\n\n| Cas | Débit médian | Premier texte (ms) | Échecs | Réponses justes |\n|---|---:|---:|---:|---:|",
            safe(&report["label"]),
            safe(&report["suite"]),
            safe(&report["model"]),
            safe(&report["label"]),
            report["machine"]
        );
        for case in report["cases"].as_array().into_iter().flatten() {
            let s = &case["summary"];
            let tps = &s["decode_tps"]["median"];
            if tps.as_f64().is_some_and(|n| n >= 50.) && !modes.contains(&mode) {
                modes.push(mode.clone());
            }
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} |",
                safe(&case["id"]),
                shown(tps),
                shown(&s["ttft_ms"]["median"]),
                s["failed"],
                shown(&s["passed"])
            );
        }
        out.push('\n');
    }
    if modes.is_empty() {
        out.push_str("Débit de 50 tokens/s : non mesuré dans les rapports fournis.\n");
    } else {
        let _ = writeln!(
            out,
            "Débit médian d’au moins 50 tokens/s mesuré en mode {}.",
            modes.join(", ")
        );
    }
    out.push_str("\nLa spéculation peut livrer plusieurs tokens dans le même événement. La suite de qualité mesure les écarts entre modes sur les questions fournies.\n");
    out
}
pub fn compare(a: &Value, b: &Value, threshold: Option<f64>) -> io::Result<(String, bool)> {
    use std::fmt::Write;
    if !a["suite_sha256"].is_string() || a["suite_sha256"] != b["suite_sha256"] {
        return Err(io::Error::other(
            "Les rapports doivent porter sur la même suite",
        ));
    }
    let mut out = String::new();
    let mut accepted = true;
    for x in a["cases"].as_array().into_iter().flatten() {
        let Some(y) = b["cases"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|c| c["id"] == x["id"])
        else {
            continue;
        };
        let xrate = &x["summary"]["decode_tps"];
        let yrate = &y["summary"]["decode_tps"];
        let id = safe(&x["id"]);
        if let (Some(left), Some(right), Some(xmad), Some(ymad)) = (
            xrate["median"].as_f64(),
            yrate["median"].as_f64(),
            xrate["mad"].as_f64(),
            yrate["mad"].as_f64(),
        ) {
            let real = (right - left).abs() > 2. * (xmad + ymad);
            let percent = if left > 0. {
                (right / left - 1.) * 100.
            } else {
                0.
            };
            accepted &= !(real && threshold.is_some_and(|limit| percent < -limit));
            let _ = writeln!(
                out,
                "{id}  {percent:+.2} %  {}",
                if real {
                    "écart au-delà du bruit"
                } else {
                    "dans le bruit"
                }
            );
        } else {
            let _ = writeln!(out, "{id}  débit non mesuré");
        }
        if x["kind"] == "quality" {
            let first = |case: &Value| {
                case["runs"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find(|r| r["warmup"] == false && r["ok"] == true)
                    .and_then(|r| r["output"].as_str())
                    .unwrap_or_default()
                    .to_owned()
            };
            let left = first(x);
            let right = first(y);
            let common = left
                .chars()
                .zip(right.chars())
                .take_while(|(a, b)| a == b)
                .count();
            let _ = writeln!(
                out,
                "  justes {} → {}, texte modifié {}, préfixe commun {common}",
                x["summary"]["passed"],
                y["summary"]["passed"],
                left != right
            );
        }
    }
    Ok((out, accepted))
}
