use serde_json::json;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static BUSY: AtomicBool = AtomicBool::new(false);
static MODEL: AtomicUsize = AtomicUsize::new(0);
/// Until when the model asked for is loading, in milliseconds.
static LOADING: AtomicU64 = AtomicU64::new(0);
const LOAD_MS: u64 = 14000;
const MODELS: [&str; 2] = ["mock-NemoChonk", "mock-DeepSeek"];

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}
/// Invented measures that move, between 0 and 1.
fn noise(n: u64) -> f64 {
    ((n as f64 * 12.9898).sin() * 43758.5453).fract().abs()
}
/// Invented progress: pieces read four at a time, by blocks of 16 MB.
fn progress(left: u64) -> serde_json::Value {
    let layers = [40u64, 43][MODEL.load(Ordering::Relaxed)];
    let size = |i: u64| 1_150_000_000 + (noise(i) * 200e6) as u64;
    let mut pieces: Vec<(&str, Option<u64>, u64)> = vec![("tokenizer", None, 9_000_000), ("embeddings", None, 700_000_000)];
    pieces.extend((0..layers).map(|i| ("layer", Some(i), size(i))));
    pieces.extend([("output", None, 700_000_000), ("draft", None, 1_900_000_000), ("warmup", None, 100_000_000)]);
    let share = 1. - left as f64 / LOAD_MS as f64;
    let n = pieces.len() as f64;
    let items: Vec<_> = pieces
        .iter()
        .enumerate()
        .map(|(i, (id, layer, total))| {
            // Layers in two passes, as the engine does: shared matrices and half of the experts, then the rest.
            let step = share * 2. * (n + 4.);
            let first = ((step - i as f64) / 4.).clamp(0., 1.);
            let second = ((step - n - 4. - i as f64) / 4.).clamp(0., 1.);
            let part = if layer.is_some() { 0.55 * first + 0.45 * second } else { first };
            let done = if part < 1. { ((part * *total as f64) as u64) >> 24 << 24 } else { *total };
            let mut item = json!({"id":id,"done":done,"total":total});
            if *id == "draft" {
                item["name"] = json!("DFlash 2");
            }
            if let Some(k) = layer {
                item["n"] = json!(k);
            }
            item
        })
        .collect();
    json!({"model":MODELS[MODEL.load(Ordering::Relaxed)],"items":items})
}
/// An invented cycle, only to see the drawing.
fn timeline(seed: u64) -> serde_json::Value {
    const N: usize = 120;
    let wobble = 0.9 + 0.2 * noise(seed);
    // Work between two slices, repeated for each of the layers when there is a period.
    let line = |from: usize, to: usize, period: usize, on: f64, level: f64| -> Vec<f64> {
        (0..N)
            .map(|i| {
                let inside = i >= from && i < to && ((i - from) % period) as f64 <= on * period as f64;
                if inside { (level * wobble).min(1.) } else { 0. }
            })
            .collect()
    };
    let part = |id: &str, load: f64, computed: bool, busy: Vec<f64>| json!({"id":id,"load":load * wobble,"computed":computed,"busy":busy});
    let step = |id: &str, ms: f64, busy: Vec<f64>| json!({"id":id,"ms":ms * wobble,"busy":busy});
    json!({"example":true,"ms":60. * wobble,"cycles":8,
        "tracks":[
            part("cpu", 0.35, false, line(22, 112, 6, 0.4, 0.9)),
            part("gpu", 0.7, false, line(0, 114, 6, 0.6, 1.)),
            part("vram", 0.5, true, line(0, 114, 6, 0.6, 0.7)),
            part("ram", 0.3, true, line(22, 112, 6, 0.4, 0.6)),
            part("pcie_down", 0.2, true, line(24, 112, 12, 0.2, 0.8)),
        ],
        "steps":[
            step("draft", 9., line(0, 18, 1, 1., 1.)),
            step("prune", 0.4, line(18, 20, 1, 1., 0.5)),
            step("verify", 46., line(20, 113, 1, 1., 1.)),
            step("choose", 2.1, line(20, 113, 6, 0.1, 0.5)),
            step("experts_gpu", 24., line(21, 113, 6, 0.5, 1.)),
            step("experts_cpu", 17., line(22, 112, 6, 0.4, 0.9)),
            step("copies", 3.2, line(24, 112, 12, 0.2, 0.8)),
            step("pick", 0.6, line(113, 116, 1, 1., 0.4)),
            step("text", 0.004, line(117, 118, 1, 1., 0.1)),
        ]})
}
fn metrics(watched: bool) -> serde_json::Value {
    let ms = now();
    let busy = BUSY.load(Ordering::Relaxed);
    let loading = ms < LOADING.load(Ordering::Relaxed);
    // One invented cycle every 100 ms while an answer is written.
    static CYCLES: AtomicU64 = AtomicU64::new(0);
    static LAST: AtomicU64 = AtomicU64::new(0);
    let last = LAST.swap(ms, Ordering::Relaxed);
    let added = if busy { ((ms - last.min(ms)) / 100).min(20) } else { 0 };
    let end = CYCLES.fetch_add(added, Ordering::Relaxed) + added;
    let cycles: Vec<_> = (end.saturating_sub(63).max(1)..=end)
        .map(|n| {
            let rows = 1 + (noise(n) * 5.) as u64;
            let kept = 1 + (noise(n + 7) * rows as f64) as u64;
            json!({"n":n,"ms":80. + 30. * noise(n + 3),"rows":rows,"kept":kept})
        })
        .collect();
    let mut all = json!({"state":if loading { "loading" } else if busy { "decode" } else { "idle" },"mode":"approx","ttft_ms":912.3,
        "prefill_tps":140.2,"decode_tps":26. + 9. * noise(ms / 500),"average_tps":29.4,"vram_used":15955234816u64,
        "vram_total":17138896896u64,"ram_used":55601295360u64,"ram_total":68433977344u64,"ssd_read_bytes_per_s":412345678.9,
        "experts_vram":1390,"experts_ram":7029,"experts_loaded_from_ssd":13798,"cache_hit_rate":0.8889,"skipped_weight":0.0783,
        "speculative_accept_rate":0.62,"cpu_percent":46.09090909,"gpu_percent":if busy { 88.3 } else { 4.1 },
        "context_tokens":1843,"context_max":131072,"loading":loading.then(|| progress(LOADING.load(Ordering::Relaxed).saturating_sub(ms))),"cycles":cycles,"timeline":watched.then(|| timeline(ms / 500))});
    // The two engines do not have the same measures: the second one lacks these.
    if MODEL.load(Ordering::Relaxed) == 1
        && let Some(all) = all.as_object_mut()
    {
        for key in ["cycles", "timeline", "speculative_accept_rate", "skipped_weight"] {
            all.remove(key);
        }
    }
    all
}

fn handle(mut stream: TcpStream) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut first = String::new();
    reader.by_ref().take(8192).read_line(&mut first)?;
    let path = first.split_whitespace().nth(1).unwrap_or_default();
    let mut length: usize = 0;
    for _ in 0..64 {
        let mut line = String::new();
        reader.by_ref().take(8192).read_line(&mut line)?;
        if line == "\r\n" || line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().unwrap_or(0);
        }
    }
    if length > 1 << 20 {
        return Ok(());
    }
    let mut data = vec![0; length];
    reader.read_exact(&mut data)?;
    if path == "/v1/chat/completions" {
        stream.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
        )?;
        let req: serde_json::Value = serde_json::from_slice(&data)?;
        let long = req["messages"]
            .as_array()
            .and_then(|v| v.last())
            .is_some_and(|m| m["content"] == "/long");
        if !long {
            let thought = "On me demande un exemple. Je vais montrer une liste, un tableau et du code.\n\nIl faut rester court, et vérifier le résultat avant de répondre.";
            let answer = "## Réponse de démonstration\n\nÉté 🌞, avec du **gras**, de l'*italique* et du `code en ligne`. Ce paragraphe est assez long pour passer à la ligne plusieurs fois, afin de vérifier la largeur de la colonne et l'interligne.\n\n1. Premier point\n2. Deuxième point, plus long, qui doit rester aligné sur le texte quand il passe à la ligne parce que la colonne est trop étroite pour lui\n   - un détail\n- une puce\n\n| | Lunette | Télescope |\n|---|---|---|\n| Capte la lumière avec | une lentille | un miroir |\n| Défaut des couleurs | oui, sauf avec plusieurs lentilles bien choisies | **aucun** |\n| Idéal pour | la Lune et les planètes | les objets pâles du ciel profond |\n\n```python\ndef est_premier(n):\n    if n < 2:\n        return False\n    return all(n % d for d in range(2, int(n ** 0.5) + 1))\n```\n\nVoilà.\n";
            BUSY.store(true, Ordering::Relaxed);
            let result = (|| -> io::Result<()> {
                for (field, text) in [("reasoning_content", thought), ("content", answer)] {
                    for word in text.split_inclusive(' ') {
                        write!(stream, "data: {}\n\n", json!({"choices":[{"delta":{(field):word}}]}))?;
                        std::thread::sleep(Duration::from_millis(80));
                    }
                }
                stream.write_all(b"data: [DONE]\n\n")
            })();
            BUSY.store(false, Ordering::Relaxed);
            return result;
        }
        let repeats = if long { 20000 } else { 1 };
        for (field, text) in [
            ("reasoning_content", "Démonstration locale."),
            (
                "content",
                "## Réponse factice\n\nÉté 🌞\n- **Gras** et *italique*\n\n```text\nabc\n```\n",
            ),
        ] {
            for _ in 0..if field == "content" { repeats } else { 1 } {
                let event = format!(
                    "data: {}\n\n",
                    json!({"choices":[{"delta":{(field):text}}]})
                );
                for piece in event.as_bytes().chunks(11) {
                    stream.write_all(piece)?;
                }
                if !long {
                    std::thread::sleep(Duration::from_millis(250));
                }
            }
        }
        return stream.write_all(b"data: [DONE]\n\n");
    }
    if path == "/x/models/path" {
        let body = json!({"error":{"message":"Faux serveur : ce dossier n'est pas enregistré."}}).to_string();
        return write!(
            stream,
            "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
    }
    if path == "/x/models/load" {
        let req: serde_json::Value = serde_json::from_slice(&data)?;
        if let Some(k) = MODELS.iter().position(|m| req["model"] == *m) {
            MODEL.store(k, Ordering::Relaxed);
            LOADING.store(now() + LOAD_MS, Ordering::Relaxed);
        }
        return stream.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    }
    let (status, data) = match path {
        "/v1/models" => {
            let loaded = MODEL.load(Ordering::Relaxed);
            let list: Vec<_> = (0..2).map(|k| json!({"id":MODELS[k],"x_name":(["NemoChonk", "DeepSeek"][k]),"x_modes":(if k == 0 { json!(["approx", "exact"]) } else { json!(["performance"]) }),"x_loaded":k == loaded,
                "x_path":(["C:\\Models\\NemoChonk", "C:\\Models\\DeepSeek"][k]),"x_found":true,"x_bytes":([55.2e9, 103.8e9][k])})).collect();
            ("200 OK", json!({"data":list}))
        }
        "/metrics" => ("200 OK", metrics(false)),
        "/metrics?timeline=1" => ("200 OK", metrics(true)),
        "/health" => ("200 OK", json!({"status":"ok"})),
        _ => ("404 Not Found", json!({"error":{"code":"not_found"}})),
    };
    let body = data.to_string();
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}
fn main() -> io::Result<()> {
    let port = std::env::args().nth(1).and_then(|p| p.parse().ok()).unwrap_or(8080);
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    println!(
        "Serveur de test factice sur http://{}",
        listener.local_addr()?
    );
    for stream in listener.incoming() {
        let stream = stream?;
        std::thread::spawn(move || {
            let _ = handle(stream);
        });
    }
    Ok(())
}
