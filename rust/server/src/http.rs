use crate::protocol::{Error, StopFilter, parse};
use crate::{
    Change, Door, Engine, EngineError, Event, Finish, FinishReason, Flow, GenerateRequest, Metrics,
    Shared, State, ToolCall,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, IoSlice, Read, Write};
use std::net::TcpStream;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const HEADER_LIMIT: usize = 64 << 10;
const EVENT_LIMIT: usize = 1 << 20;
type Headers = BTreeMap<String, String>;

struct TimedReader {
    socket: TcpStream,
    started: Instant,
    timeout: Duration,
}
impl Read for TimedReader {
    fn read(&mut self, data: &mut [u8]) -> io::Result<usize> {
        let left = self.timeout.saturating_sub(self.started.elapsed());
        if left.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "request deadline expired",
            ));
        }
        self.socket.set_read_timeout(Some(left))?;
        self.socket.read(data)
    }
}

fn bad() -> Error {
    Error::new(400, "invalid_http", "Malformed HTTP request")
}
fn too_large() -> Error {
    Error::new(
        413,
        "body_too_large",
        "Request body exceeds the configured limit",
    )
}
fn read_line(reader: &mut impl BufRead, budget: &mut usize) -> Result<Option<String>, Error> {
    let mut buffer = Vec::new();
    let n = reader
        .take(*budget as u64 + 1)
        .read_until(b'\n', &mut buffer)
        .map_err(|_| bad())?;
    if n == 0 {
        return Ok(None);
    }
    if n > *budget {
        return Err(Error::new(
            431,
            "headers_too_large",
            "HTTP headers exceed 64 KiB",
        ));
    }
    *budget -= n;
    if !buffer.ends_with(b"\r\n") {
        return Err(bad());
    }
    buffer.truncate(n - 2);
    String::from_utf8(buffer).map(Some).map_err(|_| bad())
}
fn token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}
struct Request {
    method: String,
    path: String,
    headers: Headers,
    close: bool,
    length: Option<usize>,
    chunked: bool,
}
fn head(reader: &mut impl BufRead) -> Result<Option<Request>, Error> {
    let mut budget = HEADER_LIMIT;
    let Some(line) = read_line(reader, &mut budget)? else {
        return Ok(None);
    };
    let mut fields = line.split(' ');
    let method = fields.next().filter(|s| token(s)).ok_or_else(bad)?;
    let path = fields
        .next()
        .filter(|s| s.starts_with('/') && s.bytes().all(|b| (33..127).contains(&b)))
        .ok_or_else(bad)?;
    if fields.next() != Some("HTTP/1.1") || fields.next().is_some() {
        return Err(bad());
    }
    let mut headers = Headers::new();
    loop {
        let line = read_line(reader, &mut budget)?.ok_or_else(bad)?;
        if line.is_empty() {
            break;
        }
        let (key, value) = line.split_once(':').ok_or_else(bad)?;
        if !token(key) || value.bytes().any(|b| b != b'\t' && (b < 32 || b == 127)) {
            return Err(bad());
        }
        let key = key.to_ascii_lowercase();
        if headers
            .insert(key, value.trim_matches([' ', '\t']).to_owned())
            .is_some()
        {
            return Err(bad());
        }
    }
    let length = headers
        .get("content-length")
        .map(|s| {
            if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                return Err(bad());
            }
            s.parse::<usize>().map_err(|_| too_large())
        })
        .transpose()?;
    let chunked = match headers.get("transfer-encoding") {
        None => false,
        Some(s) if length.is_none() && s.eq_ignore_ascii_case("chunked") => true,
        Some(_) => return Err(bad()),
    };
    let close = headers
        .get("connection")
        .is_some_and(|s| s.split(',').any(|x| x.trim().eq_ignore_ascii_case("close")));
    Ok(Some(Request {
        method: method.into(),
        path: path.into(),
        headers,
        close,
        length,
        chunked,
    }))
}
fn body(reader: &mut impl BufRead, req: &Request, limit: usize) -> Result<Vec<u8>, Error> {
    if req.length.unwrap_or(0) > limit {
        return Err(too_large());
    }
    let mut bytes = Vec::new();
    if let Some(size) = req.length {
        read_body_bytes(reader, &mut bytes, size)?;
    } else if req.chunked {
        loop {
            let line = read_line(reader, &mut 4096)?.ok_or_else(bad)?;
            let size = line.split(';').next().unwrap_or_default();
            if size.is_empty() || !size.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(bad());
            }
            let size = usize::from_str_radix(size, 16).map_err(|_| too_large())?;
            if size == 0 {
                let mut budget = HEADER_LIMIT;
                loop {
                    let line = read_line(reader, &mut budget)?.ok_or_else(bad)?;
                    if line.is_empty() {
                        break;
                    }
                    let (name, _) = line.split_once(':').ok_or_else(bad)?;
                    if !token(name)
                        || [
                            "content-length",
                            "transfer-encoding",
                            "host",
                            "authorization",
                            "origin",
                        ]
                        .iter()
                        .any(|s| name.eq_ignore_ascii_case(s))
                    {
                        return Err(bad());
                    }
                }
                break;
            }
            if size > limit - bytes.len() {
                return Err(too_large());
            }
            read_body_bytes(reader, &mut bytes, size)?;
            let mut end = [0; 2];
            if reader.read_exact(&mut end).is_err() || end != *b"\r\n" {
                return Err(bad());
            }
        }
    }
    Ok(bytes)
}
fn read_body_bytes(
    reader: &mut impl BufRead,
    bytes: &mut Vec<u8>,
    count: usize,
) -> Result<(), Error> {
    let n = reader
        .take(count as u64)
        .read_to_end(bytes)
        .map_err(|_| bad())?;
    if n == count { Ok(()) } else { Err(bad()) }
}
fn phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        405 => "Method Not Allowed",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        417 => "Expectation Failed",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}
fn headers(
    socket: &mut TcpStream,
    status: u16,
    origin: Option<&str>,
    close: bool,
    extras: &str,
) -> io::Result<()> {
    write!(socket, "HTTP/1.1 {status} {}\r\n{extras}", phrase(status))?;
    if let Some(origin) = origin {
        write!(
            socket,
            "Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\n"
        )?;
    }
    if close {
        socket.write_all(b"Connection: close\r\n")?;
    }
    socket.write_all(b"\r\n")
}
fn response(
    socket: &mut TcpStream,
    status: u16,
    origin: Option<&str>,
    close: bool,
    extra: &str,
    value: &Value,
) -> io::Result<()> {
    let content = serde_json::to_vec(value)?;
    headers(
        socket,
        status,
        origin,
        close,
        &format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n{extra}",
            content.len()
        ),
    )?;
    socket.write_all(&content)
}
fn error(
    socket: &mut TcpStream,
    error: Error,
    origin: Option<&str>,
    close: bool,
    extra: &str,
) -> io::Result<()> {
    response(socket, error.status, origin, close, extra, &error.body())
}
fn authorized(provided: Option<&String>, secret: &str) -> bool {
    let value = provided
        .and_then(|s| s.strip_prefix("Bearer "))
        .unwrap_or_default()
        .as_bytes();
    let mut mismatch = value.len() ^ secret.len();
    for (i, b) in secret.bytes().enumerate() {
        mismatch |= usize::from(std::hint::black_box(b ^ value.get(i).copied().unwrap_or(0)));
    }
    std::hint::black_box(mismatch) == 0
}
/// `computer:port`, or its full Tailscale name `computer.….ts.net:port`.
fn names_this_computer(host: &str, port: u16) -> bool {
    let Some(name) = host.strip_suffix(&format!(":{port}")) else {
        return false;
    };
    let (first, rest) = name.split_once('.').unwrap_or((name, "ts.net"));
    let own = std::env::var("COMPUTERNAME").unwrap_or_default();
    !own.is_empty()
        && first.eq_ignore_ascii_case(&own)
        && (rest == "ts.net" || rest.ends_with(".ts.net"))
}
fn checked_origin<'a>(
    req: &'a Request,
    state: &Shared,
    door: Door,
) -> Result<Option<&'a str>, Error> {
    let addr = door.addr;
    let valid_host = req.headers.get("host").is_some_and(|h| {
        h.eq_ignore_ascii_case(&addr.to_string())
            || (door.remote && names_this_computer(h, addr.port()))
            || !door.remote
                && ["localhost", "127.0.0.1", "[::1]"].iter().any(|host| {
                    h.eq_ignore_ascii_case(&format!("{host}:{}", addr.port()))
                        || (addr.port() == 80 && h.eq_ignore_ascii_case(host))
                })
    });
    if !valid_host {
        return Err(Error::new(403, "invalid_host", "Host is not allowed"));
    }
    if let Some(origin) = req.headers.get("origin") {
        if door.remote || !state.config.allowed_origins.contains(origin) {
            return Err(Error::new(403, "invalid_origin", "Origin is not allowed"));
        }
        return Ok(Some(origin));
    }
    Ok(None)
}
fn send_event(socket: &mut TcpStream, payload: &str) -> io::Result<()> {
    if payload.len() > EVENT_LIMIT - 8 {
        return Err(io::Error::other("event exceeds pending output limit"));
    }
    let mut prefix = [0; 2 * std::mem::size_of::<usize>() + 2];
    let mut pos = prefix.len() - 2;
    prefix[pos..].copy_from_slice(b"\r\n");
    let mut size = payload.len() + 8;
    while size > 0 {
        pos -= 1;
        prefix[pos] = b"0123456789abcdef"[size & 15];
        size >>= 4;
    }
    let mut segments = [
        IoSlice::new(&prefix[pos..]),
        IoSlice::new(b"data: "),
        IoSlice::new(payload.as_bytes()),
        IoSlice::new(b"\n\n\r\n"),
    ];
    let mut pending = &mut segments[..];
    while !pending.is_empty() {
        match socket.write_vectored(pending) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => IoSlice::advance_slices(&mut pending, n),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}
fn engine_error(result: EngineError) -> Error {
    match result {
        EngineError::ContextTooLong { .. } => Error::new(
            400,
            "context_length_exceeded",
            "Model context limit exceeded",
        ),
        EngineError::NotReady => Error::new(503, "not_ready", "Model is loading"),
        EngineError::Internal(why) => {
            // The client gets no detail; the log does.
            let time = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            eprintln!("{time} ERREUR moteur : {why}");
            Error::new(500, "internal_error", "Engine failed")
        }
    }
}

/// The measures, then the probes the engine has. An absent key: this engine cannot measure it.
/// null: nothing measured yet.
fn metrics(engine: &dyn Engine, path: &str) -> io::Result<Value> {
    let metrics = engine.metrics();
    let mut value = serde_json::to_value(&metrics)?;
    if metrics.state == State::Loading
        && let Some(mut loading) = engine.probe("loading").filter(Value::is_object)
    {
        loading["model"] = json!(engine.model_id());
        value["loading"] = loading;
    }
    if let Some(name) = engine.engine() {
        value["engine"] = json!(name);
    }
    let Some(probes) = engine.probe("probes") else {
        return Ok(value);
    };
    let names = |key: &str| {
        let list = probes[key].as_array().into_iter().flatten();
        list.filter_map(Value::as_str)
    };
    if let Some(fields) = value.as_object_mut() {
        for name in names("lacks") {
            fields.shift_remove(name);
        }
    }
    let query = path.split_once('?').map_or("", |(_, query)| query);
    let watched = query.split('&').any(|part| part == "timeline=1");
    for name in names("has").filter(|name| matches!(*name, "cycles" | "timeline")) {
        let wanted = name != "timeline" || watched;
        let probe = wanted.then(|| engine.probe(name)).flatten();
        value[name] = probe.unwrap_or(Value::Null);
    }
    value["probes"] = names("has").collect();
    Ok(value)
}
/// The models as /v1/models lists them. `door.remote`: only the one in memory, and nothing about this computer.
fn models(engine: &dyn Engine, remote: bool) -> Vec<Value> {
    let context = engine.metrics().context_max;
    let entry = |id: String, loaded: bool| {
        let mut entry = json!({"id":id,"object":"model","created":0,"owned_by":"local"});
        if loaded && context > 0 {
            // Hermes reads the size of the context here.
            entry["context_length"] = json!(context);
        }
        entry
    };
    let all = if remote { Vec::new() } else { engine.models() };
    if all.is_empty() {
        return vec![entry(engine.model_id(), true)];
    }
    let list = all.into_iter().map(|m| {
        let mut value = entry(m.id, m.loaded);
        value["x_name"] = json!(m.name);
        value["x_modes"] = json!(m.modes);
        value["x_engine"] = json!(m.engine);
        value["x_loaded"] = json!(m.loaded);
        value["x_path"] = json!(m.path);
        value["x_found"] = json!(m.bytes.is_some());
        value["x_bytes"] = json!(m.bytes);
        value
    });
    list.collect()
}
/// POST /x/models/load and /x/models/path: the status and the body.
fn change(engine: &dyn Engine, path: &str, data: &[u8]) -> (u16, Value) {
    let refused = |status: u16, code: &str, message: &str| {
        (
            status,
            json!({"error":{"message":message,"type":"invalid_request_error","param":null,"code":code}}),
        )
    };
    let Ok(request) = serde_json::from_slice::<Value>(data) else {
        return refused(400, "invalid_json", "Demande illisible.");
    };
    let Some(id) = request["model"].as_str() else {
        return refused(400, "invalid_model", "Il manque le nom du modèle.");
    };
    let (done, status) = if path == "/x/models/load" {
        (engine.load(id), 202)
    } else {
        let Some(folder) = request["path"].as_str() else {
            return refused(400, "invalid_path", "Il manque le dossier.");
        };
        (engine.set_path(id, std::path::Path::new(folder)), 200)
    };
    match done {
        Ok(()) => (status, json!({"model":id})),
        Err(Change::Busy) => refused(
            409,
            "busy",
            "Une réponse est en cours d'écriture ou un modèle se charge.",
        ),
        Err(Change::Unknown) => refused(404, "model_not_found", "Ce modèle n'existe pas."),
        Err(Change::Invalid(why)) => refused(400, "invalid_path", &why),
    }
}
/// Unlike any other, also across restarts: the client keeps these ids in its conversations.
fn call_id(index: usize) -> String {
    use std::hash::{BuildHasher, RandomState};
    let random = RandomState::new().hash_one(SystemTime::now());
    format!("call_{random:016x}{index}")
}
/// One line of the log for each answer. Never any text of the conversation.
fn answer_line(
    request: &GenerateRequest,
    result: &Result<Finish, EngineError>,
    measures: &Metrics,
    remote: bool,
    cut: bool,
    calls: usize,
) -> String {
    let number = |v: Option<f64>| v.map_or("?".into(), |v| format!("{v:.2}"));
    let (read, written, end) = match result {
        Ok(f) => (
            f.prompt_tokens.to_string(),
            f.completion_tokens.to_string(),
            match f.reason {
                _ if cut => "coupée",
                FinishReason::Length => "limite",
                _ => "complète",
            },
        ),
        Err(_) => ("?".into(), "?".into(), "erreur"),
    };
    let effort = request
        .reasoning_effort
        .map_or("aucun".into(), |e| e.to_string());
    format!(
        "origine={} température={} top_p={} effort={effort} outils={} appels={calls} demandés={read} écrits={written} premier={}ms lecture={}/s écriture={}/s acceptés={} fin={end}",
        if remote { "tailscale" } else { "local" },
        request.temperature,
        request.top_p,
        request.tools.len(),
        number(measures.ttft_ms),
        number(measures.prefill_tps),
        number(measures.decode_tps),
        number(measures.speculative_accept_rate),
    )
}

fn chat(
    socket: &mut TcpStream,
    req: &Request,
    origin: Option<&str>,
    data: &[u8],
    state: &Shared,
    door: Door,
) -> io::Result<bool> {
    let model = state.engine.model_id();
    // A distant client keeps the name it was set up with: the loaded model answers.
    let wanted = (!door.remote).then_some(model.as_str());
    let chat = match parse(data, wanted, state.engine.tools()) {
        Ok(chat) => chat,
        Err(e) => {
            error(socket, e, origin, req.close, "")?;
            return Ok(req.close);
        }
    };
    let arrived = Instant::now();
    let done = AtomicBool::new(false);
    let disconnected = AtomicBool::new(false);
    let monitor = socket.try_clone()?;
    monitor.set_read_timeout(Some(Duration::from_millis(20)))?;
    let outcome = std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut byte = [0];
            while !done.load(Ordering::Acquire) && !state.stopped.load(Ordering::Acquire) {
                match monitor.peek(&mut byte) {
                    Ok(0) => {
                        disconnected.store(true, Ordering::Release);
                        break;
                    }
                    Ok(_) => std::thread::park_timeout(Duration::from_millis(20)),
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock
                                | io::ErrorKind::TimedOut
                                | io::ErrorKind::Interrupted
                        ) => {}
                    Err(_) => {
                        disconnected.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        });
        let result = catch_unwind(AssertUnwindSafe(|| {
            let gone =
                || disconnected.load(Ordering::Acquire) || state.stopped.load(Ordering::Acquire);
            let _permit = match state.enter(gone) {
                Ok(Some(permit)) => permit,
                Ok(None) => return Ok(true),
                Err(()) => {
                    error(
                        socket,
                        Error::new(429, "queue_full", "Generation queue is full"),
                        origin,
                        req.close,
                        "Retry-After: 1\r\n",
                    )?;
                    return Ok(req.close);
                }
            };
            let id = format!("chatcmpl-{}", state.next.fetch_add(1, Ordering::Relaxed));
            let created = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let chunk = |choices: Value| json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,"choices":choices});
            let delta = |value: Value, finish: Value| {
                chunk(json!([{"index":0,"delta":value,"finish_reason":finish}]))
            };
            if chat.stream {
                headers(
                    socket,
                    200,
                    origin,
                    req.close,
                    "Content-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nCache-Control: no-cache\r\n",
                )?;
                send_event(
                    socket,
                    &delta(json!({"role":"assistant"}), Value::Null).to_string(),
                )?;
            }
            let mut filter = StopFilter::default();
            let mut content = String::new();
            let mut reasoning = String::new();
            let mut failure = None;
            let mut calls: Vec<ToolCall> = Vec::new();
            let mut called = 0;
            let waited = arrived.elapsed();
            let mut emit = |key: &str, text: &str| -> io::Result<()> {
                if key == "call" {
                    let index = calls.len();
                    let id = call_id(index);
                    if chat.stream {
                        let start = json!({"tool_calls":[{"index":index,"id":id,"type":"function",
                            "function":{"name":text,"arguments":""}}]});
                        send_event(socket, &delta(start, Value::Null).to_string())?;
                    }
                    calls.push(ToolCall {
                        id,
                        name: text.into(),
                        arguments: String::new(),
                    });
                    return Ok(());
                }
                if text.is_empty() {
                    return Ok(());
                }
                if chat.stream {
                    if text.len() > EVENT_LIMIT / 6 {
                        return Err(io::Error::other("event is too large"));
                    }
                    let part = if key == "arguments" {
                        let index = calls.len().saturating_sub(1);
                        json!({"tool_calls":[{"index":index,"function":{"arguments":text}}]})
                    } else {
                        json!({(key):text})
                    };
                    send_event(socket, &delta(part, Value::Null).to_string())
                } else {
                    let written: usize = calls.iter().map(|c| c.arguments.len()).sum();
                    if content.len() + reasoning.len() + written + text.len()
                        > state.config.max_body_bytes.max(EVENT_LIMIT)
                    {
                        return Err(io::Error::other("completion is too large"));
                    }
                    if key == "content" {
                        content.push_str(text);
                    } else if key == "arguments" {
                        if let Some(call) = calls.last_mut() {
                            call.arguments.push_str(text);
                        }
                    } else {
                        reasoning.push_str(text);
                    }
                    Ok(())
                }
            };
            let result = catch_unwind(AssertUnwindSafe(|| {
                state.engine.generate(&chat.request, &mut |event| {
                    if gone() || failure.is_some() || filter.stopped {
                        return Flow::Stop;
                    }
                    called += usize::from(matches!(event, Event::ToolCall(_)));
                    let sent = match event {
                        Event::Reasoning(text) => emit("reasoning_content", &text),
                        Event::Content(text) => emit("content", &filter.push(text, &chat.stops)),
                        // A stop text applies to the content, never to a call.
                        Event::ToolCall(name) => emit("content", &std::mem::take(&mut filter.tail))
                            .and_then(|()| emit("call", &name)),
                        Event::ToolArguments(text) => emit("arguments", &text),
                    };
                    if let Err(e) = sent {
                        failure = Some(e);
                    }
                    if filter.stopped || failure.is_some() {
                        Flow::Stop
                    } else {
                        Flow::Continue
                    }
                })
            }))
            .unwrap_or_else(|_| Err(EngineError::Internal(String::new())));
            let cut = gone() || failure.is_some();
            // The permit is still held: the measures are those of this answer.
            let measures = state.engine.metrics();
            let line = answer_line(&chat.request, &result, &measures, door.remote, cut, called);
            eprintln!(
                "{} RÉPONSE {line} attente={:.1}s durée={:.1}s",
                created,
                waited.as_secs_f64(),
                (arrived.elapsed() - waited).as_secs_f64()
            );
            if gone() {
                return Ok(true);
            }
            if let Some(e) = failure {
                return Err(e);
            }
            let finish = match result {
                Ok(finish) => finish,
                Err(e) => {
                    let e = engine_error(e);
                    if chat.stream {
                        send_event(socket, &e.body().to_string())?;
                        return Ok(true);
                    }
                    error(socket, e, origin, req.close, "")?;
                    return Ok(req.close);
                }
            };
            emit("content", &filter.tail)?;
            let reason = if filter.stopped {
                "stop"
            } else if finish.reason == FinishReason::Length {
                "length"
            } else if !calls.is_empty() {
                "tool_calls"
            } else {
                "stop"
            };
            let usage = json!({"prompt_tokens":finish.prompt_tokens,"completion_tokens":finish.completion_tokens,
                "total_tokens":u64::from(finish.prompt_tokens)+u64::from(finish.completion_tokens)});
            if chat.stream {
                send_event(socket, &delta(json!({}), json!(reason)).to_string())?;
                if chat.usage {
                    let mut last = chunk(json!([]));
                    last["usage"] = usage;
                    send_event(socket, &last.to_string())?;
                }
                send_event(socket, "[DONE]")?;
                socket.write_all(b"0\r\n\r\n")?;
            } else {
                let mut message = json!({"role":"assistant","content":content});
                if !calls.is_empty() {
                    if content.is_empty() {
                        message["content"] = Value::Null;
                    }
                    message["tool_calls"] = calls
                        .iter()
                        .map(|c| {
                            json!({"id":c.id,"type":"function",
                                "function":{"name":c.name,"arguments":c.arguments}})
                        })
                        .collect();
                }
                if !reasoning.is_empty() {
                    message["reasoning_content"] = json!(reasoning);
                }
                let value = json!({"id":id,"object":"chat.completion","created":created,"model":model,
                    "choices":[{"index":0,"message":message,"finish_reason":reason}],"usage":usage});
                response(socket, 200, origin, req.close, "", &value)?;
            }
            Ok(req.close)
        }));
        done.store(true, Ordering::Release);
        result.unwrap_or_else(|_| Err(io::Error::other("HTTP handler panicked")))
    });
    socket.set_read_timeout(Some(state.config.read_timeout))?;
    outcome
}

pub(crate) fn serve(mut socket: TcpStream, state: &Shared, door: Door) {
    let mut result = || -> io::Result<()> {
        socket.set_nonblocking(false)?;

        socket.set_nodelay(true)?;
        socket.set_read_timeout(Some(state.config.read_timeout))?;
        socket.set_write_timeout(Some(state.config.write_timeout))?;
        let mut reader = BufReader::new(TimedReader {
            socket: socket.try_clone()?,
            started: Instant::now(),
            timeout: state.config.read_timeout,
        });
        while !state.stopped.load(Ordering::Acquire) {
            reader.get_mut().started = Instant::now();
            let req = match head(&mut reader) {
                Ok(Some(r)) => r,
                Ok(None) => return Ok(()),
                Err(e) => return error(&mut socket, e, None, true, ""),
            };
            let origin = match checked_origin(&req, state, door) {
                Ok(o) => o,
                Err(e) => return error(&mut socket, e, None, true, ""),
            };
            let path = req.path.split('?').next().unwrap_or_default();
            let method = match path {
                "/v1/chat/completions" => "POST",
                "/v1/models" | "/health" => "GET",
                "/metrics" if !door.remote => "GET",
                "/x/models/load" | "/x/models/path" if !door.remote => "POST",
                _ => {
                    return error(
                        &mut socket,
                        Error::new(404, "not_found", "Route not found"),
                        origin,
                        true,
                        "",
                    );
                }
            };
            if req.method == "OPTIONS" && origin.is_some() {
                return headers(
                    &mut socket,
                    204,
                    origin,
                    true,
                    &format!(
                        "Allow: {method}, OPTIONS\r\nAccess-Control-Allow-Methods: {method}, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\n"
                    ),
                );
            }
            if path != "/health"
                && state
                    .config
                    .api_key
                    .as_ref()
                    .is_some_and(|k| !authorized(req.headers.get("authorization"), k))
            {
                return error(
                    &mut socket,
                    Error::new(401, "invalid_api_key", "API key required"),
                    origin,
                    true,
                    "WWW-Authenticate: Bearer\r\n",
                );
            }
            if req.method != method {
                return error(
                    &mut socket,
                    Error::new(405, "method_not_allowed", "Method not allowed"),
                    origin,
                    true,
                    &format!("Allow: {method}\r\n"),
                );
            }
            if req.length.unwrap_or(0) > state.config.max_body_bytes {
                return error(&mut socket, too_large(), origin, true, "");
            }
            if method == "POST"
                && !req.headers.get("content-type").is_some_and(|s| {
                    s.split(';')
                        .next()
                        .is_some_and(|t| t.trim().eq_ignore_ascii_case("application/json"))
                })
            {
                return error(
                    &mut socket,
                    Error::new(415, "unsupported_media_type", "Expected application/json"),
                    origin,
                    true,
                    "",
                );
            }
            if let Some(expect) = req.headers.get("expect") {
                if !expect.eq_ignore_ascii_case("100-continue") {
                    return error(
                        &mut socket,
                        Error::new(417, "invalid_expectation", "Expectation not supported"),
                        origin,
                        true,
                        "",
                    );
                }
                socket.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
            }
            reader.get_mut().started = Instant::now();
            let data = match body(&mut reader, &req, state.config.max_body_bytes) {
                Ok(data) => data,
                Err(e) => return error(&mut socket, e, origin, true, ""),
            };
            let handled = catch_unwind(AssertUnwindSafe(|| -> io::Result<bool> {
                match path {
                    "/v1/chat/completions" => {
                        return chat(&mut socket, &req, origin, &data, state, door);
                    }
                    "/v1/models" => {
                        let data = models(state.engine.as_ref(), door.remote);
                        let list = json!({"object":"list","data":data});
                        response(&mut socket, 200, origin, req.close, "", &list)?;
                    }
                    "/x/models/load" | "/x/models/path" => {
                        let (status, value) = change(state.engine.as_ref(), path, &data);
                        response(&mut socket, status, origin, req.close, "", &value)?;
                    }
                    "/metrics" => response(
                        &mut socket,
                        200,
                        origin,
                        req.close,
                        "",
                        &metrics(state.engine.as_ref(), &req.path)?,
                    )?,
                    _ => {
                        let loading = state.engine.metrics().state == State::Loading;
                        response(
                            &mut socket,
                            if loading { 503 } else { 200 },
                            origin,
                            req.close,
                            "",
                            &json!({"status":if loading {"loading"} else {"ok"}}),
                        )?;
                    }
                }
                Ok(req.close)
            }));
            match handled {
                Ok(result) => {
                    if result? {
                        return Ok(());
                    }
                }
                Err(_) => {
                    return error(
                        &mut socket,
                        Error::new(500, "internal_error", "Engine failed"),
                        origin,
                        true,
                        "",
                    );
                }
            }
        }
        Ok(())
    };
    let _ = result();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_line_has_the_measures_and_no_text() {
        let data =
            json!({"model":"m","messages":[{"role":"user","content":"SECRET"}],"temperature":0.5});
        let request = parse(data.to_string().as_bytes(), Some("m"), false)
            .unwrap_or_else(|_| panic!("valid request"))
            .request;
        let measures = serde_json::from_value(
            json!({"state":"idle","mode":"exact","context_tokens":0,"context_max":1,"decode_tps":30.193}),
        )
        .unwrap();
        let done = Ok(Finish {
            reason: FinishReason::Stop,
            prompt_tokens: 22,
            completion_tokens: 83,
        });
        let line = answer_line(&request, &done, &measures, true, false, 0);
        for part in [
            "origine=tailscale",
            "température=0.5",
            "demandés=22",
            "écrits=83",
            "écriture=30.19/s",
            "premier=?ms",
            "fin=complète",
        ] {
            assert!(line.contains(part), "{part} in {line}");
        }
        assert!(!line.contains("SECRET"));
        assert!(answer_line(&request, &done, &measures, false, true, 0).ends_with("fin=coupée"));
        let failed = Err(EngineError::NotReady);
        assert!(answer_line(&request, &failed, &measures, false, false, 0).ends_with("fin=erreur"));
    }
}
