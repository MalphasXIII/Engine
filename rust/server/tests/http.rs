use eng_server::*;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;
struct Mock;
impl Engine for Mock {
    fn model_id(&self) -> String {
        "test".into()
    }
    fn metrics(&self) -> Metrics {
        serde_json::from_value(
            json!({"state":"idle","mode":"exact","context_tokens":0,"context_max":256}),
        )
        .unwrap()
    }
    fn generate(
        &self,
        r: &GenerateRequest,
        sink: &mut dyn FnMut(Event) -> Flow,
    ) -> Result<Finish, EngineError> {
        assert_ne!(r.messages[0].content, "panic");
        for event in [
            Event::Reasoning("é".into()),
            Event::Content("été 🌞 E".into()),
            Event::Content("N".into()),
            Event::Content("D suite".into()),
        ] {
            if sink(event) == Flow::Stop {
                break;
            }
        }
        Ok(Finish {
            reason: FinishReason::Length,
            prompt_tokens: 1,
            completion_tokens: 3,
        })
    }
}
fn start(config: ServerConfig) -> Server {
    Server::start(
        ServerConfig {
            addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..config
        },
        Arc::new(Mock),
    )
    .unwrap()
}
fn socket(server: &Server) -> TcpStream {
    let s = TcpStream::connect(server.local_addr()).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s.set_nodelay(true).unwrap();

    s
}
fn chat(server: &Server, body: &Value, extra: &str) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}\r\n{body}",
        server.local_addr(),
        body.to_string().len()
    )
}
fn complete(server: &Server, request: &str) -> String {
    let mut tcp = socket(server);
    tcp.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    tcp.read_to_string(&mut answer).unwrap();
    answer
}
fn payload(prompt: &str) -> Value {
    json!({"model":"test","messages":[{"role":"user","content":prompt}]})
}

#[test]
fn json_sse_stop_and_recovery() {
    let server = start(ServerConfig::default());
    let mut request = payload("bonjour");
    request["stop"] = json!("END");
    let result = complete(&server, &chat(&server, &request, "Connection: close\r\n"));
    let (header, content) = result.split_once("\r\n\r\n").unwrap();
    assert!(header.starts_with("HTTP/1.1 200"));
    let response: Value = serde_json::from_str(content).unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "été 🌞 ");
    assert_eq!(response["choices"][0]["finish_reason"], "stop");
    request["stream"] = json!(true);
    request["stream_options"] = json!({"include_usage":true});
    let result = complete(&server, &chat(&server, &request, "Connection: close\r\n"));
    assert!(result.contains("Content-Type: text/event-stream\r\n"));
    let mut remaining = result.split_once("\r\n\r\n").unwrap().1.as_bytes();
    let mut sse = Vec::new();
    while !remaining.starts_with(b"0\r\n") {
        let split = remaining.windows(2).position(|w| w == b"\r\n").unwrap();
        let size =
            usize::from_str_radix(std::str::from_utf8(&remaining[..split]).unwrap(), 16).unwrap();
        remaining = &remaining[split + 2..];
        sse.extend_from_slice(&remaining[..size]);
        assert_eq!(&remaining[size..size + 2], b"\r\n");
        remaining = &remaining[size + 2..];
    }
    let stream = String::from_utf8(sse).unwrap();
    let events: Vec<_> = stream.split("\n\n").filter(|s| !s.is_empty()).collect();
    assert_eq!(events.last(), Some(&"data: [DONE]"));
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|s| serde_json::from_str(s.strip_prefix("data: ").unwrap()).unwrap())
        .collect();
    assert_eq!(
        chunks[0]["choices"][0]["delta"],
        json!({"role":"assistant"})
    );
    assert_eq!(
        chunks[1]["choices"][0]["delta"],
        json!({"reasoning_content":"é"})
    );
    assert_eq!(
        chunks[2]["choices"][0]["delta"],
        json!({"content":"été 🌞 "})
    );
    assert_eq!(chunks[3]["choices"][0]["finish_reason"], "stop");
    assert_eq!(chunks[4]["choices"], json!([]));
    let failure = complete(
        &server,
        &chat(&server, &payload("panic"), "Connection: close\r\n"),
    );
    assert!(failure.starts_with("HTTP/1.1 500"));
    let next = complete(
        &server,
        &chat(&server, &payload("ok"), "Connection: close\r\n"),
    );
    assert!(next.starts_with("HTTP/1.1 200"));
}
#[test]
fn chunked_expect_pipelined_and_headers() {
    let server = start(ServerConfig {
        api_key: Some("key".into()),
        allowed_origins: vec!["http://localhost:9000".into()],
        ..ServerConfig::default()
    });
    let mut s = socket(&server);
    let addr = server.local_addr();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\nContent-Type: application/json\r\nAuthorization: Bearer key\r\n\r\n"
    );
    for byte in request.bytes() {
        s.write_all(&[byte]).unwrap();
    }
    let mut reader = BufReader::new(s.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line, "HTTP/1.1 100 Continue\r\n");
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line, "\r\n");
    let body = payload("test").to_string();
    write!(s, "{:x}\r\n{body}\r\n0\r\n\r\nGET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
    let mut result = String::new();
    reader
        .read_to_string(&mut result)
        .unwrap_or_else(|e| panic!("{e}: {result:?}"));
    assert_eq!(result.matches("HTTP/1.1 200").count(), 2);
    let denied = complete(
        &server,
        "GET /health HTTP/1.1\r\nHost: example.invalid\r\nConnection: close\r\n\r\n",
    );
    assert!(denied.starts_with("HTTP/1.1 403"));
    let denied = complete(
        &server,
        &format!("GET /metrics HTTP/1.1\r\nHost: {addr}\r\n\r\n"),
    );
    assert!(denied.starts_with("HTTP/1.1 401"));
    let preflight = complete(
        &server,
        &format!(
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nOrigin: http://localhost:9000\r\n\r\n"
        ),
    );
    assert!(preflight.contains("Access-Control-Allow-Origin: http://localhost:9000"));
    let conflicting = complete(
        &server,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n"
        ),
    );
    assert!(conflicting.starts_with("HTTP/1.1 400"));
}

#[test]
fn rejects_invalid_fields_and_keeps_serving() {
    let server = start(ServerConfig::default());
    let cases = [
        ("messages", json!([]), 400, "invalid_parameter"),
        ("model", json!("absent"), 404, "model_not_found"),
        ("stream", json!(1), 400, "invalid_parameter"),
        (
            "stream_options",
            json!({"include_usage":"yes"}),
            400,
            "invalid_parameter",
        ),
        ("temperature", json!(2.1), 400, "invalid_parameter"),
        ("top_p", json!(0), 400, "invalid_parameter"),
        ("max_tokens", json!(0), 400, "invalid_parameter"),
        ("max_completion_tokens", json!(-1), 400, "invalid_parameter"),
        ("stop", json!([]), 400, "invalid_parameter"),
        ("seed", json!(-1), 400, "invalid_parameter"),
        ("reasoning_effort", json!(101), 400, "invalid_parameter"),
        ("x_mode", json!("fast"), 400, "invalid_parameter"),
        ("tools", json!([]), 400, "unsupported_parameter"),
        ("functions", json!([]), 400, "unsupported_parameter"),
        ("n", json!(2), 400, "unsupported_parameter"),
    ];
    for (field, value, status, code) in cases {
        let mut body = payload("test");
        body[field] = value;
        let result = complete(&server, &chat(&server, &body, "Connection: close\r\n"));
        assert!(
            result.starts_with(&format!("HTTP/1.1 {status} ")),
            "{field}: {result}"
        );
        assert!(result.contains(code), "{field}: {result}");
    }
    let body =
        json!({"model":"test","messages":[{"role":"user","content":[{"type":"image_url"}]}]});
    let result = complete(&server, &chat(&server, &body, "Connection: close\r\n"));
    assert!(result.contains("unsupported_parameter"));
    let bad_config = ServerConfig {
        addr: SocketAddr::from(([0, 0, 0, 0], 0)),
        ..ServerConfig::default()
    };
    assert!(
        matches!(Server::start(bad_config, Arc::new(Mock)), Err(e) if e.kind() == std::io::ErrorKind::InvalidInput)
    );
}

#[test]
fn shutdown_and_disconnect_interrupt_generation() {
    use std::sync::mpsc::{self, Receiver, Sender};
    struct WaitingEngine {
        events: Sender<(&'static str, String)>,
    }
    impl Engine for WaitingEngine {
        fn model_id(&self) -> String {
            "test".into()
        }
        fn metrics(&self) -> Metrics {
            Mock.metrics()
        }
        fn generate(
            &self,
            req: &GenerateRequest,
            sink: &mut dyn FnMut(Event) -> Flow,
        ) -> Result<Finish, EngineError> {
            let name = &req.messages[0].content;
            self.events.send(("start", name.clone())).unwrap();
            let reason = if name.starts_with("hold") {
                loop {
                    if sink(Event::Content("x".into())) == Flow::Stop {
                        break FinishReason::Cancelled;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            } else {
                sink(Event::Content("done".into()));
                FinishReason::Stop
            };
            self.events.send(("end", name.clone())).unwrap();
            Ok(Finish {
                reason,
                prompt_tokens: 1,
                completion_tokens: 1,
            })
        }
    }
    fn event(events: &Receiver<(&str, String)>, kind: &str, name: &str) {
        let (actual_kind, actual_name) = events.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!((actual_kind, actual_name.as_str()), (kind, name));
    }
    let config = ServerConfig {
        max_queue: 1,
        addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        ..ServerConfig::default()
    };
    let (tx, rx) = mpsc::channel();
    let server = Server::start(config, Arc::new(WaitingEngine { events: tx })).unwrap();
    let mut first = socket(&server);
    first
        .write_all(chat(&server, &payload("hold-a"), "Connection: close\r\n").as_bytes())
        .unwrap();
    event(&rx, "start", "hold-a");
    let health = complete(
        &server,
        &format!(
            "GET /metrics HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            server.local_addr()
        ),
    );
    assert!(health.starts_with("HTTP/1.1 200"));
    let mut cancelled = socket(&server);
    cancelled
        .write_all(chat(&server, &payload("queued-cancel"), "Connection: close\r\n").as_bytes())
        .unwrap();
    std::thread::sleep(Duration::from_millis(100));
    let full = complete(
        &server,
        &chat(&server, &payload("full"), "Connection: close\r\n"),
    );
    assert!(full.starts_with("HTTP/1.1 429"), "{full}");
    assert!(full.contains("Retry-After: 1"));
    drop(cancelled);
    std::thread::sleep(Duration::from_millis(100));
    let mut streaming = payload("hold-b");
    streaming["stream"] = json!(true);
    let mut next = socket(&server);
    next.write_all(chat(&server, &streaming, "Connection: close\r\n").as_bytes())
        .unwrap();
    drop(first);
    event(&rx, "end", "hold-a");
    event(&rx, "start", "hold-b");
    drop(next);
    event(&rx, "end", "hold-b");
    let mut last = socket(&server);
    last.write_all(chat(&server, &payload("hold-shutdown"), "Connection: close\r\n").as_bytes())
        .unwrap();
    event(&rx, "start", "hold-shutdown");
    let start = std::time::Instant::now();
    server.shutdown();
    assert!(start.elapsed() < Duration::from_secs(5));
    event(&rx, "end", "hold-shutdown");
}

#[test]
fn malformed_json_corpus_then_valid_request() {
    let server = start(ServerConfig::default());
    let mut stream = BufReader::new(socket(&server));
    let mut seed = 41_u64;
    for _ in 0..10000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let invalid = format!("{{:?{seed:x}");
        write!(stream.get_mut(), "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{invalid}",
            server.local_addr(), invalid.len()).unwrap();
        let mut line = String::new();
        stream.read_line(&mut line).unwrap();
        assert!(line.starts_with("HTTP/1.1 400"));
        let mut length: usize = 0;
        loop {
            line.clear();
            stream.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            assert!(!line.is_empty());
            if let Some(size) = line.strip_prefix("Content-Length: ") {
                length = size.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; length];
        stream.read_exact(&mut body).unwrap();
        assert!(
            std::str::from_utf8(&body).unwrap().contains("invalid_json"),
            "{:?}",
            String::from_utf8_lossy(&body)
        );
    }
    let result = complete(
        &server,
        &chat(&server, &payload("ok"), "Connection: close\r\n"),
    );
    assert!(result.starts_with("HTTP/1.1 200"));
}

#[test]
fn slow_reader_is_cancelled() {
    struct LargeOutput(std::sync::mpsc::Sender<bool>);
    impl Engine for LargeOutput {
        fn model_id(&self) -> String {
            "test".into()
        }
        fn metrics(&self) -> Metrics {
            Mock.metrics()
        }
        fn generate(
            &self,
            _: &GenerateRequest,
            sink: &mut dyn FnMut(Event) -> Flow,
        ) -> Result<Finish, EngineError> {
            let buffer = "a".repeat(120_000);
            let mut cancelled = false;
            for _ in 0..500 {
                if sink(Event::Content(buffer.clone())) == Flow::Stop {
                    cancelled = true;
                    break;
                }
            }
            self.0.send(cancelled).unwrap();
            Ok(Finish {
                reason: FinishReason::Cancelled,
                prompt_tokens: 1,
                completion_tokens: 1,
            })
        }
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let config = ServerConfig {
        addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        write_timeout: Duration::from_millis(100),
        ..ServerConfig::default()
    };
    let server = Server::start(config, Arc::new(LargeOutput(tx))).unwrap();
    let mut body = payload("slow reader");
    body["stream"] = json!(true);
    let mut connection = socket(&server);
    connection
        .write_all(chat(&server, &body, "Connection: close\r\n").as_bytes())
        .unwrap();
    assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap());
    let health = complete(
        &server,
        &format!(
            "GET /health HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            server.local_addr()
        ),
    );
    assert!(health.starts_with("HTTP/1.1 200"));
}
