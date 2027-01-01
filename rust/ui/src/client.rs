use serde_json::Value;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct Endpoint {
    pub addr: SocketAddr,
    host: String,
}
impl Endpoint {
    pub fn parse(url: &str) -> io::Result<Self> {
        let value = url
            .strip_prefix("http://")
            .ok_or_else(|| invalid("URL must use http"))?;
        let host = value.strip_suffix('/').unwrap_or(value);
        let addr = if let Some(port) = host.strip_prefix("localhost:") {
            SocketAddr::from((
                Ipv4Addr::LOCALHOST,
                port.parse::<u16>().map_err(|_| invalid("invalid port"))?,
            ))
        } else if host == "localhost" {
            SocketAddr::from((Ipv4Addr::LOCALHOST, 80))
        } else if let Ok(addr) = host.parse::<SocketAddr>() {
            addr
        } else {
            SocketAddr::new(
                host.parse::<IpAddr>()
                    .map_err(|_| invalid("invalid local URL"))?,
                80,
            )
        };
        if !addr.ip().is_loopback() || addr.port() == 0 {
            return Err(invalid("URL must point to a local address"));
        }
        Ok(Self {
            addr,
            host: if host.starts_with("localhost") {
                format!("localhost:{}", addr.port())
            } else {
                addr.to_string()
            },
        })
    }
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub struct Client {
    endpoint: Endpoint,
    key: Option<String>,
}
impl Client {
    pub fn new(endpoint: Endpoint, key: Option<String>) -> io::Result<Self> {
        if key
            .as_ref()
            .is_some_and(|value| value.is_empty() || !value.bytes().all(|b| (33..127).contains(&b)))
        {
            return Err(invalid("invalid API key format"));
        }
        Ok(Self { endpoint, key })
    }
    pub fn request(
        &self,
        path: &str,
        json: Option<&Value>,
        connected: impl FnOnce(&TcpStream) -> io::Result<()>,
    ) -> io::Result<Body> {
        if !matches!(
            path,
            "/health" | "/metrics" | "/metrics?timeline=1" | "/v1/models" | "/v1/chat/completions" | "/x/models/load" | "/x/models/path"
        ) {
            return Err(invalid("invalid API path"));
        }
        let mut socket = TcpStream::connect_timeout(&self.endpoint.addr, Duration::from_secs(2))?;
        socket.set_read_timeout(Some(Duration::from_secs(30)))?;
        socket.set_write_timeout(Some(Duration::from_secs(5)))?;
        connected(&socket)?;
        let method = if json.is_some() { "POST" } else { "GET" };
        write!(
            socket,
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
            self.endpoint.host
        )?;
        if let Some(key) = &self.key {
            write!(socket, "Authorization: Bearer {key}\r\n")?;
        }
        if let Some(json) = json {
            let bytes = serde_json::to_vec(json)?;
            write!(
                socket,
                "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                bytes.len()
            )?;
            socket.write_all(&bytes)?;
        } else {
            socket.write_all(b"\r\n")?;
        }
        Body::read_headers(BufReader::new(socket))
    }
    pub fn get(&self, path: &str) -> io::Result<Value> {
        let body = self.request(path, None, |_| Ok(()))?;
        body.json()
    }
    fn tell(&self, path: &str, json: &Value) -> io::Result<()> {
        let body = self.request(path, Some(json), |_| Ok(()))?;
        if (200..300).contains(&body.status) {
            Ok(())
        } else if body.status == 409 {
            // Something is still in progress: worth asking again.
            Err(io::Error::new(io::ErrorKind::WouldBlock, refusal(body)))
        } else {
            Err(refusal(body))
        }
    }
    /// Asks for another model; the server answers at once and loads it afterwards.
    pub fn load(&self, model: &str) -> io::Result<()> {
        self.tell("/x/models/load", &serde_json::json!({"model": model}))
    }
    /// Tells where the files of a model are, for its next loading.
    pub fn set_folder(&self, model: &str, folder: &str) -> io::Result<()> {
        self.tell("/x/models/path", &serde_json::json!({"model": model, "path": folder}))
    }
}
/// The reason given by the server, else the status.
fn refusal(body: Body) -> io::Error {
    let status = body.status;
    let mut bytes = Vec::new();
    let _ = body.take(1 << 16).read_to_end(&mut bytes);
    let answer: Value = serde_json::from_slice(&bytes).unwrap_or_default();
    match answer["error"]["message"].as_str() {
        Some(text) => io::Error::other(text.to_owned()),
        None => io::Error::other(format!("HTTP {status}")),
    }
}
/// The loaded model of an answer of `/v1/models`, else the first one.
pub fn loaded_model(models: &Value) -> Option<&str> {
    let all = models["data"].as_array()?;
    all.iter().find(|m| m["x_loaded"] == true).or_else(|| all.first())?["id"].as_str()
}
fn line(reader: &mut impl BufRead, limit: u64) -> io::Result<String> {
    let mut buffer = Vec::new();
    if reader.take(limit + 1).read_until(b'\n', &mut buffer)? as u64 > limit
        || !buffer.ends_with(b"\r\n")
    {
        return Err(invalid("invalid HTTP line"));
    }
    buffer.truncate(buffer.len() - 2);
    String::from_utf8(buffer).map_err(|_| invalid("invalid HTTP encoding"))
}

enum Framing {
    Close,
    Length(u64),
    Chunked {
        left: u64,
        delimiter: bool,
        done: bool,
    },
}
pub struct Body {
    reader: BufReader<TcpStream>,
    framing: Framing,
    pub status: u16,
}
impl Body {
    fn read_headers(mut reader: BufReader<TcpStream>) -> io::Result<Self> {
        let mut budget = 65536;
        loop {
            let first = line(&mut reader, budget)?;
            budget -= first.len() as u64 + 2;
            let status = first
                .strip_prefix("HTTP/1.1 ")
                .or_else(|| first.strip_prefix("HTTP/1.0 "))
                .and_then(|v| v.split(' ').next())
                .and_then(|v| v.parse::<u16>().ok())
                .ok_or_else(|| invalid("invalid status line"))?;
            let mut chunked = false;
            let mut length = None;
            loop {
                let header = line(&mut reader, budget)?;
                budget -= header.len() as u64 + 2;
                if header.is_empty() {
                    break;
                }
                let (name, value) = header
                    .split_once(':')
                    .ok_or_else(|| invalid("invalid response header"))?;
                if name.eq_ignore_ascii_case("transfer-encoding") {
                    if chunked || !value.trim().eq_ignore_ascii_case("chunked") {
                        return Err(invalid("invalid transfer encoding"));
                    }
                    chunked = true;
                }
                if name.eq_ignore_ascii_case("content-length") {
                    if length.is_some() {
                        return Err(invalid("duplicate content length"));
                    }
                    length = Some(
                        value
                            .trim()
                            .parse()
                            .map_err(|_| invalid("invalid content length"))?,
                    );
                }
            }
            if (100..200).contains(&status) && status != 101 {
                continue;
            }
            let framing = match (chunked, length) {
                (true, Some(_)) => return Err(invalid("ambiguous response framing")),
                (true, None) => Framing::Chunked {
                    left: 0,
                    delimiter: false,
                    done: false,
                },
                (false, Some(length)) => Framing::Length(length),
                _ => Framing::Close,
            };
            return Ok(Self {
                reader,
                framing,
                status,
            });
        }
    }
    pub fn json(self) -> io::Result<Value> {
        let status = self.status;
        let mut bytes = Vec::new();
        self.take(4 << 20).read_to_end(&mut bytes)?;
        if bytes.len() == 4 << 20 {
            return Err(invalid("JSON response too large"));
        }
        if !(200..300).contains(&status) {
            return Err(io::Error::other(format!("HTTP {status}")));
        }
        Ok(serde_json::from_slice(&bytes)?)
    }
    pub fn events(mut self, mut callback: impl FnMut(StreamEvent)) -> io::Result<()> {
        if self.status != 200 {
            return Err(io::Error::other(format!("HTTP {}", self.status)));
        }
        let mut parser = Sse::default();
        let mut buffer = [0; 8192];
        while !parser.done {
            let count = self.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            parser.feed(&buffer[..count], &mut callback)?;
        }
        parser.finish()
    }
}
impl Read for Body {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let left = match &mut self.framing {
            Framing::Close => return self.reader.read(out),
            Framing::Length(left) => left,
            Framing::Chunked {
                left,
                delimiter,
                done,
            } => {
                if *done {
                    return Ok(0);
                }
                if *left == 0 {
                    if *delimiter {
                        let mut end = [0; 2];
                        self.reader.read_exact(&mut end)?;
                        if end != *b"\r\n" {
                            return Err(invalid("invalid chunk terminator"));
                        }
                    }
                    let size = line(&mut self.reader, 4096)?;
                    *left = u64::from_str_radix(size.split(';').next().unwrap_or_default(), 16)
                        .map_err(|_| invalid("invalid chunk size"))?;
                    if *left == 0 {
                        let mut budget = 65536;
                        loop {
                            let trailer = line(&mut self.reader, budget)?;
                            budget -= trailer.len() as u64 + 2;
                            if trailer.is_empty() {
                                break;
                            }
                        }
                        *done = true;
                        return Ok(0);
                    }
                    *delimiter = true;
                }
                left
            }
        };
        if *left == 0 {
            return Ok(0);
        }
        let limit = (*left).min(out.len() as u64) as usize;
        let n = self.reader.read(&mut out[..limit])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "incomplete HTTP body",
            ));
        }
        *left -= n as u64;
        Ok(n)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum StreamEvent {
    Content(String),
    Reasoning(String),
    Done,
}
#[derive(Default)]
pub struct Sse {
    line: Vec<u8>,
    data: Vec<u8>,
    done: bool,
}
impl Sse {
    pub fn feed(&mut self, bytes: &[u8], mut emit: impl FnMut(StreamEvent)) -> io::Result<()> {
        for &byte in bytes {
            if self.done {
                break;
            }
            if byte != b'\n' {
                if self.line.len() >= 1 << 20 {
                    return Err(invalid("SSE line too large"));
                }
                self.line.push(byte);
                continue;
            }
            let line = self.line.strip_suffix(b"\r").unwrap_or(&self.line);
            if line.is_empty() && !self.data.is_empty() {
                self.data.pop();
                if self.data == b"[DONE]" {
                    self.done = true;
                    emit(StreamEvent::Done);
                } else {
                    let event: Value = serde_json::from_slice(&self.data)?;
                    if let Some(err) = event.get("error") {
                        return Err(io::Error::other(match err["code"].as_str() {
                            Some("internal_error") => {
                                "Le moteur a rencontré une erreur. Le détail est dans \
                                 %LOCALAPPDATA%\\KrollEngine\\engine.log. Si la question suivante \
                                 échoue aussi, relance le programme."
                                    .into()
                            }
                            Some("context_length_exceeded") => {
                                "La discussion dépasse la longueur maximale. Commence une nouvelle \
                                 discussion."
                                    .into()
                            }
                            code => format!("Erreur du serveur : {}", code.unwrap_or("inconnue")),
                        }));
                    }
                    if let Some(delta) = event["choices"][0].get("delta") {
                        if let Some(text) = delta["reasoning_content"].as_str() {
                            emit(StreamEvent::Reasoning(text.into()));
                        }
                        if let Some(text) = delta["content"].as_str() {
                            emit(StreamEvent::Content(text.into()));
                        }
                    }
                }
                self.data.clear();
            } else if let Some(data) = line.strip_prefix(b"data:") {
                self.data
                    .extend_from_slice(data.strip_prefix(b" ").unwrap_or(data));
                self.data.push(b'\n');
                if self.data.len() > 1 << 20 {
                    return Err(invalid("SSE event too large"));
                }
            }
            self.line.clear();
        }
        Ok(())
    }
    pub fn finish(&self) -> io::Result<()> {
        if self.done {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "missing [DONE]",
            ))
        }
    }
}
