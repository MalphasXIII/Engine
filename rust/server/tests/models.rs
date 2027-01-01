//! Several models: /v1/models, /x/models/load and /x/models/path.
use eng_server::*;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;

struct Two;
impl Engine for Two {
    fn model_id(&self) -> String {
        "one".into()
    }
    fn metrics(&self) -> Metrics {
        let mut metrics = Metrics::empty(State::Idle, Mode::Exact);
        metrics.context_max = 131072;
        metrics
    }
    fn engine(&self) -> Option<String> {
        Some("nemo".into())
    }
    fn models(&self) -> Vec<ModelInfo> {
        let model = |id: &str, loaded, bytes| ModelInfo {
            id: id.into(),
            name: id.to_uppercase(),
            modes: vec![Mode::Exact],
            engine: "nemo".into(),
            loaded,
            path: "C:/models".into(),
            bytes,
        };
        vec![model("one", true, Some(7)), model("two", false, None)]
    }
    fn load(&self, id: &str) -> Result<(), Change> {
        match id {
            "one" => Ok(()),
            "two" => Err(Change::Busy),
            _ => Err(Change::Unknown),
        }
    }
    fn set_path(&self, _: &str, folder: &Path) -> Result<(), Change> {
        if folder == Path::new("C:/new") {
            Ok(())
        } else {
            Err(Change::Invalid("Ce dossier n'existe pas.".into()))
        }
    }
    fn generate(
        &self,
        _: &GenerateRequest,
        _: &mut dyn FnMut(Event) -> Flow,
    ) -> Result<Finish, EngineError> {
        Err(EngineError::NotReady)
    }
}
fn ask(method: &str, path: &str, kind: &str, body: &str) -> (u16, Value) {
    let config = ServerConfig {
        addr: ([127, 0, 0, 1], 0).into(),
        ..Default::default()
    };
    let server = Server::start(config, Arc::new(Two)).unwrap();
    let addr = server.local_addr();
    let mut tcp = TcpStream::connect(addr).unwrap();
    write!(tcp, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut answer = String::new();
    tcp.read_to_string(&mut answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    (status, serde_json::from_str(body).unwrap())
}
#[test]
fn every_model_is_listed() {
    let (status, reply) = ask("GET", "/v1/models", "text/plain", "");
    assert_eq!(status, 200);
    let (one, two) = (&reply["data"][0], &reply["data"][1]);
    assert_eq!(one["context_length"], 131072);
    assert_eq!(
        (&one["x_loaded"], &one["x_bytes"], &one["x_found"]),
        (&json!(true), &json!(7), &json!(true))
    );
    assert_eq!(
        (&two["x_loaded"], &two["x_found"], &two["x_engine"]),
        (&json!(false), &json!(false), &json!("nemo"))
    );
    assert!(two.get("context_length").is_none());
    assert_eq!(ask("GET", "/metrics", "text/plain", "").1["engine"], "nemo");
}
#[test]
fn a_model_is_loaded_or_the_reason_is_given() {
    let load = |body: &str| ask("POST", "/x/models/load", "application/json", body);
    assert_eq!(load(r#"{"model":"one"}"#).0, 202);
    assert_eq!(load(r#"{"model":"two"}"#).0, 409);
    assert_eq!(load(r#"{"model":"three"}"#).0, 404);
    assert_eq!(load("{}").0, 400);
    assert_eq!(ask("GET", "/x/models/load", "text/plain", "").0, 405);
    // A page of a browser cannot send this type without asking first.
    let simple = ask("POST", "/x/models/load", "text/plain", r#"{"model":"one"}"#);
    assert_eq!(simple.0, 415);
}
#[test]
fn a_folder_is_taken_or_the_reason_is_given() {
    let path = |body: &str| ask("POST", "/x/models/path", "application/json", body);
    assert_eq!(path(r#"{"model":"one","path":"C:/new"}"#).0, 200);
    let (status, reply) = path(r#"{"model":"one","path":"C:/none"}"#);
    assert_eq!(status, 400);
    assert_eq!(reply["error"]["message"], "Ce dossier n'existe pas.");
}
