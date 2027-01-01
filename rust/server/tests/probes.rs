//! /metrics with the probes of the contract MOTEURS.
use eng_server::*;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};

struct Probed {
    state: &'static str,
    probes: Value,
    asked: Mutex<Vec<String>>,
}
impl Engine for Probed {
    fn model_id(&self) -> String {
        "test".into()
    }
    fn metrics(&self) -> Metrics {
        serde_json::from_value(
            json!({"state":self.state,"mode":"exact","context_tokens":0,"context_max":1}),
        )
        .unwrap()
    }
    fn probe(&self, name: &str) -> Option<Value> {
        self.asked.lock().unwrap().push(name.into());
        self.probes.get(name).cloned()
    }
    fn generate(
        &self,
        _: &GenerateRequest,
        _: &mut dyn FnMut(Event) -> Flow,
    ) -> Result<Finish, EngineError> {
        Err(EngineError::NotReady)
    }
}
fn metrics(state: &'static str, probes: Value, query: &str) -> (Value, Vec<String>) {
    let engine = Arc::new(Probed {
        state,
        probes,
        asked: Mutex::default(),
    });
    let config = ServerConfig {
        addr: ([127, 0, 0, 1], 0).into(),
        ..Default::default()
    };
    let server = Server::start(config, Arc::clone(&engine) as Arc<dyn Engine>).unwrap();
    let addr = server.local_addr();
    let mut tcp = TcpStream::connect(addr).unwrap();
    write!(
        tcp,
        "GET /metrics{query} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut answer = String::new();
    tcp.read_to_string(&mut answer).unwrap();
    let body = answer.split_once("\r\n\r\n").unwrap().1;
    let asked = engine.asked.lock().unwrap().clone();
    (serde_json::from_str(body).unwrap(), asked)
}
fn full() -> Value {
    json!({"probes":{"has":["cycles","timeline","loading"],"lacks":["ssd_read_bytes_per_s"]},
        "cycles":[{"n":1}],"timeline":{"tracks":[]},"loading":{"items":[{"id":"card","done":1,"total":2}]}})
}

#[test]
fn an_engine_without_probes_answers_as_before() {
    let (reply, _) = metrics("idle", json!({}), "?timeline=1");
    for key in ["probes", "cycles", "timeline", "loading"] {
        assert!(reply.get(key).is_none(), "{key}");
    }
    assert!(reply["ssd_read_bytes_per_s"].is_null() && reply.get("ssd_read_bytes_per_s").is_some());
}
#[test]
fn the_timeline_is_measured_only_when_watched() {
    let (reply, asked) = metrics("idle", full(), "");
    assert_eq!(reply["probes"], json!(["cycles", "timeline", "loading"]));
    assert_eq!(reply["cycles"], json!([{"n":1}]));
    assert_eq!(reply.get("timeline"), Some(&Value::Null));
    assert!(reply.get("loading").is_none() && reply.get("ssd_read_bytes_per_s").is_none());
    assert!(!asked.contains(&"timeline".to_owned()));
    let (reply, _) = metrics("idle", full(), "?a=b&timeline=1");
    assert_eq!(reply["timeline"], json!({"tracks":[]}));
}
#[test]
fn loading_shows_only_while_loading() {
    let (reply, _) = metrics("loading", full(), "");
    assert_eq!(
        reply["loading"],
        json!({"items":[{"id":"card","done":1,"total":2}],"model":"test"})
    );
}
