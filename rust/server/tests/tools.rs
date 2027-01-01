//! Tool calls over HTTP, with an engine that answers from a script.
use eng_server::*;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};

struct Script {
    events: Vec<Event>,
    reason: FinishReason,
    seen: Mutex<Option<GenerateRequest>>,
}
impl Engine for Script {
    fn model_id(&self) -> String {
        "test".into()
    }
    fn metrics(&self) -> Metrics {
        serde_json::from_value(
            json!({"state":"idle","mode":"exact","context_tokens":0,"context_max":131072}),
        )
        .unwrap()
    }
    fn tools(&self) -> bool {
        true
    }
    fn generate(
        &self,
        r: &GenerateRequest,
        sink: &mut dyn FnMut(Event) -> Flow,
    ) -> Result<Finish, EngineError> {
        *self.seen.lock().unwrap() = Some(r.clone());
        for event in &self.events {
            if sink(event.clone()) == Flow::Stop {
                break;
            }
        }
        Ok(Finish {
            reason: self.reason,
            prompt_tokens: 1,
            completion_tokens: 1,
        })
    }
}
fn two_calls() -> Vec<Event> {
    vec![
        Event::Reasoning("r".into()),
        Event::Content("Voyons".into()),
        Event::ToolCall("meteo".into()),
        Event::ToolArguments("{\"ville\":".into()),
        Event::ToolArguments("\"FIN\"}".into()),
        Event::ToolCall("heure".into()),
        Event::ToolArguments("{}".into()),
    ]
}
fn start(events: Vec<Event>, reason: FinishReason) -> (Server, Arc<Script>) {
    let engine = Arc::new(Script {
        events,
        reason,
        seen: Mutex::new(None),
    });
    let config = ServerConfig {
        addr: ([127, 0, 0, 1], 0).into(),
        ..Default::default()
    };
    let server = Server::start(config, Arc::clone(&engine) as Arc<dyn Engine>).unwrap();
    (server, engine)
}
fn send(server: &Server, line: &str, body: &str) -> (u16, String) {
    let mut tcp = TcpStream::connect(server.local_addr()).unwrap();
    write!(
        tcp,
        "{line} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        server.local_addr(),
        body.len()
    )
    .unwrap();
    let mut answer = String::new();
    tcp.read_to_string(&mut answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    (head[9..12].parse().unwrap(), body.into())
}
fn post(server: &Server, body: &Value) -> (u16, String) {
    send(server, "POST /v1/chat/completions", &body.to_string())
}
fn request() -> Value {
    json!({"model":"test","messages":[{"role":"user","content":"x"}],
        "tools":[{"type":"function","function":{"name":"meteo","description":"d","parameters":{"type":"object","properties":{"z":{},"a":{}}}}}]})
}
fn chunks(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|l| *l != "[DONE]")
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn whole_answer() {
    let (server, engine) = start(two_calls(), FinishReason::Stop);
    let mut body = request();
    // A stop text never cuts the arguments. null stands for a field left out.
    body["stop"] = json!(["FIN"]);
    body["seed"] = Value::Null;
    body["reasoning_effort"] = json!("medium");
    let (status, reply) = post(&server, &body);
    assert_eq!(status, 200, "{reply}");
    let reply: Value = serde_json::from_str(&reply).unwrap();
    let choice = &reply["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "Voyons");
    let calls = choice["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(
        calls[0]["function"],
        json!({"name":"meteo","arguments":"{\"ville\":\"FIN\"}"})
    );
    assert_eq!(
        calls[1]["function"],
        json!({"name":"heure","arguments":"{}"})
    );
    let id = |i: usize| calls[i]["id"].as_str().unwrap().to_owned();
    assert!(id(0).starts_with("call_") && id(0).len() >= 22 && id(0) != id(1));
    let seen = engine.seen.lock().unwrap().take().unwrap();
    assert_eq!(seen.reasoning_effort, Some(75));
    // The schema reaches the model in the order it was written.
    assert!(seen.tools[0].to_string().contains(r#"{"z":{},"a":{}}"#));
}
#[test]
fn no_text_gives_null_content() {
    let (server, _) = start(two_calls().split_off(2), FinishReason::Stop);
    let reply: Value = serde_json::from_str(&post(&server, &request()).1).unwrap();
    assert!(reply["choices"][0]["message"]["content"].is_null());
}
#[test]
fn stream() {
    let (server, _) = start(two_calls(), FinishReason::Stop);
    let mut body = request();
    body["stream"] = json!(true);
    let (status, reply) = post(&server, &body);
    assert_eq!(status, 200);
    let chunks = chunks(&reply);
    let deltas: Vec<_> = chunks
        .iter()
        .flat_map(|c| {
            c["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    let part = |i: usize| (deltas[i]["index"].as_u64().unwrap(), &deltas[i]["function"]);
    assert_eq!(deltas.len(), 5);
    assert_eq!(part(0), (0, &json!({"name":"meteo","arguments":""})));
    assert_eq!(part(1), (0, &json!({"arguments":"{\"ville\":"})));
    assert_eq!(part(3), (1, &json!({"name":"heure","arguments":""})));
    assert_eq!(part(4), (1, &json!({"arguments":"{}"})));
    assert!(deltas[0]["id"].is_string() && deltas[1]["id"].is_null());
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );
}
#[test]
fn text_held_for_a_stop_comes_before_the_call() {
    let events = vec![Event::Content("a F".into()), Event::ToolCall("f".into())];
    let (server, _) = start(events, FinishReason::Stop);
    let mut body = request();
    body["stop"] = json!("FIN");
    body["stream"] = json!(true);
    let reply = post(&server, &body).1;
    let place = |s: &str| reply.find(s).unwrap_or_else(|| panic!("{s}: {reply}"));
    assert!(place(r#"{"content":"F"}"#) < place(r#""name":"f""#));
}
#[test]
fn cut_by_the_token_limit() {
    let (server, _) = start(two_calls(), FinishReason::Length);
    let reply: Value = serde_json::from_str(&post(&server, &request()).1).unwrap();
    assert_eq!(reply["choices"][0]["finish_reason"], "length");
}
#[test]
fn whole_conversation_reaches_the_engine() {
    let (server, engine) = start(vec![Event::Content("ok".into())], FinishReason::Stop);
    let mut body = request();
    body["messages"] = json!([
        {"role":"user","content":"x"},
        {"role":"assistant","content":null,"reasoning_content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"meteo","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"a","content":"pluie"}]);
    let (status, reply) = post(&server, &body);
    assert_eq!(status, 200, "{reply}");
    assert!(reply.contains(r#""finish_reason":"stop""#) && !reply.contains("tool_calls"));
    let seen = engine.seen.lock().unwrap().take().unwrap();
    assert_eq!(seen.messages[1].tool_calls[0].name, "meteo");
    assert_eq!(seen.messages[2].role, Role::Tool);
    assert_eq!(seen.messages[2].tool_call_id.as_deref(), Some("a"));
}
#[test]
fn choices_and_refusals() {
    let (server, engine) = start(vec![Event::Content("ok".into())], FinishReason::Stop);
    for (field, value, shown) in [
        ("tool_choice", json!("auto"), 1),
        ("tool_choice", json!("none"), 0),
        ("parallel_tool_calls", json!(true), 1),
        ("tools", json!([]), 0),
    ] {
        let mut body = request();
        body[field] = value;
        assert_eq!(post(&server, &body).0, 200, "{field}");
        let seen = engine.seen.lock().unwrap().take().unwrap();
        assert_eq!(seen.tools.len(), shown, "{field}");
    }
    let call = |function: Value| json!([{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":function}]}]);
    for (field, value) in [
        ("tool_choice", json!("required")),
        (
            "tool_choice",
            json!({"type":"function","function":{"name":"meteo"}}),
        ),
        ("parallel_tool_calls", json!(false)),
        ("functions", json!([])),
        ("tools", json!({})),
        (
            "tools",
            json!([{"type":"function","function":{"name":" "}}]),
        ),
        (
            "tools",
            json!([{"type":"function","function":{"name":"f","parameters":[]}}]),
        ),
        ("messages", json!([{"role":"tool","content":"x"}])),
        ("messages", json!([{"role":"assistant","content":null}])),
        (
            "messages",
            json!([{"role":"user","content":"x","tool_calls":[]}]),
        ),
        ("messages", call(json!({"name":"f"}))),
        ("messages", call(json!({"arguments":"{}"}))),
    ] {
        let mut body = request();
        body[field] = value;
        let (status, reply) = post(&server, &body);
        assert_eq!(status, 400, "{field}: {body} {reply}");
        assert!(engine.seen.lock().unwrap().is_none());
    }
}
#[test]
fn the_list_of_models_gives_the_context() {
    let (server, _) = start(vec![], FinishReason::Stop);
    let reply = send(&server, "GET /v1/models", "").1;
    let reply: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["data"][0]["context_length"], 131072);
}
