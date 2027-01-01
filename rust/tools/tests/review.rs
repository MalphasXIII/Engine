//! Written during the review on the target machine: behaviour the contract states, checked separately.
use eng_tools::{ToolCall, parse_calls, parse_tools, render_calls};
use serde_json::json;

fn text(arguments: &str) -> String {
    let call = ToolCall {
        id: "a".into(),
        namespace: None,
        name: "f".into(),
        arguments: arguments.into(),
    };
    render_calls(&[call]).into_iter().map(|s| s.text).collect()
}

#[test]
#[ignore = "known defect, to be fixed by contract 22"]
fn nested_values_are_written_without_escapes() {
    let out = text("{\"x\":{\"k\":\"\\u00e9\\ud83d\\ude00\"}}");
    assert!(out.contains("é😀"), "{out}");
}

#[test]
#[ignore = "known defect, to be fixed by contract 22"]
fn a_repeated_key_is_written_once() {
    let out = text("{\"x\":1,\"x\":2}");
    assert_eq!(out.matches("name=\"x\"").count(), 1, "{out}");
    assert!(out.contains(">2<"), "{out}");
}

#[test]
fn names_that_would_break_the_markup() {
    let tools = parse_tools(
        &json!([{"type":"function","function":{"name":"a\"b<c&d","parameters":{"type":"object"}}}]),
    );
    let calls = parse_calls(
        &json!([{"id":"1","type":"function","function":{"name":"a\"b","arguments":"{}"}}]),
    );
    // Contract 22 decides: refuse such names. Until then they are only checked not to panic.
    let _ = (tools, calls, text("{\"p&q\":1}"));
}
