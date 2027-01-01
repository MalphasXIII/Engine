use eng_tools::{
    ParseEnd, ParseEvent, StreamParser, ToolCall, UserBlock, parse_calls, parse_tools,
    render_calls, render_tools, render_user,
};
use serde_json::{Value, json};

fn fixtures() -> Vec<eng_tools::Tool> {
    parse_tools(&json!([{"type":"function","function":{"name":"get_weather","description":"Météo","parameters":{"type":"object"}}}])).unwrap()
}
fn flatten(segments: &[eng_tools::Segment]) -> String {
    segments.iter().map(|s| s.text.as_str()).collect()
}
fn collect(events: Vec<ParseEvent>) -> (String, Vec<(String, Value)>) {
    let mut content = String::new();
    let mut names = Vec::new();
    let mut args = Vec::<String>::new();
    let mut calls = Vec::new();
    for event in events {
        match event {
            ParseEvent::Content(text) => content.push_str(&text),
            ParseEvent::CallStart {
                name,
                namespace,
                index,
                ..
            } => {
                assert_eq!(names.len(), index);
                names.push(namespace.map_or_else(|| name.clone(), |ns| format!("{ns}::{name}")));
                args.push(String::new());
            }
            ParseEvent::Arguments { index, json } => args[index].push_str(&json),
            ParseEvent::CallEnd { index } => calls.push((
                names[index].clone(),
                serde_json::from_str(&args[index]).unwrap(),
            )),
        }
    }
    (content, calls)
}
#[test]
fn exact_render_and_segment_boundaries() {
    let call = ToolCall {
        id: "call-0".into(),
        namespace: None,
        name: "get_weather".into(),
        arguments: r#"{"location":"Beijing","days":3}"#.into(),
    };
    let rendered = render_calls(&[call]);
    assert_eq!(
        flatten(&rendered),
        concat!(
            "\n\n<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"get_weather\">\n",
            "<｜DSML｜ parameter name=\"location\" string=\"true\">Beijing</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        )
    );
    assert_eq!(rendered.iter().filter(|s| s.control).count(), 8);
    assert!(
        rendered
            .iter()
            .filter(|s| s.control)
            .all(|s| s.text == "｜DSML｜")
    );
    assert!(
        flatten(&render_tools(&fixtures()))
            .ends_with("tool name and parameter schemas to invoke tool calls.\n")
    );
}
#[test]
fn each_character_split_preserves_calls() {
    let calls = [ToolCall { id:"call-0".into(), namespace:None, name:"get_weather".into(),
        arguments:r#"{"valeur":"é🌞</｜DSML｜\n\u001f","grand":340282366920938463463374607431768211456,"exp":1e-05,"precis":1.0}"#.into() }];
    let wanted: Value = serde_json::from_str(&calls[0].arguments).unwrap();
    let mut fragments = render_calls(&calls);
    fragments[0].text.insert_str(0, "Texte 🌞");
    assert!(flatten(&fragments).contains("1e-05"));
    assert!(flatten(&fragments).contains("1.0"));
    for (index, fragment) in fragments.iter().enumerate() {
        if fragment.control {
            continue;
        }
        for cut in 0..=fragment.text.len() {
            if !fragment.text.is_char_boundary(cut) {
                continue;
            }
            let mut parser = StreamParser::new(&fixtures(), "x-");
            let mut events = Vec::new();
            for (i, part) in fragments.iter().enumerate() {
                if i == index {
                    events.extend(parser.push(&part.text[..cut], false));
                    events.extend(parser.push(&part.text[cut..], false));
                } else {
                    events.extend(parser.push(&part.text, part.control));
                }
            }
            let (tail, end) = parser.finish();
            events.extend(tail);
            assert_eq!(end, ParseEnd::Complete);
            assert_eq!(
                collect(events),
                (
                    "Texte 🌞".into(),
                    vec![("get_weather".into(), wanted.clone())]
                )
            );
        }
    }
}
#[test]
fn namespace_and_invalid_call() {
    let tools = parse_tools(&json!([{"type":"function","namespace":{"name":"local","description":"local tools"},
        "function":{"name":"local::read","description":"summary","namespace":"ignored","parameters":{}}}])).unwrap();
    assert_eq!(tools[0].namespace.as_deref(), Some("local"));
    assert_eq!(tools[0].name, "read");
    assert_eq!(tools[0].schema["description"], "local tools\nsummary");
    assert!(tools[0].schema.get("namespace").is_none());
    let wrong = json!([{"type":"function","namespace":"local","function":{"name":"other::read"}}]);
    assert_eq!(
        parse_tools(&wrong).unwrap_err().param,
        "tools[0].function.name"
    );
    let wrong = json!([{"id":"a","type":"function","function":{"name":"read","arguments":42}}]);
    assert_eq!(
        parse_calls(&wrong).unwrap_err().param,
        "tool_calls[0].function.arguments"
    );

    let calls = [
        ToolCall {
            id: "a".into(),
            namespace: None,
            name: "get_weather".into(),
            arguments: "{}".into(),
        },
        ToolCall {
            id: "b".into(),
            namespace: None,
            name: "unexpected".into(),
            arguments: "{}".into(),
        },
    ];
    let mut parser = StreamParser::new(&fixtures(), "check-");
    let mut events = Vec::new();
    for fragment in render_calls(&calls) {
        events.extend(parser.push(&fragment.text, fragment.control));
    }
    assert!(matches!(parser.finish().1, ParseEnd::Broken { .. }));
    assert_eq!(collect(events).1, vec![("get_weather".into(), json!({}))]);

    let blocks = [
        UserBlock::ToolResult {
            call_id: "b".into(),
            content: "second".into(),
        },
        UserBlock::Text("texte".into()),
        UserBlock::ToolResult {
            call_id: "a".into(),
            content: "premier".into(),
        },
    ];
    assert_eq!(
        flatten(&render_user(&blocks, &calls)),
        "<tool_result>premier</tool_result>\n\ntexte\n\n<tool_result>second</tool_result>"
    );
}
#[test]
fn invalid_json_and_plain_lookalikes() {
    let mut parser = StreamParser::new(&fixtures(), "x-");
    let plain = "\n\n<｜DSML｜ calls>";
    let mut output = parser.push(plain, false);
    output.extend(parser.finish().0);
    assert_eq!(collect(output).0, plain);
    let mut parser = StreamParser::new(&fixtures(), "x-");
    let mut events = Vec::new();
    for (text, control) in [
        ("\n\n<", false),
        ("｜DSML｜", true),
        (" calls>\n<", false),
        ("｜DSML｜", true),
        (" invoke name=\"get_weather\">\n<", false),
        ("｜DSML｜", true),
        (" parameter name=\"x\" string=\"false\">[1,]</", false),
        ("｜DSML｜", true),
        (" parameter>", false),
    ] {
        events.extend(parser.push(text, control));
    }
    assert!(matches!(parser.finish().1, ParseEnd::Broken { .. }));
    assert!(collect(events).1.is_empty());
}
#[test]
fn one_hundred_thousand_noisy_fragments() {
    let tools = fixtures();
    let alphabet = ["<", "</", "｜DSML｜", "🌞", "\n\n", ">", "x", "&"];
    let mut random = 17_u64;
    for _ in 0..100_000 {
        let mut parser = StreamParser::new(&tools, "rnd-");
        for _ in 0..9 {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let value = alphabet[(random >> 61) as usize];
            let _ = parser.push(value, value == "｜DSML｜" && random & 1 == 0);
        }
        let (_, end) = parser.finish();
        if let ParseEnd::Broken { raw, .. } = end {
            assert!(raw.len() <= 65536);
        }
    }
}
