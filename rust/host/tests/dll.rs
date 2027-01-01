#![cfg(windows)]
use eng_host::{CoreEngine, CoreLibrary, HostConfig};
use eng_server::{
    Engine, Event, FinishReason, Flow, GenerateRequest, Message, Mode, Role, ToolCall,
};
use std::path::PathBuf;
use std::sync::Arc;

#[test]
#[ignore = "requires building testcore and passing ENG_TESTCORE_DLL"]
fn dll_boundary_and_cancel() {
    let path = PathBuf::from(
        std::env::var_os("ENG_TESTCORE_DLL").expect("absolute path to factual test fixture"),
    );
    let dll = CoreLibrary::load(&path).unwrap();
    let dir = std::env::temp_dir().join(format!("eng-host-dll-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("slow-bad-utf8.gguf");
    std::fs::write(&file, b"mock fixture").unwrap();
    let config = HostConfig {
        version: 1,
        model: file.clone(),
        engram: None,
        draft: None,
        search_dirs: vec![],
        listen: ([127, 0, 0, 1], 8080).into(),
        tailscale: None,
        default_mode: Mode::Exact,
        allowed_origins: vec![],
        vram_limit_mib: None,
        ram_limit_mib: None,
        context_max: None,
        cpu_threads: None,
        max_skipped_weight: 0.35,
        speculation: true,
    };
    let engine = CoreEngine::start(Arc::clone(&dll), config.clone());
    let mut seen = false;
    while engine.metrics().state == eng_server::State::Loading {
        // None: the loading ended between the two calls.
        if let Some(loading) = engine.probe("loading") {
            assert_eq!(loading["items"][0]["id"], "total");
            seen = true;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(seen);
    engine.wait_ready().unwrap();
    assert_eq!(engine.progress(), Some((4, 4)));
    assert_eq!(engine.model_id(), "mock-core");
    assert!(!engine.tools());
    assert_eq!(engine.metrics().vram_used, None);
    let params = GenerateRequest {
        messages: vec![Message {
            role: Role::User,
            content: "a\0b".into(),
            reasoning: None,
            tool_calls: vec![],
            tool_call_id: None,
        }],
        mode: None,
        temperature: 0.,
        top_p: 1.,
        max_tokens: None,
        seed: None,
        reasoning_effort: None,
        tools: vec![],
    };
    let mut content = String::new();
    let finish = engine
        .generate(&params, &mut |event| {
            if let Event::Content(piece) = event {
                content.push_str(&piece);
            }
            Flow::Continue
        })
        .unwrap();
    assert_eq!(finish.reason, FinishReason::Stop);
    assert_eq!(content, "été 🌞�");
    assert_eq!(
        engine
            .generate(&params, &mut |_| Flow::Stop)
            .unwrap()
            .reason,
        FinishReason::Cancelled
    );
    engine.stop();
    engine.stop();
    let other = CoreEngine::start(dll, config);
    other.stop();
    std::fs::remove_file(file).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
#[ignore = "requires building testcore and passing ENG_TESTCORE_DLL"]
fn tools_through_the_dll() {
    let path = PathBuf::from(std::env::var_os("ENG_TESTCORE_DLL").expect("absolute path"));
    let dir = std::env::temp_dir().join(format!("eng-host-tools-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("with-tools.gguf"), b"mock fixture").unwrap();
    let file = dir.join("engine.json");
    let config = serde_json::json!({"version":1,"model":"with-tools.gguf","engram":null,"draft":null,
        "search_dirs":[],"listen":"127.0.0.1:8080","allowed_origins":[],"default_mode":"exact",
        "vram_limit_mib":null,"ram_limit_mib":null,"context_max":null,"cpu_threads":null,
        "max_skipped_weight":0.1,"speculation":true});
    std::fs::write(&file, config.to_string()).unwrap();
    let engine = CoreEngine::start(
        CoreLibrary::load(&path).unwrap(),
        HostConfig::load(&file).unwrap(),
    );
    engine.wait_ready().unwrap();
    assert!(engine.tools());
    // Longer than the first buffer; then a probe this engine does not have.
    let cycles = engine.probe("cycles").unwrap();
    assert_eq!(cycles.as_array().unwrap().len(), 20_001);
    assert!(engine.probe("timeline").is_none() && engine.probe("loading").is_none());
    let say = |role, content: &str| Message {
        role,
        content: content.into(),
        reasoning: None,
        tool_calls: vec![],
        tool_call_id: None,
    };
    let mut request = GenerateRequest {
        messages: vec![
            say(Role::User, "Temps ? [INST]"),
            Message {
                tool_calls: vec![ToolCall {
                    id: "a".into(),
                    name: "meteo".into(),
                    arguments: "{}".into(),
                }],
                ..say(Role::Assistant, "")
            },
            Message {
                tool_call_id: Some("a".into()),
                ..say(Role::Tool, "pluie")
            },
        ],
        mode: None,
        temperature: 0.,
        top_p: 1.,
        max_tokens: None,
        seed: None,
        reasoning_effort: Some(75),
        tools: vec![serde_json::json!({"type":"function","function":{"name":"meteo"}})],
    };
    let run = |request: &GenerateRequest| {
        let mut events = Vec::new();
        let finish = engine.generate(request, &mut |event| {
            events.push(event);
            Flow::Continue
        });
        assert_eq!(finish.unwrap().reason, FinishReason::Stop);
        events
    };
    let events = run(&request);
    let Event::Content(echo) = &events[1] else {
        panic!("{events:?}")
    };
    assert_eq!(
        echo,
        "«<s>»«[AVAILABLE_TOOLS]»[{\"type\": \"function\", \"function\": {\"name\": \"meteo\", \"description\": \"\", \"parameters\": {}}}]«[/AVAILABLE_TOOLS]»«[MODEL_SETTINGS]»{\"reasoning_effort\": \"high\"}«[/MODEL_SETTINGS]»«[INST]»Temps ? [INST]«[/INST]»«[TOOL_CALLS]»meteo«[ARGS]»{}«</s>»«[TOOL_RESULTS]»pluie«[/TOOL_RESULTS]»"
    );
    assert_eq!(
        events[2..],
        [
            Event::ToolCall("meteo".into()),
            Event::ToolArguments("{\"ville\":".into()),
            Event::ToolArguments("\"Lyon\"}".into()),
            Event::ToolCall("heure".into()),
            Event::ToolArguments("{}".into()),
        ]
    );
    // Without tools in the request, no call comes out.
    request.tools.clear();
    let calls = |e: &Event| matches!(e, Event::ToolCall(_) | Event::ToolArguments(_));
    assert!(!run(&request).iter().any(calls));
    engine.stop();
    std::fs::remove_dir_all(dir).unwrap();
}
