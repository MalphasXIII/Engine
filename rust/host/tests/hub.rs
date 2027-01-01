#![cfg(windows)]
use eng_host::{Hub, HubConfig, HubEngine};
use eng_server::{Change, Engine, State};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn until(engine: &dyn Engine, state: State) {
    let start = Instant::now();
    while engine.metrics().state != state {
        assert!(start.elapsed() < Duration::from_secs(10), "never {state:?}");
        std::thread::sleep(Duration::from_millis(2));
    }
}
/// Two engines of the test DLL, one in memory at a time.
#[test]
#[ignore = "requires building testcore and passing ENG_TESTCORE_DLL"]
fn changes_of_engine_and_folder() {
    let dll = PathBuf::from(std::env::var_os("ENG_TESTCORE_DLL").expect("path of the test DLL"));
    let dir = std::env::temp_dir().join(format!("eng-hub-test-{}", std::process::id()));
    for (folder, file) in [
        ("a", "slow.gguf"),
        ("b", "slow-b.gguf"),
        ("c", "slow-b.gguf"),
        ("d", "load-error.gguf"),
    ] {
        std::fs::create_dir_all(dir.join(folder)).unwrap();
        std::fs::write(dir.join(folder).join(file), b"model").unwrap();
    }
    std::fs::write(dir.join("c").join("draft.gguf"), b"draft").unwrap();
    std::fs::write(dir.join("b").join("draft.gguf"), b"draft").unwrap();
    let file = dir.join("engine.json");
    let engine = |model: &str, draft: Option<&str>| serde_json::json!({"core":dll,"model":model,"draft":draft,"default_mode":"exact"});
    let config = serde_json::json!({"version":2,"listen":"127.0.0.1:0","active":"one","engines":{
        "one":engine("a/slow.gguf", None),"two":engine("b/slow-b.gguf", Some("b/draft.gguf")),"bad":engine("d/load-error.gguf", None)}});
    std::fs::write(&file, config.to_string()).unwrap();
    let hub = Hub::start(
        &file,
        Path::new("."),
        HubConfig::load(&file).unwrap().unwrap(),
    );
    let app = HubEngine(Arc::clone(&hub));
    assert_eq!(app.metrics().state, State::Loading);
    assert_eq!(app.load("two"), Err(Change::Busy));
    until(&app, State::Idle);
    assert_eq!(
        (app.model_id().as_str(), app.engine().as_deref()),
        ("one", Some("one"))
    );
    assert_eq!(app.load("nobody"), Err(Change::Unknown));
    let loaded = || {
        app.models()
            .iter()
            .filter(|m| m.loaded)
            .map(|m| m.id.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(loaded(), ["one"]);

    app.load("two").unwrap();
    assert_eq!(
        (app.metrics().state, app.model_id().as_str()),
        (State::Loading, "two")
    );
    assert!(loaded().is_empty());
    until(&app, State::Idle);
    assert_eq!(loaded(), ["two"]);

    assert!(matches!(
        app.set_path("two", &dir.join("a")),
        Err(Change::Invalid(_))
    ));
    assert!(matches!(
        app.set_path("two", Path::new("c")),
        Err(Change::Invalid(_))
    ));
    app.set_path("two", &dir.join("c")).unwrap();
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    assert_eq!(
        saved["engines"]["two"]["model"],
        serde_json::json!(dir.join("c").join("slow-b.gguf"))
    );
    assert_eq!(
        saved["engines"]["two"]["draft"],
        serde_json::json!(dir.join("c").join("draft.gguf"))
    );

    let mut left = 200;
    while app.load("bad") == Err(Change::Busy) && left > 0 {
        left -= 1;
        std::thread::sleep(Duration::from_millis(5));
    }
    until(&app, State::Error);
    assert!(hub.error().is_some() && loaded().is_empty());
    let start = Instant::now();
    while app.load("one") == Err(Change::Busy) {
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(5));
    }
    until(&app, State::Idle);
    hub.stop();
    std::fs::remove_dir_all(dir).unwrap();
}
