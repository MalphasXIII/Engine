use eng_host::HostConfig;
use serde_json::json;
#[test]
fn paths_versions_and_bounds() {
    let root = std::env::temp_dir().join(format!("eng-host-fixture-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("model.gguf"), b"fixture").unwrap();
    let path = root.join("engine.json");
    let mut config = json!({"version":1,"model":"model.gguf","engram":null,"draft":null,"search_dirs":["."],
        "listen":"127.0.0.1:8080","allowed_origins":[],"default_mode":"exact","vram_limit_mib":1024,
        "ram_limit_mib":null,"context_max":1000,"cpu_threads":4,"max_skipped_weight":0.1,"speculation":true});
    std::fs::write(&path, config.to_string()).unwrap();
    assert_eq!(
        HostConfig::load(&path).unwrap().model,
        root.canonicalize().unwrap().join("model.gguf")
    );
    for (field, invalid) in [
        ("version", json!(2)),
        ("vram_limit_mib", json!(u64::MAX)),
        ("unknown", json!(true)),
        ("max_skipped_weight", json!(1.1)),
        ("tailscale", json!({"port":18080,"devices":[]})),
        ("tailscale", json!({"port":18080,"devices":["192.168.0.3"]})),
    ] {
        let old = config.get(field).cloned();
        config[field] = invalid;
        std::fs::write(&path, config.to_string()).unwrap();
        assert!(HostConfig::load(&path).is_err());
        if let Some(old) = old {
            config[field] = old;
        } else {
            config.as_object_mut().unwrap().remove(field);
        }
    }
    config["tailscale"] = json!({"port":18080,"devices":["100.100.0.5"]});
    std::fs::write(&path, config.to_string()).unwrap();
    assert_eq!(
        HostConfig::load(&path).unwrap().tailscale.unwrap().port,
        18080
    );
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(root.join("model.gguf")).unwrap();
    std::fs::remove_dir(root).unwrap();
}
