use eng_fetch::{Manifest, safe_name};
use serde_json::json;

#[test]
fn windows_names() {
    for name in [
        "..",
        "foo..txt",
        "Aux.txt",
        "a.txt:stream",
        "a/b",
        "a\\b",
        "LPT1.exe",
        "COM².txt",
        "a.",
    ] {
        assert!(!safe_name(name), "{name}");
    }
    assert!(safe_name("modèle [1].gguf"));
}
#[test]
fn validation_leaves_invalid_manifest_files_untouched() {
    let temp = std::env::temp_dir().join(format!("eng-fetch-fixture-{}", std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    let manifest = temp.join("model.json");
    let mut data = json!({"version":1,"min_free_bytes":0,"files":[{"name":"extrait.bin",
        "url":"https://huggingface.co/example","size":5,"sha256":null,"directory":"model",
        "ranges":[{"offset":100,"size":2},{"offset":5,"size":3}],"copies":[]}]});
    std::fs::write(&manifest, data.to_string()).unwrap();
    let parsed = Manifest::load(&manifest).unwrap();
    assert_eq!(parsed.files[0].ranges.as_ref().unwrap()[0].offset, 100);
    data["files"][0]["size"] = json!(4);
    std::fs::write(&manifest, data.to_string()).unwrap();
    assert!(Manifest::load(&manifest).is_err());
    assert!(!temp.join("model").exists());
    std::fs::remove_file(manifest).unwrap();
    std::fs::remove_dir(temp).unwrap();
}
