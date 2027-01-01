fn main() {
    println!("cargo:rerun-if-changed=app.manifest");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        let path = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
            .join("app.manifest");
        println!("cargo:rustc-link-arg-bin=eng-ui=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-bin=eng-ui=/MANIFESTINPUT:{}",
            path.display()
        );
    }
}
