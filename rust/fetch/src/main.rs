use eng_fetch::{Manifest, execute};
use std::path::Path;
#[cfg(windows)]
fn install_handler() -> std::io::Result<()> {
    use std::sync::atomic::Ordering;
    use windows::Win32::Foundation::BOOL;
    use windows::Win32::System::Console::SetConsoleCtrlHandler;
    unsafe extern "system" fn handler(reason: u32) -> BOOL {
        if !matches!(reason, 0 | 1 | 2 | 5 | 6) {
            return BOOL(0);
        }
        if eng_fetch::INTERRUPTED.swap(true, Ordering::AcqRel) {
            std::process::exit(130);
        }
        BOOL(1)
    }
    // SAFETY: this callback has static lifetime and uses only atomic state.
    unsafe { SetConsoleCtrlHandler(Some(handler), true) }.map_err(std::io::Error::other)?;
    std::thread::spawn(|| {
        loop {
            if eng_fetch::INTERRUPTED.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_secs(2));
                std::process::exit(130);
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    });
    Ok(())
}
#[cfg(not(windows))]
fn install_handler() -> std::io::Result<()> {
    Ok(())
}
fn main_code() -> std::io::Result<i32> {
    let mut args = std::env::args().skip(1);
    let Some(command) = args.next() else {
        return Ok(2);
    };
    if !matches!(command.as_str(), "get" | "verify" | "copy" | "plan") {
        return Ok(2);
    }
    let (mut manifest, mut only, mut connections, mut json) = (None, Vec::new(), 4, false);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--manifest" => manifest = args.next(),
            "--connections" if command == "get" => {
                let Some(n) = args.next().and_then(|n| n.parse::<usize>().ok()) else {
                    return Ok(2);
                };
                connections = n;
            }
            "--only" if command != "plan" => {
                let Some(name) = args.next() else {
                    return Ok(2);
                };
                only.push(name);
            }
            "--json" if command != "plan" => json = true,
            _ => return Ok(2),
        }
    }
    let Some(manifest) = manifest else {
        return Ok(2);
    };
    install_handler()?;
    let files = Manifest::load(Path::new(&manifest))?;
    Ok(if execute(files, &command, &only, connections, json)? {
        0
    } else {
        1
    })
}
fn main() {
    let code = match main_code() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("{error}");
            match error.kind() {
                std::io::ErrorKind::InvalidInput => 2,
                std::io::ErrorKind::StorageFull => 3,
                std::io::ErrorKind::Interrupted => 130,
                _ => 1,
            }
        }
    };
    std::process::exit(code);
}
