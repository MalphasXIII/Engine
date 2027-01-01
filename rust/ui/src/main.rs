#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(windows)]
mod native;
#[cfg(windows)]
mod paint;
#[cfg(windows)]
mod strings;

#[cfg(windows)]
fn main() {
    if let Err(error) = native::run() {
        native::startup_error(&error.to_string());
    }
}
#[cfg(not(windows))]
fn main() {
    eprintln!("Cette interface nécessite Windows.");
}
