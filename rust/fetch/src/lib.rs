#[path = "../../common/digest.rs"]
mod digest;
mod net;
use digest::{Digest, sha256};
use net::Url;
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub static INTERRUPTED: AtomicBool = AtomicBool::new(false);
const SEGMENT: u64 = 8 << 20;
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Range {
    pub offset: u64,
    pub size: u64,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub sha256: Option<String>,
    pub directory: PathBuf,
    #[serde(default)]
    pub copies: Vec<PathBuf>,
    pub ranges: Option<Vec<Range>>,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub version: u32,
    pub min_free_bytes: u64,
    pub files: Vec<Entry>,
}
fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
pub fn safe_name(name: &str) -> bool {
    if name.is_empty()
        || name.contains("..")
        || name.ends_with(['.', ' '])
        || name.chars().any(|c| c < ' ' || "<>:\"/\\|?*".contains(c))
    {
        return false;
    }
    let base = name
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end()
        .to_ascii_uppercase();
    !(matches!(
        base.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || ["COM", "LPT"].iter().any(|p| {
        base.strip_prefix(p).is_some_and(|s| {
            matches!(
                s,
                "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        })
    }))
}
impl Manifest {
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut manifest: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        let base = path.canonicalize()?;
        let base = base
            .parent()
            .ok_or_else(|| invalid("Dossier du manifeste absent"))?;
        let mut paths = std::collections::BTreeSet::new();
        let mut names = std::collections::BTreeSet::new();
        if manifest.version != 1 || manifest.files.is_empty() {
            return Err(invalid("Version ou liste de fichiers invalide"));
        }
        for file in &mut manifest.files {
            if !safe_name(&file.name) || !names.insert(file.name.to_lowercase()) {
                return Err(invalid("Nom de fichier dangereux ou répété"));
            }
            Url::parse(&file.url)?;
            if file
                .sha256
                .as_ref()
                .is_some_and(|sha| sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                return Err(invalid("Empreinte invalide"));
            }
            if let Some(ranges) = &file.ranges {
                let sum = ranges.iter().try_fold(0_u64, |sum, r| {
                    if r.size == 0 || r.offset.checked_add(r.size).is_none() {
                        None
                    } else {
                        sum.checked_add(r.size)
                    }
                });
                if sum != Some(file.size) || ranges.is_empty() {
                    return Err(invalid("Plages de téléchargement invalides"));
                }
            }
            for dir in std::iter::once(&mut file.directory).chain(file.copies.iter_mut()) {
                if dir.as_os_str().is_empty() {
                    return Err(invalid("Dossier vide"));
                }
                if dir.is_relative() {
                    *dir = base.join(&*dir);
                }
                if dir
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir))
                {
                    return Err(invalid("Dossier avec remontée interdite"));
                }
                for name in [
                    &file.name,
                    &format!("{}.part", file.name),
                    &format!("{}.part.json", file.name),
                    &format!("{}.part.json.tmp", file.name),
                    &format!("{}.part.lock", file.name),
                ] {
                    if !paths.insert(dir.join(name).to_string_lossy().to_lowercase()) {
                        return Err(invalid("Chemins du manifeste en conflit"));
                    }
                }
            }
        }
        Ok(manifest)
    }
}
pub fn check_cancel() -> io::Result<()> {
    if INTERRUPTED.load(Ordering::Acquire) {
        Err(io::Error::new(io::ErrorKind::Interrupted, "Interrompu"))
    } else {
        Ok(())
    }
}
#[cfg(windows)]
fn free_space(dir: &Path) -> io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let base = dir
        .ancestors()
        .find(|p| p.is_dir())
        .ok_or_else(|| invalid("Disque introuvable"))?;
    let wide: Vec<_> = base.as_os_str().encode_wide().chain([0]).collect();
    if wide[..wide.len() - 1].contains(&0) {
        return Err(invalid("Chemin invalide"));
    }
    let mut free = 0;
    // SAFETY: the terminated wide path and valid output storage live through the call.
    unsafe {
        GetDiskFreeSpaceExW(
            windows::core::PCWSTR(wide.as_ptr()),
            Some(&mut free),
            None,
            None,
        )
    }
    .map_err(io::Error::other)?;
    Ok(free)
}
#[cfg(not(windows))]
fn free_space(_: &Path) -> io::Result<u64> {
    Ok(u64::MAX)
}
fn check_space(dir: &Path, required: u64, reserve: u64) -> io::Result<()> {
    if free_space(dir)? < required.saturating_add(reserve) {
        return Err(io::Error::new(
            io::ErrorKind::StorageFull,
            "Place disponible insuffisante",
        ));
    }
    Ok(())
}
fn plain(path: &Path) -> io::Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if !meta.file_type().is_file() || meta.file_type().is_symlink() => {
            Err(invalid("Fichier irrégulier refusé"))
        }
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}
#[derive(Serialize, Deserialize)]
struct Journal {
    entry: Entry,
    written: u64,
    reset: bool,
}
struct Progress<'a> {
    entry: &'a Entry,
    json: bool,
    last: Instant,
    start: Instant,
}
impl<'a> Progress<'a> {
    fn new(entry: &'a Entry, json: bool) -> Self {
        Self {
            entry,
            json,
            last: Instant::now(),
            start: Instant::now(),
        }
    }
    fn emit(&mut self, kind: &str, bytes: u64, message: Option<&str>) {
        if kind == "progress" {
            if self.last.elapsed() < Duration::from_millis(500) {
                return;
            }
            self.last = Instant::now();
        }
        if self.json {
            println!(
                "{}",
                serde_json::json!({"event":kind,"file":self.entry.name,"bytes":bytes,
                "total":self.entry.size,"bytes_per_s":bytes as f64/self.start.elapsed().as_secs_f64().max(0.001),"message":message})
            );
        } else if let Some(message) = message {
            println!("{}  {message}", self.entry.name);
        } else {
            println!("{}  {kind}  {bytes}/{}", self.entry.name, self.entry.size);
        }
    }
}
fn record(path: &Path, tmp: &Path, entry: &Entry, written: u64, reset: bool) -> io::Result<()> {
    plain(path)?;
    plain(tmp)?;
    let file = File::create(tmp)?;
    serde_json::to_writer(
        &file,
        &Journal {
            entry: entry.clone(),
            written,
            reset,
        },
    )?;
    file.sync_all()?;
    std::fs::rename(tmp, path)
}
fn content_range(
    response: &net::Response,
    start: u64,
    end: u64,
    size: Option<u64>,
) -> io::Result<u64> {
    let header = response
        .header("Content-Range")
        .ok_or_else(|| invalid("Content-Range absent"))?;
    let (interval, total) = header
        .strip_prefix("bytes ")
        .and_then(|h| h.split_once('/'))
        .ok_or_else(|| invalid("Content-Range invalide"))?;
    let total = total
        .parse::<u64>()
        .map_err(|_| invalid("Longueur totale absente"))?;
    if interval != format!("{start}-{end}") || end >= total || size.is_some_and(|n| n != total) {
        return Err(invalid("Content-Range incohérent"));
    }
    if response
        .header("Content-Length")
        .is_some_and(|s| s.parse::<u64>().ok() != Some(end - start + 1))
    {
        return Err(invalid("Content-Length incohérent"));
    }
    Ok(total)
}
fn request(url: &Url, range: Option<(u64, u64)>, token: Option<&str>) -> io::Result<net::Response> {
    let mut last = io::Error::other("Téléchargement interrompu");
    for attempt in 0..6 {
        check_cancel()?;
        let mut delay = 300_u64 << attempt;
        match net::get(url, range, token) {
            Ok(reply) if matches!(reply.status, 200 | 206) => return Ok(reply),
            Ok(reply) if matches!(reply.status, 408 | 429 | 500..=599) => {
                if let Some(seconds) = reply
                    .header("Retry-After")
                    .and_then(|h| h.parse::<u64>().ok())
                {
                    delay = delay.max(seconds.saturating_mul(1000));
                }
                last = io::Error::other(format!("HTTP {}", reply.status));
            }
            Ok(reply) => return Err(io::Error::other(format!("HTTP {}", reply.status))),
            Err(error) if error.kind() == io::ErrorKind::Unsupported => return Err(error),
            Err(error) => last = error,
        }
        if attempt == 5 {
            break;
        }
        let jitter = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .subsec_nanos()
            % 101;
        let total = Duration::from_millis(delay.saturating_add(u64::from(jitter)));
        let start = Instant::now();
        while start.elapsed() < total {
            check_cancel()?;
            std::thread::sleep(
                Duration::from_millis(50).min(total.saturating_sub(start.elapsed())),
            );
        }
    }
    Err(last)
}
fn span(entry: &Entry, written: u64) -> Option<(u64, u64)> {
    if written >= entry.size {
        return None;
    }
    if let Some(ranges) = &entry.ranges {
        let mut offset = written;
        for range in ranges {
            if offset < range.size {
                return Some((range.offset + offset, (range.size - offset).min(SEGMENT)));
            }
            offset -= range.size;
        }
        None
    } else {
        Some((written, (entry.size - written).min(SEGMENT)))
    }
}
fn piece(
    url: &Url,
    start: u64,
    len: u64,
    token: Option<&str>,
    total: Option<u64>,
) -> io::Result<Option<(Vec<u8>, u64)>> {
    for attempt in 0..6 {
        let reply = request(url, Some((start, start + len - 1)), token)?;
        if reply.status == 200 {
            return Ok(None);
        }
        let size = content_range(&reply, start, start + len - 1, total)?;
        let mut bytes = Vec::with_capacity(len as usize);
        let result = reply.take(len + 1).read_to_end(&mut bytes);
        if result.is_ok() && bytes.len() == len as usize {
            return Ok(Some((bytes, size)));
        }
        if attempt == 5 {
            return Err(invalid("Segment reçu à une taille incorrecte"));
        }
        check_cancel()?;
        std::thread::sleep(Duration::from_millis(100 << attempt));
    }
    Err(invalid("Segment incomplet"))
}
fn verified(path: &Path, file: &Entry) -> io::Result<(bool, String)> {
    plain(path)?;
    let input = File::open(path)?;
    if input.metadata()?.len() != file.size {
        return Err(invalid("Taille différente du manifeste"));
    }
    let actual = sha256(input)?;
    Ok((
        file.sha256
            .as_ref()
            .is_some_and(|expected| expected.eq_ignore_ascii_case(&actual)),
        actual,
    ))
}
fn get_one(
    entry: &Entry,
    reserve: u64,
    connections: usize,
    token: Option<&str>,
    progress: &mut Progress<'_>,
) -> io::Result<()> {
    let final_path = entry.directory.join(&entry.name);
    plain(&final_path)?;
    if final_path.metadata().is_ok_and(|m| m.len() == entry.size) {
        progress.emit("done", entry.size, Some("Présent, non revérifié"));
        return Ok(());
    }
    let part = entry.directory.join(format!("{}.part", entry.name));
    let journal = entry.directory.join(format!("{}.part.json", entry.name));
    let tmp = entry
        .directory
        .join(format!("{}.part.json.tmp", entry.name));
    plain(&part)?;
    plain(&journal)?;
    plain(&tmp)?;
    let existing = part.metadata().map_or(0, |m| m.len());
    let mut written = match std::fs::read(&journal) {
        Ok(data) => serde_json::from_slice::<Journal>(&data)
            .ok()
            .filter(|j| {
                j.entry == *entry && !j.reset && j.written <= existing && j.written <= entry.size
            })
            .map_or(0, |j| j.written),
        Err(e)
            if e.kind() == io::ErrorKind::NotFound
                && entry.ranges.is_none()
                && existing <= entry.size =>
        {
            existing
        }
        Err(_) => 0,
    };
    check_space(&entry.directory, entry.size - written, reserve)?;
    std::fs::create_dir_all(&entry.directory)?;
    let mut output = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&part)?;
    output.set_len(written)?;
    output.seek(SeekFrom::Start(written))?;
    record(&journal, &tmp, entry, written, false)?;
    let url = Url::parse(&entry.url)?;
    let mut total = entry.ranges.is_none().then_some(entry.size);
    let mut first_batch = true;
    while written < entry.size {
        check_cancel()?;
        let mut jobs = Vec::with_capacity(connections);
        let mut position = written;
        let concurrent = if first_batch { 1 } else { connections };
        first_batch = false;
        for _ in 0..concurrent {
            let Some((start, len)) = span(entry, position) else {
                break;
            };
            jobs.push((start, len));
            position += len;
        }
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .iter()
                .map(|&(start, len)| {
                    let url = &url;
                    scope.spawn(move || piece(url, start, len, token, total))
                })
                .collect();
            handles
                .into_iter()
                .map(|job| {
                    job.join()
                        .map_err(|_| io::Error::other("Travail de téléchargement interrompu"))?
                })
                .collect::<io::Result<Vec<_>>>()
        })?;
        if results.iter().any(Option::is_none) {
            progress.emit("retry", written, Some("Le serveur ignore Range, reprise en connexion unique"));
            if entry.ranges.is_some() {
                return Err(invalid("Le serveur ne permet pas de lire les extraits"));
            }
            let mut response = request(&url, None, token)?;
            if response.status != 200
                || response
                    .header("Content-Length")
                    .is_some_and(|s| s.parse::<u64>().ok() != Some(entry.size))
            {
                return Err(invalid("Réponse complète de taille incorrecte"));
            }
            output.set_len(0)?;
            output.seek(SeekFrom::Start(0))?;
            written = 0;
            record(&journal, &tmp, entry, written, false)?;
            let mut buffer = vec![0; 1 << 20];
            while written < entry.size {
                check_cancel()?;
                let count = (entry.size - written).min(buffer.len() as u64) as usize;
                check_space(&entry.directory, count as u64, reserve)?;
                response.read_exact(&mut buffer[..count])?;
                output.write_all(&buffer[..count])?;
                written += count as u64;
                progress.emit("progress", written, None);
            }
            if response.read(&mut [0])? != 0 {
                return Err(invalid("Réponse trop longue"));
            }
            output.sync_all()?;
            record(&journal, &tmp, entry, written, false)?;
        } else {
            for (bytes, size) in results.into_iter().flatten() {
                if total.is_some_and(|prior| prior != size) {
                    return Err(invalid("Longueur totale variable"));
                }
                total = Some(size);
                check_space(&entry.directory, bytes.len() as u64, reserve)?;
                output.write_all(&bytes)?;
                output.sync_data()?;
                written += bytes.len() as u64;
                record(&journal, &tmp, entry, written, false)?;
                progress.emit("progress", written, None);
            }
        }
    }
    drop(output);
    let (valid, hash) = verified(&part, entry)?;
    progress.emit("verify", entry.size, Some(&hash));
    if !valid {
        if entry.sha256.is_some() {
            record(&journal, &tmp, entry, written, true)?;
            return Err(invalid("Empreinte incorrecte"));
        }
        return Err(invalid(
            "Empreinte de référence absente, fichier non vérifié conservé en .part",
        ));
    }
    std::fs::rename(&part, &final_path)?;
    std::fs::remove_file(journal)?;
    progress.emit("done", entry.size, Some("Vérifié"));
    Ok(())
}
#[cfg(windows)]
fn digest_copy(path: &Path) -> io::Result<String> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
    #[repr(C, align(4096))]
    struct AlignedBlock([u8; 4096]);
    let mut buffer: Vec<_> = (0..256).map(|_| AlignedBlock([0; 4096])).collect();
    // SAFETY: AlignedBlock has no padding and the unique slice covers its initialized storage.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<u8>(), buffer.len() * 4096)
    };
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING.0)
        .open(path)?;
    let mut remaining = file.metadata()?.len();
    let mut hash = Digest::new()?;
    while remaining > 0 {
        check_cancel()?;
        let n = file.read(bytes)?;
        if n == 0 || n as u64 > remaining {
            return Err(invalid("Copie tronquée ou modifiée"));
        }
        hash.update(&bytes[..n])?;
        remaining -= n as u64;
    }
    hash.finish()
}
#[cfg(not(windows))]
fn digest_copy(path: &Path) -> io::Result<String> {
    sha256(File::open(path)?)
}

fn copy_one(
    file: &Entry,
    dest: &Path,
    reserve: u64,
    progress: &mut Progress<'_>,
) -> io::Result<()> {
    let source = file.directory.join(&file.name);
    let final_path = dest.join(&file.name);
    let part = dest.join(format!("{}.part", file.name));
    plain(&source)?;
    plain(&final_path)?;
    plain(&part)?;
    check_space(dest, file.size, reserve)?;
    std::fs::create_dir_all(dest)?;
    let mut input = File::open(source)?;
    if input.metadata()?.len() != file.size {
        return Err(invalid("Taille de la source incorrecte"));
    }
    let mut output = File::create(&part)?;
    let mut hash = Digest::new()?;
    let mut done = 0;
    let mut bytes = vec![0; 1 << 20];
    loop {
        check_cancel()?;
        let count = input.read(&mut bytes)?;
        if count == 0 {
            break;
        }
        check_space(dest, count as u64, reserve)?;
        hash.update(&bytes[..count])?;
        output.write_all(&bytes[..count])?;
        done += count as u64;
        progress.emit("progress", done, None);
    }
    output.sync_all()?;
    drop(output);
    let actual = hash.finish()?;
    let copy = digest_copy(&part)?;
    if done != file.size
        || actual != copy
        || file
            .sha256
            .as_ref()
            .is_none_or(|expected| !expected.eq_ignore_ascii_case(&actual))
    {
        return Err(invalid("Source ou copie non vérifiée"));
    }
    std::fs::rename(part, final_path)?;
    progress.emit("done", done, Some("Copie vérifiée"));
    Ok(())
}
pub fn execute(
    manifest: Manifest,
    command: &str,
    only: &[String],
    connections: usize,
    json: bool,
) -> io::Result<bool> {
    if !(1..=16).contains(&connections)
        || only
            .iter()
            .any(|n| !manifest.files.iter().any(|f| f.name == *n))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Sélection ou nombre de connexions invalide",
        ));
    }
    let token = std::env::var("HF_TOKEN")
        .ok()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| (33..127).contains(&b)));
    let mut success = true;
    for file in &manifest.files {
        if !only.is_empty() && !only.contains(&file.name) {
            continue;
        }
        let mut progress = Progress::new(file, json);
        progress.emit("start", 0, None);
        let result = match command {
            "plan" => {
                let amount = file.size.saturating_add(manifest.min_free_bytes);
                println!(
                    "{}  {} octets requis par destination  {}",
                    file.name,
                    amount,
                    file.directory.display()
                );
                for dest in &file.copies {
                    println!("  copie  {}", dest.display());
                }
                Ok(())
            }
            "get" => get_one(
                file,
                manifest.min_free_bytes,
                connections,
                token.as_deref(),
                &mut progress,
            ),
            "verify" => {
                verified(&file.directory.join(&file.name), file).and_then(|(valid, hash)| {
                    progress.emit("verify", file.size, Some(&hash));
                    if valid {
                        progress.emit("done", file.size, Some("Vérifié"));
                        Ok(())
                    } else {
                        Err(invalid("Empreinte incorrecte ou référence absente"))
                    }
                })
            }
            "copy" => file
                .copies
                .iter()
                .try_for_each(|dir| copy_one(file, dir, manifest.min_free_bytes, &mut progress)),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Commande inconnue",
                ));
            }
        };
        if let Err(error) = result {
            progress.emit("error", 0, Some(&error.to_string()));
            if matches!(
                error.kind(),
                io::ErrorKind::StorageFull | io::ErrorKind::Interrupted
            ) {
                return Err(error);
            }
            success = false;
        }
    }
    Ok(success)
}
