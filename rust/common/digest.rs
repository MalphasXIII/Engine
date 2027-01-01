use std::io::{self, Read};

pub fn sha256(mut input: impl Read) -> io::Result<String> {
    let mut buffer = vec![0; 1 << 20];
    let mut digest = Digest::new()?;
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n])?;
    }
    digest.finish()
}

#[cfg(windows)]
mod platform {
    use std::io;
    use windows::Win32::Security::Cryptography::*;
    pub struct Digest {
        alg: BCRYPT_ALG_HANDLE,
        hash: BCRYPT_HASH_HANDLE,
    }
    impl Digest {
        pub fn new() -> io::Result<Self> {
            let mut value = Self {
                alg: BCRYPT_ALG_HANDLE::default(),
                hash: BCRYPT_HASH_HANDLE::default(),
            };
            // SAFETY: CNG writes handles to valid output slots and owns its hash object storage.
            unsafe {
                BCryptOpenAlgorithmProvider(
                    &mut value.alg,
                    BCRYPT_SHA256_ALGORITHM,
                    None,
                    BCRYPT_OPEN_ALGORITHM_PROVIDER_FLAGS(0),
                )
                .ok()
                .map_err(io::Error::other)?;
                BCryptCreateHash(value.alg, &mut value.hash, None, None, 0)
                    .ok()
                    .map_err(io::Error::other)?;
            }
            Ok(value)
        }
        pub fn update(&mut self, data: &[u8]) -> io::Result<()> {
            // SAFETY: the live hash handle and input slice stay valid for the synchronous CNG call.
            unsafe {
                BCryptHashData(self.hash, data, 0)
                    .ok()
                    .map_err(io::Error::other)
            }
        }
        pub fn finish(self) -> io::Result<String> {
            let mut bytes = [0; 32];
            // SAFETY: SHA-256 produces exactly 32 bytes and the handle is live.
            unsafe {
                BCryptFinishHash(self.hash, &mut bytes, 0)
                    .ok()
                    .map_err(io::Error::other)?;
            }
            Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
        }
    }
    impl Drop for Digest {
        fn drop(&mut self) {
            // SAFETY: non-null handles belong to this object and are released in dependency order.
            unsafe {
                if !self.hash.0.is_null() {
                    let _ = BCryptDestroyHash(self.hash);
                }
                if !self.alg.0.is_null() {
                    let _ = BCryptCloseAlgorithmProvider(self.alg, 0);
                }
            }
        }
    }
}
#[cfg(not(windows))]
mod platform {
    use std::io::{self, Write};
    pub struct Digest(std::process::Child);
    impl Digest {
        pub fn new() -> io::Result<Self> {
            std::process::Command::new("shasum")
                .args(["-a", "256"])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .map(Self)
        }
        pub fn update(&mut self, data: &[u8]) -> io::Result<()> {
            self.0.stdin.as_mut().unwrap().write_all(data)
        }
        pub fn finish(self) -> io::Result<String> {
            let result = self.0.wait_with_output()?;
            let text = String::from_utf8_lossy(&result.stdout);
            let hash = text
                .split_whitespace()
                .next()
                .filter(|s| {
                    result.status.success()
                        && s.len() == 64
                        && s.bytes().all(|b| b.is_ascii_hexdigit())
                })
                .ok_or_else(|| io::Error::other("SHA-256 indisponible"))?;
            Ok(hash.to_owned())
        }
    }
}
pub use platform::Digest;
