use std::io;
use std::net::IpAddr;

#[derive(Clone, Debug)]
pub struct Url {
    pub secure: bool,
    pub host: String,
    pub port: u16,
    pub resource: String,
}
fn invalid() -> io::Error {
    io::Error::other("Adresse de téléchargement invalide")
}
impl Url {
    pub fn parse(value: &str) -> io::Result<Self> {
        let (scheme, tail) = value.split_once("://").ok_or_else(invalid)?;
        let secure = match scheme {
            "https" => true,
            "http" => false,
            _ => return Err(invalid()),
        };
        let split = tail.find(['/', '?']).unwrap_or(tail.len());
        let addr = &tail[..split];
        let (host, port) = if let Some(ip) = addr.strip_prefix('[') {
            let (host, port) = ip.split_once(']').ok_or_else(invalid)?;
            (
                host,
                if port.is_empty() {
                    None
                } else {
                    Some(port.strip_prefix(':').ok_or_else(invalid)?)
                },
            )
        } else if let Some((host, port)) = addr.rsplit_once(':') {
            (host, Some(port))
        } else {
            (addr, None)
        };
        let port = port
            .map(|p| p.parse::<u16>().map_err(|_| invalid()))
            .transpose()?
            .unwrap_or(if secure { 443 } else { 80 });
        let local = host.eq_ignore_ascii_case("localhost")
            || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
        if (!secure && !local)
            || host.is_empty()
            || port == 0
            || !host
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b".-:".contains(&b))
            || value
                .bytes()
                .any(|b| b <= 32 || b == 127 || b == b'#' || b == b'\\')
        {
            return Err(invalid());
        }
        let resource = &tail[split..];
        let resource = if resource.starts_with('/') {
            resource.to_owned()
        } else {
            format!("/{resource}")
        };
        Ok(Self {
            secure,
            host: host.to_ascii_lowercase(),
            port,
            resource,
        })
    }
    pub fn redirect(&self, value: &str) -> io::Result<Self> {
        if value.contains("://") {
            return Self::parse(value);
        }
        let scheme = if self.secure { "https" } else { "http" };
        if value.starts_with("//") {
            return Self::parse(&format!("{scheme}:{value}"));
        }
        let host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        let path = if value.starts_with('/') {
            value.to_owned()
        } else {
            let current = self.resource.split('?').next().unwrap_or("/");
            if value.starts_with('?') {
                format!("{current}{value}")
            } else {
                let (parent, _) = current.rsplit_once('/').unwrap_or(("", ""));
                format!("{parent}/{value}")
            }
        };
        Self::parse(&format!("{scheme}://{host}:{}{path}", self.port))
    }
}
#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use std::io::Read;
    use windows::Win32::Networking::WinHttp::*;
    use windows::core::{PCWSTR, w};
    struct Handle(*mut c_void);
    impl Handle {
        fn from_raw(value: *mut c_void) -> io::Result<Self> {
            if value.is_null() {
                Err(io::Error::other("WinHTTP ne peut pas ouvrir la connexion"))
            } else {
                Ok(Self(value))
            }
        }
    }
    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: this wrapper owns the live WinHTTP handle.
            unsafe {
                let _ = WinHttpCloseHandle(self.0);
            }
        }
    }
    pub struct Response {
        request: Handle,
        _connection: Handle,
        _session: Handle,
        pub status: u16,
    }
    impl Response {
        pub fn header(&self, name: &str) -> Option<String> {
            let name: Vec<_> = name.encode_utf16().chain([0]).collect();
            let mut buffer = vec![0u16; 8192];
            let mut size = (buffer.len() * 2) as u32;
            let mut index = 0;
            // SAFETY: name is NUL terminated and size matches the writable buffer.
            unsafe {
                WinHttpQueryHeaders(
                    self.request.0,
                    WINHTTP_QUERY_CUSTOM,
                    PCWSTR(name.as_ptr()),
                    Some(buffer.as_mut_ptr().cast()),
                    &mut size,
                    &mut index,
                )
            }
            .ok()?;
            Some(
                String::from_utf16_lossy(&buffer[..(size as usize / 2).min(buffer.len())])
                    .trim_end_matches('\0')
                    .to_owned(),
            )
        }
    }
    impl Read for Response {
        fn read(&mut self, data: &mut [u8]) -> io::Result<usize> {
            let mut delivered = 0;
            let length = data.len().min(u32::MAX as usize) as u32;
            if length == 0 {
                return Ok(0);
            }
            // SAFETY: WinHTTP writes at most length bytes into this live output slice.
            unsafe {
                WinHttpReadData(
                    self.request.0,
                    data.as_mut_ptr().cast(),
                    length,
                    &mut delivered,
                )
            }
            .map_err(|_| io::Error::other("Lecture WinHTTP interrompue"))?;
            Ok(delivered as usize)
        }
    }
    pub fn request(
        url: &Url,
        range: Option<(u64, u64)>,
        token: Option<&str>,
    ) -> io::Result<Response> {
        let host: Vec<_> = url.host.encode_utf16().chain([0]).collect();
        let resource: Vec<_> = url.resource.encode_utf16().chain([0]).collect();
        // SAFETY: each wide argument is terminated, the handles are immediately wrapped,
        // and the request body and option buffers live for all synchronous calls below.
        unsafe {
            let session = Handle::from_raw(WinHttpOpen(
                w!("eng-fetch/0.1.0"),
                WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                PCWSTR::null(),
                PCWSTR::null(),
                0,
            ))?;
            WinHttpSetTimeouts(session.0, 60_000, 60_000, 60_000, 60_000)
                .map_err(|_| io::Error::other("Configuration WinHTTP impossible"))?;
            let connection = Handle::from_raw(WinHttpConnect(
                session.0,
                PCWSTR(host.as_ptr()),
                url.port,
                0,
            ))?;
            let request = Handle::from_raw(WinHttpOpenRequest(
                connection.0,
                w!("GET"),
                PCWSTR(resource.as_ptr()),
                PCWSTR::null(),
                PCWSTR::null(),
                std::ptr::null(),
                if url.secure {
                    WINHTTP_FLAG_SECURE
                } else {
                    WINHTTP_OPEN_REQUEST_FLAGS(0)
                },
            ))?;
            WinHttpSetOption(
                Some(request.0),
                WINHTTP_OPTION_REDIRECT_POLICY,
                Some(&WINHTTP_OPTION_REDIRECT_POLICY_NEVER.to_ne_bytes()),
            )
            .map_err(|_| io::Error::other("Politique de redirection WinHTTP impossible"))?;
            WinHttpSetOption(
                Some(request.0),
                WINHTTP_OPTION_DISABLE_FEATURE,
                Some(&WINHTTP_DISABLE_COOKIES.to_ne_bytes()),
            )
            .map_err(|_| io::Error::other("Impossible de désactiver les cookies WinHTTP"))?;
            let mut headers = String::from("Accept-Encoding: identity\r\n");
            if let Some((start, end)) = range {
                headers.push_str(&format!("Range: bytes={start}-{end}\r\n"));
            }
            if url.secure
                && url.host == "huggingface.co"
                && url.port == 443
                && let Some(token) = token
            {
                headers.push_str(&format!("Authorization: Bearer {token}\r\n"));
            }
            let headers: Vec<_> = headers.encode_utf16().collect();
            WinHttpSendRequest(request.0, Some(&headers), None, 0, 0, 0)
                .and_then(|_| WinHttpReceiveResponse(request.0, std::ptr::null_mut()))
                .map_err(|_| io::Error::other("Requête WinHTTP interrompue"))?;
            let (mut status, mut size, mut index) = (0_u32, 4_u32, 0_u32);
            WinHttpQueryHeaders(
                request.0,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                PCWSTR::null(),
                Some(std::ptr::from_mut(&mut status).cast()),
                &mut size,
                &mut index,
            )
            .map_err(|_| io::Error::other("Statut HTTP absent"))?;
            Ok(Response {
                request,
                _connection: connection,
                _session: session,
                status: status as u16,
            })
        }
    }
}
#[cfg(not(windows))]
mod platform {
    use super::*;
    use std::io::Read;
    pub struct Response {
        pub status: u16,
    }
    impl Response {
        pub fn header(&self, _: &str) -> Option<String> {
            None
        }
    }
    impl Read for Response {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("WinHTTP nécessite Windows"))
        }
    }
    pub fn request(_: &Url, _: Option<(u64, u64)>, _: Option<&str>) -> io::Result<Response> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "WinHTTP nécessite Windows",
        ))
    }
}
pub use platform::*;

pub fn get(base: &Url, range: Option<(u64, u64)>, token: Option<&str>) -> io::Result<Response> {
    let mut url = base.clone();
    let mut refreshed = false;
    for _ in 0..=10 {
        let response = request(&url, range, token)?;
        let redirected =
            url.host != base.host || url.port != base.port || url.resource != base.resource;
        if redirected && !refreshed && matches!(response.status, 401 | 403 | 404) {
            url = base.clone();
            refreshed = true;
            continue;
        }
        if !matches!(response.status, 301 | 302 | 303 | 307 | 308) {
            return Ok(response);
        }
        let location = response
            .header("Location")
            .ok_or_else(|| io::Error::other("Redirection sans destination"))?;
        let next = url.redirect(&location)?;
        if url.secure && !next.secure {
            return Err(io::Error::other("Redirection HTTPS vers HTTP refusée"));
        }
        url = next;
    }
    Err(io::Error::other("Trop de redirections"))
}
