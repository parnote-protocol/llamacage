// SPDX-License-Identifier: MIT OR Apache-2.0

//! Resumable, pinned, HTTPS-only model download with SHA-256 verification.
//!
//! - Data is written to `<file>.part`, opened without following symlinks
//!   (`O_NOFOLLOW`, mode `0600` enforced on every open on Unix; reparse
//!   points refused through the opened handle on Windows, shared for read
//!   and delete only), required to be a regular file, and exclusively
//!   locked for the whole call, so two processes never write the same
//!   `.part`.
//! - A final file that already verifies is returned without creating,
//!   locking, or touching `.part`, so read-only preinstalled model
//!   directories work and concurrent readers of a valid model are never
//!   [`EngineError::Busy`]. Only a missing or failing final file takes the
//!   lock, and it is verified again under the lock before it is quarantined
//!   or replaced, so concurrent callers that find a corrupt final file get
//!   [`EngineError::Busy`] instead of racing on the rename.
//! - A `Range: bytes=N-` request continues an interrupted download. A `206`
//!   answer must carry a `Content-Range` starting at `N` (and, when it
//!   states one, the pinned total size); a server that ignores the range
//!   (HTTP 200) restarts from zero.
//! - Every socket read has an idle timeout (60 s), so a half-open TCP
//!   connection can never hang the download forever.
//! - Immediately before the rename, the complete `.part` is re-hashed through
//!   the same open, locked descriptor; size and digest must match the
//!   manifest. On mismatch the `.part` file is deleted and
//!   [`EngineError::ChecksumMismatch`] returned.
//! - An existing final file that fails verification is moved aside to
//!   `<file>.corrupt` and downloaded again, instead of failing forever. An
//!   older `<file>.corrupt` is unlinked without touching its permissions
//!   (and on Windows only when it is not a link or reparse point).
//! - On success the file is fsynced, renamed into place, and made read-only
//!   (`0o444` on Unix).

#![forbid(unsafe_code)]

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::EngineError;
use crate::manifest::ModelManifest;

const CHUNK: usize = 1 << 20;
/// Idle timeout of every socket read of [`HttpsSource`].
pub const READ_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Lowercase hex of a byte slice.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Stream a reader through SHA-256.
///
/// # Errors
/// Propagates read errors.
pub fn sha256_reader(mut reader: impl Read) -> io::Result<(String, u64)> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex(&hasher.finalize()), total))
}

/// Hash an already open file from offset 0 through its own descriptor.
/// The file position is left at the end.
///
/// # Errors
/// Propagates seek and read errors.
pub fn sha256_open_file(file: &mut File) -> io::Result<(String, u64)> {
    file.seek(SeekFrom::Start(0))?;
    sha256_reader(&mut *file)
}

/// Response of a ranged fetch.
pub enum RangeResponse {
    /// `206`: the body starts at `start` (from `Content-Range`).
    Partial {
        /// Body reader.
        body: Box<dyn Read + Send>,
        /// First byte offset of the body.
        start: u64,
        /// Complete resource size, when the server states it.
        total: Option<u64>,
    },
    /// `200`: the body starts at offset 0 (range ignored).
    Full(Box<dyn Read + Send>),
    /// `416`: the requested offset is past the end.
    NotSatisfiable,
}

impl std::fmt::Debug for RangeResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Partial { start, total, .. } => f
                .debug_struct("Partial")
                .field("start", start)
                .field("total", total)
                .finish(),
            Self::Full(_) => f.write_str("Full"),
            Self::NotSatisfiable => f.write_str("NotSatisfiable"),
        }
    }
}

/// A byte source that supports ranged reads.
pub trait RangeSource {
    /// Open the source at `offset` (0 means the whole resource).
    ///
    /// # Errors
    /// Network or protocol failures.
    fn open_from(&mut self, offset: u64) -> Result<RangeResponse, EngineError>;
}

/// Parse `Content-Range: bytes START-END/TOTAL` (`TOTAL` may be `*`).
/// Returns `(start, end, total)`; `None` for anything else, including
/// `end < start`.
#[must_use]
pub fn parse_content_range(value: &str) -> Option<(u64, u64, Option<u64>)> {
    let rest = value.trim().strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    let digits = |s: &str| {
        (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse::<u64>().ok())
            .flatten()
    };
    let start = digits(start)?;
    let end = digits(end)?;
    let total = if total == "*" {
        None
    } else {
        Some(digits(total)?)
    };
    (end >= start && total.is_none_or(|t| end < t)).then_some((start, end, total))
}

/// HTTPS source backed by `ureq` + `rustls` (ring provider, webpki roots).
/// Plain `http` is rejected, including on redirects.
#[derive(Debug)]
pub struct HttpsSource {
    agent: ureq::Agent,
    url: String,
}

impl HttpsSource {
    /// Build a source for an `https://` URL.
    ///
    /// # Errors
    /// Non-HTTPS URLs are refused.
    pub fn new(url: &str) -> Result<Self, EngineError> {
        if !url.starts_with("https://") {
            return Err(EngineError::Download {
                message: format!("refusing non-https url: {url}"),
            });
        }
        // `ring` has no post-quantum hybrid key exchange (hence the
        // deprecation); integrity of the payload rests on the pinned SHA-256,
        // and `ring` avoids the `aws-lc-sys` C build and its license surface.
        #[allow(deprecated)]
        let provider = rustls::crypto::ring::default_provider();
        let tls = ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::Rustls)
            .unversioned_rustls_crypto_provider(Arc::new(provider))
            .build();
        let agent = ureq::Agent::config_builder()
            .https_only(true)
            .http_status_as_error(false)
            .max_redirects(10)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_per_read(Some(READ_IDLE_TIMEOUT))
            .user_agent("llamacage")
            .tls_config(tls)
            .build()
            .new_agent();
        Ok(Self {
            agent,
            url: url.to_owned(),
        })
    }
}

impl RangeSource for HttpsSource {
    fn open_from(&mut self, offset: u64) -> Result<RangeResponse, EngineError> {
        let mut req = self.agent.get(&self.url);
        if offset > 0 {
            req = req.header("Range", &format!("bytes={offset}-"));
        }
        let resp = req.call().map_err(|e| EngineError::Download {
            message: e.to_string(),
        })?;
        let status = resp.status().as_u16();
        let content_range = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let body = resp.into_body().into_reader();
        match status {
            206 => {
                let (start, _, total) = content_range
                    .as_deref()
                    .and_then(parse_content_range)
                    .ok_or_else(|| EngineError::Download {
                        message: format!("206 without a valid Content-Range: {content_range:?}"),
                    })?;
                if start != offset {
                    return Err(EngineError::Download {
                        message: format!("206 starts at {start}, requested {offset}"),
                    });
                }
                Ok(RangeResponse::Partial {
                    body: Box::new(body),
                    start,
                    total,
                })
            }
            200 => Ok(RangeResponse::Full(Box::new(body))),
            416 => Ok(RangeResponse::NotSatisfiable),
            other => Err(EngineError::Download {
                message: format!("unexpected http status {other}"),
            }),
        }
    }
}

/// Progress and cancellation hooks.
#[derive(Default)]
pub struct DownloadOptions {
    /// Set to abort the download (the `.part` file is kept for resume).
    pub cancel: Option<Arc<AtomicBool>>,
    /// Called with `(bytes_done, bytes_total)`.
    pub progress: Option<Box<dyn FnMut(u64, u64) + Send>>,
}

impl std::fmt::Debug for DownloadOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DownloadOptions")
            .field("cancel", &self.cancel.is_some())
            .field("progress", &self.progress.is_some())
            .finish()
    }
}

/// Outcome of [`download_verified`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadReport {
    /// Final path.
    pub path: PathBuf,
    /// Bytes of an earlier `.part` that were kept (0 after a restart).
    pub resumed_from: u64,
    /// Bytes fetched in this call.
    pub fetched: u64,
    /// An existing final file failed verification and was moved to this
    /// path before downloading again.
    pub quarantined: Option<PathBuf>,
}

fn sibling(dest: &Path, suffix: &str) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    dest.with_file_name(name)
}

fn part_path(dest: &Path) -> PathBuf {
    sibling(dest, ".part")
}

fn set_read_only(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o444))
    }
    #[cfg(not(unix))]
    {
        let mut perm = fs::metadata(path)?.permissions();
        perm.set_readonly(true);
        fs::set_permissions(path, perm)
    }
}

/// `FILE_ATTRIBUTE_REPARSE_POINT`.
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// Make `path` deletable. Unix: nothing to do (unlinking needs write
/// permission on the parent directory only; a `chmod` would follow a
/// symlink and change its target). Windows: clear the read-only attribute
/// only on a plain file, never through a symlink or reparse point.
#[cfg(unix)]
fn set_writable(_path: &Path) {}

#[cfg(windows)]
#[allow(clippy::permissions_set_readonly_false)]
fn set_writable(path: &Path) {
    use std::os::windows::fs::MetadataExt;
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if meta.file_type().is_symlink() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return;
    }
    let mut perm = meta.permissions();
    perm.set_readonly(false);
    let _ = fs::set_permissions(path, perm);
}

#[cfg(not(any(unix, windows)))]
fn set_writable(_path: &Path) {}

fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

/// Open (creating if needed) the `.part` file: no symlink is followed, it
/// must be a regular file, it is private (`0600` on Unix, also when it
/// already existed), and it is exclusively locked.
fn open_part(part: &Path) -> Result<File, EngineError> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_OPEN_REPARSE_POINT: open a reparse point itself, so it
        // is detected below (through this handle) instead of followed.
        // Others may read or delete, never write, while it is open.
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        const FILE_SHARE_DELETE: u32 = 0x0000_0004;
        opts.custom_flags(0x0020_0000)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE);
    }
    let file = opts
        .open(part)
        .map_err(|e| open_part_error(part, &e, cfg!(windows)))?;
    let not_regular = || EngineError::Download {
        message: format!("{} is not a regular file", part.display()),
    };
    // Every check below uses the opened descriptor, never a second lookup
    // of the path.
    let meta = file.metadata().map_err(|e| EngineError::io(&e))?;
    if !meta.is_file() {
        return Err(not_regular());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(not_regular());
        }
    }
    match file.try_lock() {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => {
            return Err(EngineError::Busy {
                message: format!("{} is locked by another download", part.display()),
            });
        }
        Err(fs::TryLockError::Error(e)) => return Err(EngineError::io(&e)),
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // `fchmod` on the descriptor: an older `.part` (another umask, an
        // earlier version) becomes private as well.
        if meta.permissions().mode() & 0o7777 != 0o600 {
            file.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(|e| EngineError::io(&e))?;
        }
    }
    Ok(file)
}

/// Windows `ERROR_SHARING_VIOLATION`.
const ERROR_SHARING_VIOLATION: i32 = 32;

/// Map a failed open of `.part`. On Windows another caller's open handle
/// (which does not share write access) makes the open itself fail with
/// `ERROR_SHARING_VIOLATION` before the lock is reached: that is the same
/// contention as a held lock, so it is [`EngineError::Busy`]. `windows`
/// is a parameter so the mapping is tested on every OS (32 is `EPIPE` on
/// Unix, where it keeps meaning a plain failure).
fn open_part_error(part: &Path, e: &io::Error, windows: bool) -> EngineError {
    if windows && e.raw_os_error() == Some(ERROR_SHARING_VIOLATION) {
        EngineError::Busy {
            message: format!("{} is open in another download", part.display()),
        }
    } else {
        EngineError::Download {
            message: format!("cannot open {} safely: {e}", part.display()),
        }
    }
}

/// Move a corrupt final file aside (replacing an older quarantined copy).
fn quarantine(dest: &Path) -> Result<PathBuf, EngineError> {
    let q = sibling(dest, ".corrupt");
    if fs::symlink_metadata(&q).is_ok() {
        set_writable(&q);
        fs::remove_file(&q).map_err(|e| EngineError::io(&e))?;
    }
    fs::rename(dest, &q).map_err(|e| EngineError::io(&e))?;
    Ok(q)
}

/// Verify an existing final file against the manifest values.
///
/// # Errors
/// I/O failures or [`EngineError::ChecksumMismatch`].
pub fn verify_file(path: &Path, size: u64, sha256: &str) -> Result<(), EngineError> {
    let mut f = File::open(path).map_err(|e| EngineError::io(&e))?;
    let (digest, len) = sha256_open_file(&mut f).map_err(|e| EngineError::io(&e))?;
    if len != size || digest != sha256 {
        return Err(EngineError::ChecksumMismatch {
            expected: sha256.to_owned(),
            actual: digest,
        });
    }
    Ok(())
}

/// Download `source` into `dest` with resume, verifying size and SHA-256.
///
/// # Errors
/// I/O, network, cancellation, lock ([`EngineError::Busy`]), or checksum
/// failures.
#[allow(clippy::too_many_lines)]
pub fn download_verified(
    source: &mut dyn RangeSource,
    dest: &Path,
    size: u64,
    sha256: &str,
    opts: &mut DownloadOptions,
) -> Result<DownloadReport, EngineError> {
    let sha256 = sha256.to_ascii_lowercase();
    let not_regular = || EngineError::Download {
        message: format!("{} exists and is not a regular file", dest.display()),
    };
    match fs::symlink_metadata(dest) {
        Ok(m) if !m.file_type().is_file() => return Err(not_regular()),
        // Read-only fast path: a valid final file needs no lock and no
        // write anywhere. Any failure falls through to the locked path,
        // which verifies again and reports it.
        Ok(_) if verify_file(dest, size, &sha256).is_ok() => {
            return Ok(DownloadReport {
                path: dest.to_owned(),
                resumed_from: size,
                fetched: 0,
                quarantined: None,
            });
        }
        _ => {}
    }
    if let Some(dir) = dest.parent() {
        fs::create_dir_all(dir).map_err(|e| EngineError::io(&e))?;
    }
    // Repair path: verifying again, quarantining, and replacing `dest` all
    // happen under the exclusive `.part` lock, so concurrent callers
    // serialize (the second one is `Busy`) instead of racing on the rename.
    // Another caller may have finished in between, so `dest` is verified
    // again before anything is moved.
    let part = part_path(dest);
    let mut file = open_part(&part)?;
    let mut quarantined = None;
    if let Ok(meta) = fs::symlink_metadata(dest) {
        if !meta.file_type().is_file() {
            return Err(not_regular());
        }
        match verify_file(dest, size, &sha256) {
            Ok(()) => {
                // Nothing to download: drop an empty, unused `.part` (still
                // under the lock).
                if file.metadata().is_ok_and(|m| m.len() == 0) {
                    let _ = fs::remove_file(&part);
                }
                drop(file);
                return Ok(DownloadReport {
                    path: dest.to_owned(),
                    resumed_from: size,
                    fetched: 0,
                    quarantined: None,
                });
            }
            Err(EngineError::ChecksumMismatch { .. }) => {
                quarantined = Some(quarantine(dest)?);
            }
            Err(e) => return Err(e),
        }
    }

    let mut done = file.metadata().map_err(|e| EngineError::io(&e))?.len();
    if done > size {
        file.set_len(0).map_err(|e| EngineError::io(&e))?;
        done = 0;
    }
    let mut fetched = 0u64;

    if done < size {
        let restart = |file: &mut File| file.set_len(0).map_err(|e| EngineError::io(&e));
        let body = match source.open_from(done)? {
            RangeResponse::Partial { body, start, total } => {
                if start != done {
                    return Err(EngineError::Download {
                        message: format!("range response starts at {start}, expected {done}"),
                    });
                }
                if let Some(t) = total
                    && t != size
                {
                    return Err(EngineError::Download {
                        message: format!("server reports {t} bytes, pinned size is {size}"),
                    });
                }
                body
            }
            RangeResponse::Full(body) => {
                if done > 0 {
                    // The server ignored the range: restart from zero.
                    restart(&mut file)?;
                    done = 0;
                }
                body
            }
            RangeResponse::NotSatisfiable => {
                restart(&mut file)?;
                done = 0;
                match source.open_from(0)? {
                    RangeResponse::Partial { body, start: 0, .. } | RangeResponse::Full(body) => {
                        body
                    }
                    RangeResponse::Partial { start, .. } => {
                        return Err(EngineError::Download {
                            message: format!("range response starts at {start}, expected 0"),
                        });
                    }
                    RangeResponse::NotSatisfiable => {
                        return Err(EngineError::Download {
                            message: "server reports range not satisfiable at offset 0".to_owned(),
                        });
                    }
                }
            }
        };
        file.seek(SeekFrom::Start(done))
            .map_err(|e| EngineError::io(&e))?;
        let mut body = body.take(size - done + 1);
        let mut buf = vec![0u8; CHUNK];
        let resumed = done;
        loop {
            if opts
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
            {
                file.sync_all().map_err(|e| EngineError::io(&e))?;
                return Err(EngineError::Cancelled);
            }
            let n = body.read(&mut buf).map_err(|e| EngineError::Download {
                message: e.to_string(),
            })?;
            if n == 0 {
                break;
            }
            if done + n as u64 > size {
                drop(file);
                let _ = fs::remove_file(&part);
                return Err(EngineError::Download {
                    message: format!("server sent more than the pinned {size} bytes"),
                });
            }
            file.write_all(&buf[..n]).map_err(|e| EngineError::io(&e))?;
            done += n as u64;
            fetched += n as u64;
            if let Some(cb) = opts.progress.as_mut() {
                cb(done, size);
            }
        }
        file.sync_all().map_err(|e| EngineError::io(&e))?;
        if done != size {
            return Err(EngineError::Download {
                message: format!("short download: {done} of {size} bytes (resumable)"),
            });
        }
        return finalize(
            file,
            &part,
            dest,
            size,
            &sha256,
            resumed,
            fetched,
            quarantined,
        );
    }
    finalize(file, &part, dest, size, &sha256, done, fetched, quarantined)
}

/// Re-hash the complete `.part` through its open, locked descriptor, then
/// rename it into place.
#[allow(clippy::too_many_arguments)]
fn finalize(
    mut file: File,
    part: &Path,
    dest: &Path,
    size: u64,
    sha256: &str,
    resumed_from: u64,
    fetched: u64,
    quarantined: Option<PathBuf>,
) -> Result<DownloadReport, EngineError> {
    file.sync_all().map_err(|e| EngineError::io(&e))?;
    let (digest, len) = sha256_open_file(&mut file).map_err(|e| EngineError::io(&e))?;
    if len != size || digest != sha256 {
        drop(file);
        let _ = fs::remove_file(part);
        return Err(EngineError::ChecksumMismatch {
            expected: sha256.to_owned(),
            actual: digest,
        });
    }
    fs::rename(part, dest).map_err(|e| EngineError::io(&e))?;
    drop(file);
    set_read_only(dest).map_err(|e| EngineError::io(&e))?;
    if let Some(dir) = dest.parent() {
        sync_dir(dir);
    }
    Ok(DownloadReport {
        path: dest.to_owned(),
        resumed_from,
        fetched,
        quarantined,
    })
}

/// Ensure the pinned model of `manifest` exists in `dir`, downloading over
/// HTTPS with resume when needed.
///
/// # Errors
/// See [`download_verified`].
pub fn ensure_model(
    manifest: &ModelManifest,
    dir: &Path,
    opts: &mut DownloadOptions,
) -> Result<DownloadReport, EngineError> {
    let dest = dir.join(manifest.filename);
    let mut source = HttpsSource::new(&manifest.url())?;
    download_verified(
        &mut source,
        &dest,
        manifest.size_bytes,
        manifest.sha256,
        opts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct MemSource {
        data: Vec<u8>,
        honor_range: bool,
        fail_after: Option<usize>,
        calls: Vec<u64>,
        lie_start: Option<u64>,
    }

    fn src(data: Vec<u8>, honor_range: bool, fail_after: Option<usize>) -> MemSource {
        MemSource {
            data,
            honor_range,
            fail_after,
            calls: vec![],
            lie_start: None,
        }
    }

    struct FailingReader {
        inner: Cursor<Vec<u8>>,
        remaining: usize,
    }

    impl Read for FailingReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.remaining == 0 {
                return Err(io::Error::new(io::ErrorKind::ConnectionReset, "reset"));
            }
            let n = buf.len().min(self.remaining);
            let got = self.inner.read(&mut buf[..n])?;
            self.remaining -= got;
            Ok(got)
        }
    }

    impl RangeSource for MemSource {
        fn open_from(&mut self, offset: u64) -> Result<RangeResponse, EngineError> {
            self.calls.push(offset);
            let off = usize::try_from(offset).unwrap();
            if self.honor_range && off > self.data.len() {
                return Ok(RangeResponse::NotSatisfiable);
            }
            let (start, partial) = if self.honor_range && off > 0 {
                (off, true)
            } else {
                (0, off > 0 && self.honor_range)
            };
            let body = self.data[start..].to_vec();
            let reader: Box<dyn Read + Send> = match self.fail_after.take() {
                Some(limit) => Box::new(FailingReader {
                    inner: Cursor::new(body),
                    remaining: limit,
                }),
                None => Box::new(Cursor::new(body)),
            };
            Ok(if partial {
                RangeResponse::Partial {
                    body: reader,
                    start: self.lie_start.unwrap_or(start as u64),
                    total: Some(self.data.len() as u64),
                }
            } else {
                RangeResponse::Full(reader)
            })
        }
    }

    fn data() -> Vec<u8> {
        (0..3_000_000u32).map(|i| (i % 251) as u8).collect()
    }

    fn digest(d: &[u8]) -> String {
        hex(&Sha256::digest(d))
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "llamacage-dl-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn fresh_download_verifies_and_is_read_only() {
        let d = data();
        let dir = tmpdir("fresh");
        let dest = dir.join("m.gguf");
        let mut src = src(d.clone(), true, None);
        let r = download_verified(
            &mut src,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        )
        .unwrap();
        assert_eq!(r.fetched, d.len() as u64);
        assert!(fs::metadata(&dest).unwrap().permissions().readonly());
        assert!(!part_path(&dest).exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn interrupted_download_resumes_with_rehash() {
        let d = data();
        let dir = tmpdir("resume");
        let dest = dir.join("m.gguf");
        let mut src = src(d.clone(), true, Some(1_234_567));
        let first = download_verified(
            &mut src,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        );
        assert!(matches!(first, Err(EngineError::Download { .. })));
        assert_eq!(fs::metadata(part_path(&dest)).unwrap().len(), 1_234_567);
        let r = download_verified(
            &mut src,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        )
        .unwrap();
        assert_eq!(r.resumed_from, 1_234_567);
        assert_eq!(r.fetched, d.len() as u64 - 1_234_567);
        assert_eq!(src.calls, vec![0, 1_234_567]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn corrupted_part_is_detected_and_deleted() {
        let d = data();
        let dir = tmpdir("corrupt");
        let dest = dir.join("m.gguf");
        let mut bad = d[..1000].to_vec();
        bad[10] ^= 0xff;
        fs::write(part_path(&dest), &bad).unwrap();
        let mut src = src(d.clone(), true, None);
        let r = download_verified(
            &mut src,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        );
        assert!(matches!(r, Err(EngineError::ChecksumMismatch { .. })));
        assert!(!part_path(&dest).exists());
        assert!(!dest.exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn server_ignoring_range_restarts_from_zero() {
        let d = data();
        let dir = tmpdir("norange");
        let dest = dir.join("m.gguf");
        fs::write(part_path(&dest), &d[..5000]).unwrap();
        let mut src = src(d.clone(), false, None);
        let r = download_verified(
            &mut src,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        )
        .unwrap();
        assert_eq!(r.fetched, d.len() as u64);
        // Restarted from zero: nothing of the old `.part` was kept.
        assert_eq!(r.resumed_from, 0);
        verify_file(&dest, d.len() as u64, &digest(&d)).unwrap();
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn complete_part_finalizes_without_network() {
        let d = data();
        let dir = tmpdir("complete");
        let dest = dir.join("m.gguf");
        fs::write(part_path(&dest), &d).unwrap();
        let mut src = src(vec![], true, None);
        let r = download_verified(
            &mut src,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        )
        .unwrap();
        assert!(src.calls.is_empty());
        assert_eq!(r.fetched, 0);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn http_url_is_refused() {
        assert!(matches!(
            HttpsSource::new("http://example.invalid/x"),
            Err(EngineError::Download { .. })
        ));
    }

    #[test]
    fn content_range_is_parsed_strictly() {
        assert_eq!(
            parse_content_range("bytes 100-199/1000"),
            Some((100, 199, Some(1000)))
        );
        assert_eq!(parse_content_range("bytes 0-0/*"), Some((0, 0, None)));
        for bad in [
            "",
            "bytes */1000",
            "bytes 200-100/1000",
            "bytes 100-1000/1000",
            "items 0-1/2",
            "bytes -1-2/3",
            "bytes 1-2/x",
            "bytes 1 - 2/3",
        ] {
            assert_eq!(parse_content_range(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn misplaced_range_response_is_refused() {
        let d = data();
        let dir = tmpdir("liar");
        let dest = dir.join("m.gguf");
        fs::write(part_path(&dest), &d[..1000]).unwrap();
        let mut s = src(d.clone(), true, None);
        s.lie_start = Some(0);
        let r = download_verified(
            &mut s,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        );
        assert!(matches!(r, Err(EngineError::Download { .. })), "{r:?}");
        assert!(!dest.exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn corrupt_final_file_is_quarantined_and_replaced() {
        let d = data();
        let dir = tmpdir("quarantine");
        let dest = dir.join("m.gguf");
        let mut bad = d.clone();
        bad[7] ^= 1;
        fs::write(&dest, &bad).unwrap();
        set_read_only(&dest).unwrap();
        let mut s = src(d.clone(), true, None);
        let r = download_verified(
            &mut s,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        )
        .unwrap();
        let q = r.quarantined.clone().unwrap();
        assert_eq!(fs::read(&q).unwrap(), bad);
        verify_file(&dest, d.len() as u64, &digest(&d)).unwrap();
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn windows_sharing_violation_on_open_is_busy() {
        let part = Path::new("m.gguf.part");
        let sharing = io::Error::from_raw_os_error(ERROR_SHARING_VIOLATION);
        assert!(matches!(
            open_part_error(part, &sharing, true),
            EngineError::Busy { .. }
        ));
        assert!(matches!(
            open_part_error(part, &sharing, false),
            EngineError::Download { .. }
        ));
        let denied = io::Error::from(io::ErrorKind::PermissionDenied);
        assert!(matches!(
            open_part_error(part, &denied, true),
            EngineError::Download { .. }
        ));
    }

    #[test]
    fn locked_part_is_busy() {
        let d = data();
        let dir = tmpdir("locked");
        let dest = dir.join("m.gguf");
        let holder = open_part(&part_path(&dest)).unwrap();
        let mut s = src(d.clone(), true, None);
        let r = download_verified(
            &mut s,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        );
        assert!(matches!(r, Err(EngineError::Busy { .. })), "{r:?}");
        assert!(s.calls.is_empty(), "no network while locked");
        drop(holder);
        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_part_is_refused_and_part_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let d = data();
        let dir = tmpdir("symlink");
        let dest = dir.join("m.gguf");
        let victim = dir.join("victim.txt");
        fs::write(&victim, b"keep").unwrap();
        std::os::unix::fs::symlink(&victim, part_path(&dest)).unwrap();
        let mut s = src(d.clone(), true, None);
        let r = download_verified(
            &mut s,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        );
        assert!(matches!(r, Err(EngineError::Download { .. })), "{r:?}");
        assert_eq!(fs::read(&victim).unwrap(), b"keep");
        fs::remove_file(part_path(&dest)).unwrap();
        // A fresh `.part` is created with mode 0600.
        let f = open_part(&part_path(&dest)).unwrap();
        assert_eq!(f.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        drop(f);
        fs::remove_dir_all(&dir).ok();
    }

    /// An older `.part` with loose permissions becomes private when reopened.
    #[cfg(unix)]
    #[test]
    fn reopened_part_is_made_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tmpdir("reopen");
        let part = part_path(&dir.join("m.gguf"));
        fs::write(&part, b"partial").unwrap();
        fs::set_permissions(&part, fs::Permissions::from_mode(0o666)).unwrap();
        let f = open_part(&part).unwrap();
        assert_eq!(f.metadata().unwrap().permissions().mode() & 0o7777, 0o600);
        assert_eq!(fs::read(&part).unwrap(), b"partial", "content kept");
        drop(f);
        fs::remove_dir_all(&dir).ok();
    }

    /// Replacing an older quarantined copy that is a symlink never changes
    /// the permissions (or content) of the symlink's target.
    #[cfg(unix)]
    #[test]
    fn symlinked_corrupt_copy_leaves_its_target_untouched() {
        use std::os::unix::fs::PermissionsExt;
        let d = data();
        let dir = tmpdir("corrupt-link");
        let dest = dir.join("m.gguf");
        let victim = dir.join("victim.txt");
        fs::write(&victim, b"keep").unwrap();
        fs::set_permissions(&victim, fs::Permissions::from_mode(0o400)).unwrap();
        std::os::unix::fs::symlink(&victim, sibling(&dest, ".corrupt")).unwrap();
        let mut bad = d.clone();
        bad[3] ^= 1;
        fs::write(&dest, &bad).unwrap();
        let mut s = src(d.clone(), true, None);
        let r = download_verified(
            &mut s,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        )
        .unwrap();
        let q = r.quarantined.unwrap();
        assert_eq!(
            fs::read(&q).unwrap(),
            bad,
            "the corrupt file was moved aside"
        );
        assert!(!fs::symlink_metadata(&q).unwrap().file_type().is_symlink());
        let meta = fs::metadata(&victim).unwrap();
        assert_eq!(meta.permissions().mode() & 0o7777, 0o400, "never chmod'ed");
        assert_eq!(fs::read(&victim).unwrap(), b"keep");
        verify_file(&dest, d.len() as u64, &digest(&d)).unwrap();
        fs::set_permissions(&victim, fs::Permissions::from_mode(0o600)).unwrap();
        fs::remove_dir_all(&dir).ok();
    }

    /// An already-valid model in a read-only directory is returned without
    /// creating, locking, or touching `.part`, and without any network.
    #[test]
    fn valid_model_in_read_only_directory_needs_no_lock() {
        let d = data();
        let dir = tmpdir("read-only-dir");
        let dest = dir.join("m.gguf");
        fs::write(&dest, &d).unwrap();
        set_read_only(&dest).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
        }
        let mut s = src(d.clone(), true, None);
        let r = download_verified(
            &mut s,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let r = r.unwrap();
        assert_eq!((r.fetched, r.resumed_from), (0, d.len() as u64));
        assert!(r.quarantined.is_none());
        assert!(s.calls.is_empty(), "no network");
        assert!(!part_path(&dest).exists(), "no .part created");
        fs::remove_dir_all(&dir).ok();
    }

    /// A concurrent reader of a valid model is never `Busy`, even while
    /// another caller holds the `.part` lock.
    #[test]
    fn valid_model_is_not_busy_while_the_part_is_locked() {
        let d = data();
        let dir = tmpdir("valid-locked");
        let dest = dir.join("m.gguf");
        fs::write(&dest, &d).unwrap();
        let holder = open_part(&part_path(&dest)).unwrap();
        let mut s = src(d.clone(), true, None);
        let r = download_verified(
            &mut s,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        );
        assert!(r.is_ok_and(|r| r.fetched == 0));
        assert!(s.calls.is_empty(), "no network");
        drop(holder);
        fs::remove_dir_all(&dir).ok();
    }

    /// While one caller holds the `.part` lock, another caller that finds a
    /// corrupt final file is `Busy`: it neither verifies nor quarantines nor
    /// renames anything. Concurrent callers end with one verified file.
    #[test]
    fn corrupt_final_file_quarantine_is_serialized_by_the_lock() {
        let d = data();
        let dir = tmpdir("quarantine-race");
        let dest = dir.join("m.gguf");
        let mut bad = d.clone();
        bad[11] ^= 1;
        fs::write(&dest, &bad).unwrap();
        let holder = open_part(&part_path(&dest)).unwrap();
        let mut s = src(d.clone(), true, None);
        let r = download_verified(
            &mut s,
            &dest,
            d.len() as u64,
            &digest(&d),
            &mut DownloadOptions::default(),
        );
        assert!(matches!(r, Err(EngineError::Busy { .. })), "{r:?}");
        assert!(s.calls.is_empty(), "no network while locked");
        assert_eq!(fs::read(&dest).unwrap(), bad, "dest untouched");
        assert!(!sibling(&dest, ".corrupt").exists(), "nothing quarantined");
        drop(holder);

        // Racing callers: each one either finishes or is `Busy`; never a
        // rename or I/O error, and the final file verifies.
        let results: Vec<Result<DownloadReport, EngineError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let (d, dest) = (d.clone(), dest.clone());
                    scope.spawn(move || {
                        let mut s = src(d.clone(), true, None);
                        download_verified(
                            &mut s,
                            &dest,
                            d.len() as u64,
                            &digest(&d),
                            &mut DownloadOptions::default(),
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(results.iter().any(Result::is_ok), "{results:?}");
        for r in &results {
            assert!(matches!(r, Ok(_) | Err(EngineError::Busy { .. })), "{r:?}");
        }
        let quarantines = results
            .iter()
            .filter(|r| r.as_ref().is_ok_and(|x| x.quarantined.is_some()))
            .count();
        assert_eq!(quarantines, 1, "the corrupt file is quarantined once");
        verify_file(&dest, d.len() as u64, &digest(&d)).unwrap();
        assert_eq!(fs::read(sibling(&dest, ".corrupt")).unwrap(), bad);
        fs::remove_dir_all(&dir).ok();
    }
}
