// SPDX-License-Identifier: MIT OR Apache-2.0

//! Windows worker containment.
//!
//! Parent side ([`launch`]):
//!
//! 1. An AppContainer profile (`llamacage.worker.<hash>`, one per installed
//!    worker executable) is created or reused. Its SID gets read access
//!    (plus execute on the worker program, the dedicated `cpu-dispatch`
//!    `ggml-backends` directory, and the `llama` / `ggml` DLL files next to
//!    the program; never the program's directory itself) on exactly the
//!    files the worker needs. Each target is opened once
//!    (`FILE_FLAG_OPEN_REPARSE_POINT`, so a reparse point is refused through
//!    the handle), its DACL is read and walked ACE by ACE for the container
//!    SID and `ALL APPLICATION PACKAGES` (explicit denies are honored), and
//!    a grant is skipped when that access is already effective, so a
//!    non-administrator install under `Program Files` works. A needed grant
//!    is written through the same handle (`SetSecurityInfo`), so no path is
//!    looked up twice. The container
//!    has zero capabilities, so it has no network access (no
//!    `internetClient`, no loopback exemption) and cannot read the user's
//!    files. In a strict policy, failing to set this up fails closed.
//! 2. A Job Object is created with `KILL_ON_JOB_CLOSE`, die on unhandled
//!    exception (no error-reporting dialog), and an optional committed-memory
//!    ceiling; when the policy enables the sandbox it also gets an
//!    active-process limit of one (the worker can never start a child) and
//!    UI restrictions. The parent holds the only job handle, so the
//!    worker dies with the parent.
//! 3. The worker is created with `CREATE_SUSPENDED` and `DETACHED_PROCESS`
//!    (no console at all: `CREATE_NO_WINDOW` would make the loader start
//!    `conhost.exe` from inside the restricted child, which the job and the
//!    AppContainer refuse, so it dies with `STATUS_DLL_INIT_FAILED`), a
//!    cleared environment
//!    (`LLAMACAGE_PARENT_PID`, `SystemRoot`, and for CPU-only workers
//!    `VK_LOADER_DRIVERS_DISABLE=*`; an AppContainer launch also gets
//!    `USERPROFILE`, `LOCALAPPDATA`, `TEMP`, and `TMP`, which
//!    `CreateProcessW` requires and redirects into the container's private
//!    folder, and nothing else), the System32 directory as working
//!    directory, `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` limited to its three
//!    stdio pipes, and creation-time mitigations
//!    (`PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY`: no extension points, no
//!    remote or low-label images, prefer System32, strict handle checks;
//!    `PROC_THREAD_ATTRIBUTE_CHILD_PROCESS_POLICY`: no child processes). It
//!    is assigned to the job and only then resumed, so it never runs a single
//!    instruction outside the job.
//!
//! Worker side ([`apply_sandbox`]): the worker confirms that its own token is
//! an AppContainer token, prohibits dynamic code (without GPU access), reads
//! every mitigation policy back with `GetProcessMitigationPolicy`, and runs
//! a network self-test; in a strict policy any missing piece fails closed.

use std::ffi::{OsStr, c_void};
use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use windows_sys::Win32::Foundation::{
    DUPLICATE_SAME_ACCESS, DuplicateHandle, ERROR_ACCESS_DENIED, ERROR_SUCCESS, HANDLE,
    HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE, LocalFree, SetHandleInformation, WAIT_OBJECT_0,
};
use windows_sys::Win32::Security::Authorization::{
    ConvertStringSidToSidW, EXPLICIT_ACCESS_W, GRANT_ACCESS, GetSecurityInfo, NO_MULTIPLE_TRUSTEE,
    SE_FILE_OBJECT, SetEntriesInAclW, SetSecurityInfo, TRUSTEE_IS_SID, TRUSTEE_IS_UNKNOWN,
    TRUSTEE_W,
};
use windows_sys::Win32::Security::Isolation::{
    CreateAppContainerProfile, DeriveAppContainerSidFromAppContainerName,
};
use windows_sys::Win32::Security::{
    ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, ACL_SIZE_INFORMATION, AclSizeInformation,
    DACL_SECURITY_INFORMATION, EqualSid, FreeSid, GetAce, GetAclInformation, GetTokenInformation,
    INHERIT_ONLY_ACE, IsValidSid, NO_INHERITANCE, OBJECT_INHERIT_ACE, PSECURITY_DESCRIPTOR, PSID,
    SECURITY_CAPABILITIES, SUB_CONTAINERS_AND_OBJECTS_INHERIT, TOKEN_QUERY, TokenIsAppContainer,
};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, CreateFileW, FILE_ATTRIBUTE_DIRECTORY,
    FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_GENERIC_EXECUTE, FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    GetFileInformationByHandle, OPEN_EXISTING, READ_CONTROL, WRITE_DAC,
};
use windows_sys::Win32::System::Console::{
    GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle,
};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
    JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOB_OBJECT_LIMIT_PROCESS_MEMORY, JOB_OBJECT_UILIMIT_DESKTOP,
    JOB_OBJECT_UILIMIT_DISPLAYSETTINGS, JOB_OBJECT_UILIMIT_EXITWINDOWS,
    JOB_OBJECT_UILIMIT_GLOBALATOMS, JOB_OBJECT_UILIMIT_HANDLES, JOB_OBJECT_UILIMIT_READCLIPBOARD,
    JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS, JOB_OBJECT_UILIMIT_WRITECLIPBOARD,
    JOBOBJECT_BASIC_UI_RESTRICTIONS, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectBasicUIRestrictions, JobObjectExtendedLimitInformation, SetInformationJobObject,
};
use windows_sys::Win32::System::SystemServices::{
    ACCESS_ALLOWED_ACE_TYPE, ACCESS_DENIED_ACE_TYPE, ACCESS_DENIED_CALLBACK_ACE_TYPE,
    ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE, ACCESS_DENIED_OBJECT_ACE_TYPE,
    PROCESS_MITIGATION_CHILD_PROCESS_POLICY, PROCESS_MITIGATION_CHILD_PROCESS_POLICY_0,
    PROCESS_MITIGATION_DYNAMIC_CODE_POLICY, PROCESS_MITIGATION_DYNAMIC_CODE_POLICY_0,
    PROCESS_MITIGATION_EXTENSION_POINT_DISABLE_POLICY,
    PROCESS_MITIGATION_EXTENSION_POINT_DISABLE_POLICY_0, PROCESS_MITIGATION_IMAGE_LOAD_POLICY,
    PROCESS_MITIGATION_IMAGE_LOAD_POLICY_0, PROCESS_MITIGATION_STRICT_HANDLE_CHECK_POLICY,
    PROCESS_MITIGATION_STRICT_HANDLE_CHECK_POLICY_0,
};
use windows_sys::Win32::System::Threading::{
    CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CreateProcessW, DETACHED_PROCESS,
    DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT, GetCurrentProcess,
    GetExitCodeProcess, GetProcessMitigationPolicy, InitializeProcThreadAttributeList,
    LPPROC_THREAD_ATTRIBUTE_LIST, OpenProcessToken, PROC_THREAD_ATTRIBUTE_CHILD_PROCESS_POLICY,
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY,
    PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, PROCESS_INFORMATION, PROCESS_MITIGATION_POLICY,
    ProcessChildProcessPolicy, ProcessDynamicCodePolicy, ProcessExtensionPointDisablePolicy,
    ProcessImageLoadPolicy, ProcessStrictHandleCheckPolicy, ResumeThread, STARTF_USESTDHANDLES,
    STARTUPINFOEXW, SetProcessMitigationPolicy, TerminateProcess, UpdateProcThreadAttribute,
    WaitForSingleObject,
};

use super::winsec::{self, Ace, AceKind, IMAGE_LOAD_FLAGS, STRICT_HANDLE_FLAGS};
use super::{LaunchFacts, Launched, ProtoOut, SandboxPolicy, SandboxReport, WORKER_FLAG};
use crate::EngineError;

/// Prefix of the AppContainer profile name of the worker; the full name
/// adds a hash of the worker executable path (see [`appcontainer_name`]).
pub const APPCONTAINER_PREFIX: &str = "llamacage.worker";

// `PROCESS_CREATION_MITIGATION_POLICY_*` (winbase.h): two bits per policy,
// `1` means always on.
const MITIGATION_STRICT_HANDLE_CHECKS_ALWAYS_ON: u64 = 1 << 24;
const MITIGATION_EXTENSION_POINT_DISABLE_ALWAYS_ON: u64 = 1 << 32;
const MITIGATION_IMAGE_LOAD_NO_REMOTE_ALWAYS_ON: u64 = 1 << 52;
const MITIGATION_IMAGE_LOAD_NO_LOW_LABEL_ALWAYS_ON: u64 = 1 << 56;
const MITIGATION_IMAGE_LOAD_PREFER_SYSTEM32_ALWAYS_ON: u64 = 1 << 60;
/// `PROCESS_CREATION_CHILD_PROCESS_RESTRICTED`.
const CHILD_PROCESS_RESTRICTED: u32 = 0x01;
/// The well-known `ALL APPLICATION PACKAGES` SID.
const ALL_APPLICATION_PACKAGES: &str = "S-1-15-2-1";
/// `HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS)`.
const HRESULT_ALREADY_EXISTS: i32 = 0x8007_00B7_u32 as i32;
/// `E_UNEXPECTED`, returned by `CreateAppContainerProfile` when two callers
/// race to create the same profile simultaneously.
const HRESULT_UNEXPECTED: i32 = 0x8000_FFFF_u32 as i32;

unsafe extern "C" {
    /// UCRT `_dup2`: points CRT descriptor `fd2` at `fd1`'s handle.
    fn _dup2(fd1: i32, fd2: i32) -> i32;
}

fn wide(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(std::iter::once(0)).collect()
}

fn last_error(what: &str) -> String {
    format!("{what}: {}", std::io::Error::last_os_error())
}

// ---------------------------------------------------------------------------
// Parent side
// ---------------------------------------------------------------------------

/// A worker process owned through its process handle and its job.
pub(crate) struct WorkerChild {
    process: OwnedHandle,
    pid: u32,
    /// Closing the last job handle kills the worker (`KILL_ON_JOB_CLOSE`).
    _job: OwnedHandle,
}

impl WorkerChild {
    pub(crate) fn id(&self) -> u32 {
        self.pid
    }

    /// Terminate and wait (bounded) for the process to be gone.
    pub(crate) fn kill(&mut self) {
        let h = self.process.as_raw_handle() as HANDLE;
        // SAFETY: `h` is the live process handle owned by `self`.
        unsafe {
            TerminateProcess(h, 1);
            WaitForSingleObject(h, 5_000);
        }
    }

    /// Windows has no exit signals (an external `TerminateProcess` is an
    /// exit code like any other).
    pub(crate) fn exit_signal_within(&mut self, _wait: std::time::Duration) -> Option<i32> {
        None
    }

    /// Exit status once the process has exited, waiting at most `wait`.
    pub(crate) fn exit_status_within(&mut self, wait: std::time::Duration) -> Option<String> {
        let h = self.process.as_raw_handle() as HANDLE;
        // Below `INFINITE` (`u32::MAX`), so the wait is always bounded.
        let millis = u32::try_from(wait.as_millis())
            .unwrap_or(u32::MAX - 1)
            .min(u32::MAX - 1);
        // SAFETY: `h` is the live process handle owned by `self`.
        unsafe { WaitForSingleObject(h, millis) };
        self.exit_status()
    }

    /// Exit status if the process has exited.
    pub(crate) fn exit_status(&mut self) -> Option<String> {
        let h = self.process.as_raw_handle() as HANDLE;
        // SAFETY: `h` is the live process handle owned by `self`.
        if unsafe { WaitForSingleObject(h, 0) } != WAIT_OBJECT_0 {
            return None;
        }
        let mut code = 0u32;
        // SAFETY: `code` is a valid out pointer for the call.
        if unsafe { GetExitCodeProcess(h, &raw mut code) } == 0 {
            return Some("exited".to_owned());
        }
        Some(format!("exit code: {code:#x}"))
    }
}

struct AppContainerSid(PSID);

impl Drop for AppContainerSid {
    fn drop(&mut self) {
        // SAFETY: the SID came from `CreateAppContainerProfile` or
        // `DeriveAppContainerSidFromAppContainerName`; both are freed with
        // `FreeSid`, exactly once.
        unsafe { FreeSid(self.0) };
    }
}

/// AppContainer profile name for a worker executable:
/// `llamacage.worker.<32 hex>` (the first 128 bits of SHA-256) over the case-folded canonical path, so
/// unrelated applications embedding this engine never share a container
/// SID (and its ACL grants).
#[must_use]
pub fn appcontainer_name(program: &Path) -> String {
    use sha2::{Digest, Sha256};
    let canon = std::fs::canonicalize(program).unwrap_or_else(|_| program.to_path_buf());
    let key = canon.to_string_lossy().to_lowercase();
    let digest = Sha256::digest(key.as_bytes());
    let hex: String = digest[..16].iter().map(|b| format!("{b:02x}")).collect();
    format!("{APPCONTAINER_PREFIX}.{hex}")
}

fn appcontainer_sid(program: &Path) -> Result<AppContainerSid, String> {
    static PROFILE_LOCK: Mutex<()> = Mutex::new(());
    let _guard = PROFILE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let name = wide(OsStr::new(&appcontainer_name(program)));
    let display = wide(OsStr::new("llamacage worker"));
    let desc = wide(OsStr::new("Sandboxed llamacage inference worker"));
    for attempt in 0..5 {
        let mut sid: PSID = std::ptr::null_mut();
        // SAFETY: all strings are NUL-terminated UTF-16 that outlive the call;
        // no capabilities are passed; `sid` is a valid out pointer.
        let hr = unsafe {
            CreateAppContainerProfile(
                name.as_ptr(),
                display.as_ptr(),
                desc.as_ptr(),
                std::ptr::null(),
                0,
                &raw mut sid,
            )
        };
        if hr >= 0 && !sid.is_null() {
            return Ok(AppContainerSid(sid));
        }
        if hr == HRESULT_ALREADY_EXISTS {
            break;
        }
        if hr != HRESULT_UNEXPECTED || attempt == 4 {
            return Err(format!("CreateAppContainerProfile: {:#010x}", hr as u32));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut sid: PSID = std::ptr::null_mut();
    // SAFETY: as above; the profile already exists, so derive its SID.
    let hr = unsafe { DeriveAppContainerSidFromAppContainerName(name.as_ptr(), &raw mut sid) };
    if hr >= 0 && !sid.is_null() {
        Ok(AppContainerSid(sid))
    } else {
        Err(format!(
            "DeriveAppContainerSidFromAppContainerName: {:#010x}",
            hr as u32
        ))
    }
}

/// Owns a SID allocated with `LocalAlloc` semantics.
struct LocalSid(PSID);

impl Drop for LocalSid {
    fn drop(&mut self) {
        // SAFETY: allocated by `ConvertStringSidToSidW`, freed once.
        unsafe { LocalFree(self.0) };
    }
}

fn all_application_packages_sid() -> Option<LocalSid> {
    let s = wide(OsStr::new(ALL_APPLICATION_PACKAGES));
    let mut sid: PSID = std::ptr::null_mut();
    // SAFETY: `s` is a NUL-terminated SID string; `sid` an out pointer.
    let ok = unsafe { ConvertStringSidToSidW(s.as_ptr(), &raw mut sid) };
    (ok != 0 && !sid.is_null()).then_some(LocalSid(sid))
}

/// Owns a security descriptor returned by `GetSecurityInfo`.
struct SecurityDescriptor(PSECURITY_DESCRIPTOR);

impl Drop for SecurityDescriptor {
    fn drop(&mut self) {
        // SAFETY: allocated by `GetSecurityInfo` with `LocalAlloc` semantics,
        // freed once; null is accepted.
        unsafe { LocalFree(self.0) };
    }
}

/// Open a grant target itself (never what a reparse point points to), with
/// `READ_CONTROL | WRITE_DAC` when the caller may change its DACL, else
/// `READ_CONTROL` only. Returns the handle and whether it can write the DACL.
fn open_grant_target(path: &Path) -> Result<(OwnedHandle, bool), String> {
    let wpath = wide(path.as_os_str());
    let open = |access: u32| {
        // SAFETY: `wpath` is NUL-terminated; no security attributes or
        // template; the returned handle is checked below.
        let h = unsafe {
            CreateFileW(
                wpath.as_ptr(),
                access,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
                std::ptr::null_mut(),
            )
        };
        if h.is_null() || h == INVALID_HANDLE_VALUE {
            Err(std::io::Error::last_os_error())
        } else {
            // SAFETY: a new handle owned by the caller from here on.
            Ok(unsafe { OwnedHandle::from_raw_handle(h.cast()) })
        }
    };
    match open(READ_CONTROL | WRITE_DAC) {
        Ok(h) => Ok((h, true)),
        Err(e) if e.raw_os_error() == i32::try_from(ERROR_ACCESS_DENIED).ok() => open(READ_CONTROL)
            .map(|h| (h, false))
            .map_err(|e| format!("open {}: {e}", path.display())),
        Err(e) => Err(format!("open {}: {e}", path.display())),
    }
}

/// The ACEs of `dacl`, reduced for [`winsec::granted_rights`] with the given
/// trustees.
fn dacl_aces(dacl: *const ACL, trustees: &[PSID]) -> Result<Vec<Ace>, String> {
    let mut info = ACL_SIZE_INFORMATION::default();
    // SAFETY: `dacl` is a valid ACL owned by a live security descriptor;
    // `info` is the structure matching `AclSizeInformation`.
    let ok = unsafe {
        GetAclInformation(
            dacl,
            (&raw mut info).cast::<c_void>(),
            u32::try_from(size_of::<ACL_SIZE_INFORMATION>()).unwrap_or(0),
            AclSizeInformation,
        )
    };
    if ok == 0 {
        return Err(last_error("GetAclInformation"));
    }
    let mut out = Vec::with_capacity(usize::try_from(info.AceCount).unwrap_or(0));
    for i in 0..info.AceCount {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `i` is below the ACE count of this valid ACL; `ptr` is an
        // out pointer into the ACL.
        if unsafe { GetAce(dacl, i, &raw mut ptr) } == 0 || ptr.is_null() {
            return Err(last_error("GetAce"));
        }
        // SAFETY: every ACE starts with an `ACE_HEADER`; the pointer is
        // into the live ACL and suitably aligned (ACEs are DWORD aligned).
        let header = unsafe { ptr.cast::<ACE_HEADER>().read_unaligned() };
        let ace_type = u32::from(header.AceType);
        let kind = match ace_type {
            ACCESS_ALLOWED_ACE_TYPE => AceKind::Allowed,
            ACCESS_DENIED_ACE_TYPE | ACCESS_DENIED_CALLBACK_ACE_TYPE => AceKind::Denied,
            ACCESS_DENIED_OBJECT_ACE_TYPE | ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE => {
                AceKind::UnknownDeny
            }
            _ => AceKind::Other,
        };
        let (mask, for_trustee) = if matches!(kind, AceKind::Allowed | AceKind::Denied) {
            // A truncated ACE cannot hold a mask and a SID: refuse to read
            // past its end.
            if usize::from(header.AceSize) < size_of::<ACCESS_ALLOWED_ACE>() {
                return Err(format!("malformed ACE {i}: AceSize {}", header.AceSize));
            }
            // SAFETY: allowed, denied, and callback-denied ACEs share the
            // `ACCESS_ALLOWED_ACE` layout: header, mask, then the SID at
            // `SidStart`, all within `AceSize` bytes of the live ACL.
            let body = unsafe { ptr.cast::<ACCESS_ALLOWED_ACE>().read_unaligned() };
            // SAFETY: as above; `SidStart` is the first word of the SID.
            let sid: PSID = unsafe { ptr.cast::<u8>().add(8) }.cast();
            // SAFETY: `sid` points inside the ACE checked above;
            // `IsValidSid` only reads the SID header and sub-authorities.
            if unsafe { IsValidSid(sid) } == 0 {
                return Err(format!("malformed ACE {i}: invalid SID"));
            }
            let matches = trustees.iter().any(|t| {
                // SAFETY: both SIDs are valid for the call.
                unsafe { EqualSid(sid, *t) != 0 }
            });
            (body.Mask, matches)
        } else {
            (0, false)
        };
        out.push(Ace {
            kind,
            inherit_only: u32::from(header.AceFlags) & INHERIT_ONLY_ACE != 0,
            object_inherit: u32::from(header.AceFlags) & OBJECT_INHERIT_ACE != 0,
            mask,
            for_trustee,
        });
    }
    Ok(out)
}

/// Make sure the AppContainer SID can read (and, for `execute`, execute)
/// `path`, through one handle to the file itself:
///
/// 1. open it without following a reparse point and refuse it if it is one
///    (`GetFileInformationByHandle`);
/// 2. read its DACL (`GetSecurityInfo`) and walk the ACEs in order for the
///    container SID and `ALL APPLICATION PACKAGES`, honoring explicit
///    denies; nothing is changed when the access is already effective (for
///    a directory: through an ACE its files inherit; for example
///    `C:\Program Files` for a non-administrator) or the DACL is null;
/// 3. otherwise merge an allow ACE (inheritable on a directory) and write it
///    back through the same handle (`SetSecurityInfo`).
fn grant(path: &Path, sid: PSID, execute: bool) -> Result<(), String> {
    let needed = FILE_GENERIC_READ | if execute { FILE_GENERIC_EXECUTE } else { 0 };
    let (handle, can_write_dac) = open_grant_target(path)?;
    let h = handle.as_raw_handle() as HANDLE;
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: `h` is a live handle owned by `handle`; `info` is writable.
    if unsafe { GetFileInformationByHandle(h, &raw mut info) } == 0 {
        return Err(last_error("GetFileInformationByHandle"));
    }
    if info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(format!(
            "refusing to grant a reparse point: {}",
            path.display()
        ));
    }
    let is_dir = info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY != 0;
    let mut dacl: *mut ACL = std::ptr::null_mut();
    let mut sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: `h` was opened with `READ_CONTROL`; out pointers are valid;
    // `sd` is freed by `SecurityDescriptor` and `dacl` points into it.
    let rc = unsafe {
        GetSecurityInfo(
            h,
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &raw mut dacl,
            std::ptr::null_mut(),
            &raw mut sd,
        )
    };
    if rc != ERROR_SUCCESS {
        return Err(format!("GetSecurityInfo {}: {rc}", path.display()));
    }
    let _sd = SecurityDescriptor(sd);
    // A null DACL grants everyone full access: nothing to add.
    if dacl.is_null() {
        return Ok(());
    }
    let aap = all_application_packages_sid();
    let mut trustees = vec![sid];
    trustees.extend(aap.as_ref().map(|a| a.0));
    // A directory counts as granted only through an allow ACE its files
    // inherit (`OBJECT_INHERIT_ACE`).
    if winsec::already_granted(&dacl_aces(dacl, &trustees)?, needed, is_dir) {
        return Ok(());
    }
    if !can_write_dac {
        return Err(format!(
            "the AppContainer lacks access to {} and this process may not change its DACL",
            path.display()
        ));
    }
    let access = EXPLICIT_ACCESS_W {
        grfAccessPermissions: needed,
        grfAccessMode: GRANT_ACCESS,
        grfInheritance: if is_dir {
            SUB_CONTAINERS_AND_OBJECTS_INHERIT
        } else {
            NO_INHERITANCE
        },
        Trustee: TRUSTEE_W {
            pMultipleTrustee: std::ptr::null_mut(),
            MultipleTrusteeOperation: NO_MULTIPLE_TRUSTEE,
            TrusteeForm: TRUSTEE_IS_SID,
            TrusteeType: TRUSTEE_IS_UNKNOWN,
            ptstrName: sid.cast(),
        },
    };
    let mut new_dacl: *mut ACL = std::ptr::null_mut();
    // SAFETY: one valid entry; `dacl` is valid while `_sd` lives; `new_dacl`
    // is freed with `LocalFree` below.
    let rc = unsafe { SetEntriesInAclW(1, &raw const access, dacl, &raw mut new_dacl) };
    let result = if rc == ERROR_SUCCESS {
        // SAFETY: `h` was opened with `WRITE_DAC`; `new_dacl` is a valid ACL.
        let rc = unsafe {
            SetSecurityInfo(
                h,
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                new_dacl,
                std::ptr::null(),
            )
        };
        if rc == ERROR_SUCCESS {
            Ok(())
        } else {
            Err(format!("SetSecurityInfo {}: {rc}", path.display()))
        }
    } else {
        Err(format!("SetEntriesInAclW: {rc}"))
    };
    // SAFETY: allocated by the system with `LocalAlloc` semantics; null is
    // accepted.
    unsafe { LocalFree(new_dacl.cast()) };
    result
}

/// Job Object for one worker. Kill-on-close and die-on-unhandled-exception
/// always apply; the one-process limit and the UI restrictions are sandbox
/// restrictions and apply only when the policy enables the sandbox.
fn create_job(policy: &SandboxPolicy) -> Result<OwnedHandle, String> {
    // SAFETY: anonymous job with default security.
    let h = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if h.is_null() {
        return Err(last_error("CreateJobObjectW"));
    }
    // SAFETY: `h` is a new, owned job handle.
    let job = unsafe { OwnedHandle::from_raw_handle(h.cast()) };
    let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    info.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
    if policy.enabled {
        info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
        info.BasicLimitInformation.ActiveProcessLimit = 1;
    }
    if let Some(limit) = policy.memory_limit_bytes {
        info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        info.ProcessMemoryLimit = usize::try_from(limit).unwrap_or(usize::MAX);
    }
    // SAFETY: `info` is the structure matching the information class.
    let ok = unsafe {
        SetInformationJobObject(
            h,
            JobObjectExtendedLimitInformation,
            (&raw const info).cast::<c_void>(),
            u32::try_from(size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>()).unwrap_or(0),
        )
    };
    if ok == 0 {
        return Err(last_error("SetInformationJobObject(limits)"));
    }
    if !policy.enabled {
        return Ok(job);
    }
    let ui = JOBOBJECT_BASIC_UI_RESTRICTIONS {
        UIRestrictionsClass: JOB_OBJECT_UILIMIT_DESKTOP
            | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS
            | JOB_OBJECT_UILIMIT_EXITWINDOWS
            | JOB_OBJECT_UILIMIT_GLOBALATOMS
            | JOB_OBJECT_UILIMIT_HANDLES
            | JOB_OBJECT_UILIMIT_READCLIPBOARD
            | JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
            | JOB_OBJECT_UILIMIT_WRITECLIPBOARD,
    };
    // SAFETY: `ui` is the structure matching the information class.
    let ok = unsafe {
        SetInformationJobObject(
            h,
            JobObjectBasicUIRestrictions,
            (&raw const ui).cast::<c_void>(),
            u32::try_from(size_of::<JOBOBJECT_BASIC_UI_RESTRICTIONS>()).unwrap_or(0),
        )
    };
    if ok == 0 {
        return Err(last_error("SetInformationJobObject(ui)"));
    }
    Ok(job)
}

/// Owns an initialized attribute list and deletes it on drop.
struct AttributeList {
    buf: Vec<u64>,
}

impl AttributeList {
    fn new(count: u32) -> Result<Self, String> {
        let mut size = 0usize;
        // SAFETY: size query with a null list; failure with
        // ERROR_INSUFFICIENT_BUFFER is the documented protocol.
        unsafe { InitializeProcThreadAttributeList(std::ptr::null_mut(), count, 0, &raw mut size) };
        let mut buf = vec![0u64; size.div_ceil(8).max(1)];
        // SAFETY: `buf` has at least `size` bytes, 8-byte aligned.
        let ok = unsafe {
            InitializeProcThreadAttributeList(
                buf.as_mut_ptr().cast::<c_void>(),
                count,
                0,
                &raw mut size,
            )
        };
        if ok == 0 {
            return Err(last_error("InitializeProcThreadAttributeList"));
        }
        Ok(Self { buf })
    }

    fn ptr(&mut self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        self.buf.as_mut_ptr().cast::<c_void>()
    }

    /// # Safety
    /// `value` must stay valid and unmoved until the process is created.
    unsafe fn set(
        &mut self,
        attribute: u32,
        value: *const c_void,
        size: usize,
    ) -> Result<(), String> {
        // SAFETY: the caller guarantees `value` lives long enough; the list
        // was initialized with room for this attribute.
        let ok = unsafe {
            UpdateProcThreadAttribute(
                self.ptr(),
                0,
                attribute as usize,
                value,
                size,
                std::ptr::null_mut(),
                std::ptr::null(),
            )
        };
        if ok == 0 {
            Err(last_error("UpdateProcThreadAttribute"))
        } else {
            Ok(())
        }
    }
}

impl Drop for AttributeList {
    fn drop(&mut self) {
        // SAFETY: the list was initialized in `new`.
        unsafe { DeleteProcThreadAttributeList(self.ptr()) };
    }
}

fn system32() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("SystemRoot")?).join("System32");
    dir.is_dir().then_some(dir)
}

/// Launch the worker suspended, inside the AppContainer (when the policy
/// enables the sandbox) and the Job Object, then resume it.
pub(crate) fn launch(
    program: &Path,
    env: &[(String, String)],
    policy: &SandboxPolicy,
    grants: &[(PathBuf, bool)],
) -> Result<Launched, EngineError> {
    let sandbox = |m: String| EngineError::Sandbox { message: m };
    let spawn_err = |m: String| EngineError::WorkerExited { message: m };

    let container = if policy.enabled {
        let setup = appcontainer_sid(program).and_then(|sid| {
            for (path, execute) in grants {
                if !path.exists() {
                    // A strict policy never silently drops a grant; a
                    // relaxed one skips targets that do not exist.
                    if policy.is_strict() {
                        return Err(format!("grant target missing: {}", path.display()));
                    }
                    continue;
                }
                grant(path, sid.0, *execute)?;
            }
            Ok(sid)
        });
        match setup {
            Ok(sid) => Some(sid),
            Err(e) if policy.is_strict() => {
                return Err(sandbox(format!("appcontainer unavailable: {e}")));
            }
            Err(_) => None,
        }
    } else {
        None
    };
    let job = create_job(policy).map_err(sandbox)?;

    let pipe = |what: &str| std::io::pipe().map_err(|e| spawn_err(format!("{what} pipe: {e}")));
    let (child_in, parent_in) = pipe("stdin")?;
    let (parent_out, child_out) = pipe("stdout")?;
    let (parent_err, child_err) = pipe("stderr")?;
    let handles: [HANDLE; 3] = [
        child_in.as_raw_handle() as HANDLE,
        child_out.as_raw_handle() as HANDLE,
        child_err.as_raw_handle() as HANDLE,
    ];
    for h in handles {
        // SAFETY: `h` is an open pipe handle owned by this function.
        if unsafe { SetHandleInformation(h, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) } == 0 {
            return Err(spawn_err(last_error("SetHandleInformation")));
        }
    }

    // Creation-time mitigations (in addition to the worker's own read-back):
    // these hold from the first instruction, before any DLL runs.
    let mitigations: u64 = MITIGATION_STRICT_HANDLE_CHECKS_ALWAYS_ON
        | MITIGATION_EXTENSION_POINT_DISABLE_ALWAYS_ON
        | MITIGATION_IMAGE_LOAD_NO_REMOTE_ALWAYS_ON
        | MITIGATION_IMAGE_LOAD_NO_LOW_LABEL_ALWAYS_ON
        | MITIGATION_IMAGE_LOAD_PREFER_SYSTEM32_ALWAYS_ON;
    let child_policy: u32 = CHILD_PROCESS_RESTRICTED;
    let mitigate_at_creation = policy.enabled;
    let mut attrs = AttributeList::new(
        1 + u32::from(container.is_some()) + 2 * u32::from(mitigate_at_creation),
    )
    .map_err(spawn_err)?;
    // SAFETY: `handles` lives until after `CreateProcessW`.
    unsafe {
        attrs.set(
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            handles.as_ptr().cast(),
            size_of_val(&handles),
        )
    }
    .map_err(spawn_err)?;
    let caps = container.as_ref().map(|sid| SECURITY_CAPABILITIES {
        AppContainerSid: sid.0,
        Capabilities: std::ptr::null_mut(),
        CapabilityCount: 0,
        Reserved: 0,
    });
    if let Some(c) = &caps {
        // SAFETY: `caps` and the SID it points to live until after
        // `CreateProcessW`.
        unsafe {
            attrs.set(
                PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
                (c as *const SECURITY_CAPABILITIES).cast(),
                size_of::<SECURITY_CAPABILITIES>(),
            )
        }
        .map_err(spawn_err)?;
    }
    if mitigate_at_creation {
        // SAFETY: `mitigations` and `child_policy` are locals that live
        // until after `CreateProcessW`; sizes match the documented types
        // (`DWORD64` and `DWORD`).
        let set = unsafe {
            attrs
                .set(
                    PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY,
                    (&raw const mitigations).cast(),
                    size_of::<u64>(),
                )
                .and_then(|()| {
                    attrs.set(
                        PROC_THREAD_ATTRIBUTE_CHILD_PROCESS_POLICY,
                        (&raw const child_policy).cast(),
                        size_of::<u32>(),
                    )
                })
        };
        if let Err(e) = set
            && policy.is_strict()
        {
            return Err(sandbox(format!("creation-time mitigations: {e}")));
        }
    }

    let mut si = STARTUPINFOEXW::default();
    si.StartupInfo.cb = u32::try_from(size_of::<STARTUPINFOEXW>()).unwrap_or(0);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = handles[0];
    si.StartupInfo.hStdOutput = handles[1];
    si.StartupInfo.hStdError = handles[2];
    si.lpAttributeList = attrs.ptr();

    let app = wide(program.as_os_str());
    // argv[0] from the exact UTF-16 path (never a lossy display string);
    // Windows paths cannot contain `"`, so quoting is unambiguous.
    let mut cmdline: Vec<u16> = Vec::new();
    cmdline.push(u16::from(b'"'));
    cmdline.extend(program.as_os_str().encode_wide());
    cmdline.push(u16::from(b'"'));
    cmdline.extend(OsStr::new(&format!(" {WORKER_FLAG}")).encode_wide());
    cmdline.push(0);
    // An AppContainer launch also needs the profile and temp variables,
    // which Windows redirects into the container's own folder.
    let env =
        winsec::with_appcontainer_bootstrap(env, container.is_some(), |k| std::env::var(k).ok());
    let block = winsec::environment_block(&env);
    let cwd = system32().map(|d| wide(d.as_os_str()));
    let mut pi = PROCESS_INFORMATION::default();
    // SAFETY: every pointer is valid for the call: NUL-terminated `app`,
    // mutable `cmdline`, a double-NUL UTF-16 environment block, an
    // initialized STARTUPINFOEXW whose attribute list and inherited handles
    // are alive, and a writable PROCESS_INFORMATION.
    let ok = unsafe {
        CreateProcessW(
            app.as_ptr(),
            cmdline.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            1,
            CREATE_SUSPENDED
                | EXTENDED_STARTUPINFO_PRESENT
                | CREATE_UNICODE_ENVIRONMENT
                | DETACHED_PROCESS,
            block.as_ptr().cast(),
            cwd.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            (&raw const si).cast(),
            &raw mut pi,
        )
    };
    let create_error = (ok == 0).then(|| last_error("CreateProcessW"));
    drop(attrs);
    drop((child_in, child_out, child_err));
    if let Some(e) = create_error {
        return Err(spawn_err(format!("spawn {}: {e}", program.display())));
    }
    // SAFETY: both handles were just returned by `CreateProcessW` and are
    // owned here.
    let (process, thread) = unsafe {
        (
            OwnedHandle::from_raw_handle(pi.hProcess.cast()),
            OwnedHandle::from_raw_handle(pi.hThread.cast()),
        )
    };
    let kill = |why: String| {
        // SAFETY: the process handle is valid; the suspended process never ran.
        unsafe { TerminateProcess(pi.hProcess, 1) };
        Err(sandbox(why))
    };
    // SAFETY: valid job and process handles.
    if unsafe { AssignProcessToJobObject(job.as_raw_handle() as HANDLE, pi.hProcess) } == 0 {
        return kill(last_error("AssignProcessToJobObject"));
    }
    // SAFETY: valid thread handle of the suspended primary thread.
    if unsafe { ResumeThread(thread.as_raw_handle() as HANDLE) } == u32::MAX {
        return kill(last_error("ResumeThread"));
    }
    drop(thread);
    Ok(Launched {
        child: WorkerChild {
            process,
            pid: pi.dwProcessId,
            _job: job,
        },
        stdin: Box::new(parent_in),
        stdout: Box::new(parent_out),
        stderr: Box::new(parent_err),
        facts: LaunchFacts {
            job_object: true,
            handle_list: true,
        },
    })
}

// ---------------------------------------------------------------------------
// Worker side
// ---------------------------------------------------------------------------

/// `_exit` equivalent: no DLL detach notifications, no CRT `atexit`, no C++
/// static destructors while the engine thread may be inside `llama_decode`.
pub(crate) fn hard_exit(code: u8) -> ! {
    // SAFETY: terminating the current process has no preconditions.
    unsafe { TerminateProcess(GetCurrentProcess(), u32::from(code)) };
    std::process::abort()
}

/// Keep a private duplicate of stdout for frames and point both the Win32
/// stdout handle and CRT descriptor 1 at stderr, so native `printf` output
/// never reaches the protocol pipe.
pub(crate) fn take_protocol_stdout() -> std::io::Result<ProtoOut> {
    std::io::stdout().flush()?;
    // SAFETY: plain queries of this process's pseudo-handle and its standard
    // output handle; the result is checked below.
    let (me, out) = unsafe { (GetCurrentProcess(), GetStdHandle(STD_OUTPUT_HANDLE)) };
    if out.is_null() || out == INVALID_HANDLE_VALUE {
        return Err(std::io::Error::other("no stdout handle"));
    }
    let mut dup: HANDLE = std::ptr::null_mut();
    // SAFETY: `out` is this process's live stdout handle and `dup` is a
    // valid out pointer; the duplicate is a new handle owned below.
    if unsafe { DuplicateHandle(me, out, me, &raw mut dup, 0, 0, DUPLICATE_SAME_ACCESS) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `dup` is a freshly duplicated handle that nothing else owns.
    let file = unsafe { std::fs::File::from_raw_handle(dup.cast()) };
    // SAFETY: UCRT call on two valid CRT descriptors: it closes descriptor
    // 1's old handle (`out`, which the duplicate above outlives), points
    // descriptor 1 at stderr, and updates `STD_OUTPUT_HANDLE` itself.
    if unsafe { _dup2(2, 1) } != 0 {
        return Err(std::io::Error::other("_dup2(2, 1) failed"));
    }
    // Defensive: should a C runtime leave the Win32 handle untouched, point
    // it at stderr as well. `out` is only compared, never used, here.
    // SAFETY: plain standard handle queries and update for this process.
    unsafe {
        if GetStdHandle(STD_OUTPUT_HANDLE) == out
            && SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE)) == 0
        {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(Box::new(file))
}

fn token_is_appcontainer() -> bool {
    let mut token: HANDLE = std::ptr::null_mut();
    // SAFETY: query access to this process's own token; checked.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &raw mut token) } == 0 {
        return false;
    }
    // SAFETY: `token` is a new handle owned here.
    let token = unsafe { OwnedHandle::from_raw_handle(token.cast()) };
    let mut value = 0u32;
    let mut len = 0u32;
    // SAFETY: `value` is a 4-byte buffer as required by TokenIsAppContainer.
    let ok = unsafe {
        GetTokenInformation(
            token.as_raw_handle() as HANDLE,
            TokenIsAppContainer,
            (&raw mut value).cast::<c_void>(),
            4,
            &raw mut len,
        )
    };
    ok != 0 && value != 0
}

fn mitigate<T>(policy: PROCESS_MITIGATION_POLICY, value: &T) -> bool {
    // SAFETY: `value` is the structure matching `policy`; the system copies it.
    unsafe {
        SetProcessMitigationPolicy(policy, (value as *const T).cast::<c_void>(), size_of::<T>())
            != 0
    }
}

/// Read one mitigation policy of this process back; `None` on failure.
fn query<T: Default>(policy: PROCESS_MITIGATION_POLICY) -> Option<T> {
    let mut value = T::default();
    // SAFETY: `value` is the structure matching `policy`, writable for
    // `size_of::<T>()` bytes.
    let ok = unsafe {
        GetProcessMitigationPolicy(
            GetCurrentProcess(),
            policy,
            (&raw mut value).cast::<c_void>(),
            size_of::<T>(),
        )
    };
    (ok != 0).then_some(value)
}

/// The mitigation policies in effect, read back from the kernel.
fn effective_mitigations(gpu: bool) -> Vec<(&'static str, bool)> {
    let child = query::<PROCESS_MITIGATION_CHILD_PROCESS_POLICY>(ProcessChildProcessPolicy)
        .is_some_and(|v| {
            // SAFETY: `Flags` is the always-initialized 32-bit view of the union.
            let flags = unsafe { v.Anonymous.Flags };
            flags & 1 != 0
        });
    let ext = query::<PROCESS_MITIGATION_EXTENSION_POINT_DISABLE_POLICY>(
        ProcessExtensionPointDisablePolicy,
    )
    .is_some_and(|v| {
        // SAFETY: `Flags` is the always-initialized 32-bit view of the union.
        let flags = unsafe { v.Anonymous.Flags };
        flags & 1 != 0
    });
    // Every requested bit must be in effect: no remote and no low-label
    // images plus PreferSystem32; strict handle checks raising on invalid
    // handles, permanently (both bits, as requested at creation).
    let image =
        query::<PROCESS_MITIGATION_IMAGE_LOAD_POLICY>(ProcessImageLoadPolicy).is_some_and(|v| {
            // SAFETY: `Flags` is the always-initialized 32-bit view of the union.
            let flags = unsafe { v.Anonymous.Flags };
            winsec::mitigation_flags_ok(flags, IMAGE_LOAD_FLAGS)
        });
    let handles =
        query::<PROCESS_MITIGATION_STRICT_HANDLE_CHECK_POLICY>(ProcessStrictHandleCheckPolicy)
            .is_some_and(|v| {
                // SAFETY: `Flags` is the always-initialized 32-bit view of the union.
                let flags = unsafe { v.Anonymous.Flags };
                winsec::mitigation_flags_ok(flags, STRICT_HANDLE_FLAGS)
            });
    let mut out = vec![
        ("no_child_processes", child),
        ("extension_points_disabled", ext),
        ("image_load_restricted", image),
        ("strict_handle_checks", handles),
    ];
    if !gpu {
        let dynamic = query::<PROCESS_MITIGATION_DYNAMIC_CODE_POLICY>(ProcessDynamicCodePolicy)
            .is_some_and(|v| {
                // SAFETY: `Flags` is the always-initialized 32-bit view of the union.
                let flags = unsafe { v.Anonymous.Flags };
                flags & 1 != 0
            });
        out.push(("dynamic_code_prohibited", dynamic));
    }
    out
}

/// A TCP connect to the loopback discard port must be refused by the
/// AppContainer (permission denied, or dropped until the timeout). Without
/// the container it would be actively refused (nothing listens there).
fn network_denied() -> bool {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], 9));
    match std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(1000)) {
        Ok(_) => false,
        Err(e) => matches!(
            e.kind(),
            std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::TimedOut
        ),
    }
}

/// Confirm the AppContainer token, apply and read back the process
/// mitigation policies, and self-test the network denial.
pub(crate) fn apply_sandbox(
    policy: &SandboxPolicy,
    gpu: bool,
    report: &mut SandboxReport,
) -> Result<(), EngineError> {
    report.os = "windows".to_owned();
    report.platform_hook = "windows_appcontainer_job".to_owned();
    report.landlock = "unsupported_os".to_owned();
    report.gpu_access = gpu;
    if !policy.enabled {
        report.network = "disabled".to_owned();
        report.filesystem = "disabled".to_owned();
        return Ok(());
    }
    // Most policies are already on from process creation (setting them
    // again is harmless); dynamic code is prohibited here, after the loader
    // and CRT are up, and never with GPU access (drivers may JIT).
    mitigate(
        ProcessChildProcessPolicy,
        &PROCESS_MITIGATION_CHILD_PROCESS_POLICY {
            Anonymous: PROCESS_MITIGATION_CHILD_PROCESS_POLICY_0 { Flags: 1 },
        },
    );
    mitigate(
        ProcessExtensionPointDisablePolicy,
        &PROCESS_MITIGATION_EXTENSION_POINT_DISABLE_POLICY {
            Anonymous: PROCESS_MITIGATION_EXTENSION_POINT_DISABLE_POLICY_0 { Flags: 1 },
        },
    );
    // NoRemoteImages | NoLowMandatoryLabelImages | PreferSystem32Images
    mitigate(
        ProcessImageLoadPolicy,
        &PROCESS_MITIGATION_IMAGE_LOAD_POLICY {
            Anonymous: PROCESS_MITIGATION_IMAGE_LOAD_POLICY_0 {
                Flags: IMAGE_LOAD_FLAGS,
            },
        },
    );
    mitigate(
        ProcessStrictHandleCheckPolicy,
        &PROCESS_MITIGATION_STRICT_HANDLE_CHECK_POLICY {
            Anonymous: PROCESS_MITIGATION_STRICT_HANDLE_CHECK_POLICY_0 {
                Flags: STRICT_HANDLE_FLAGS,
            },
        },
    );
    if !gpu {
        mitigate(
            ProcessDynamicCodePolicy,
            &PROCESS_MITIGATION_DYNAMIC_CODE_POLICY {
                Anonymous: PROCESS_MITIGATION_DYNAMIC_CODE_POLICY_0 { Flags: 1 },
            },
        );
    }
    let effective = effective_mitigations(gpu);
    let missing: Vec<&str> = effective
        .iter()
        .filter(|(_, on)| !on)
        .map(|(n, _)| *n)
        .collect();
    report.details = effective
        .iter()
        .filter(|(_, on)| *on)
        .map(|(n, _)| (*n).to_owned())
        .collect();
    report.appcontainer = token_is_appcontainer();
    let net_ok = report.appcontainer && network_denied();
    report
        .details
        .push(format!("self_test_network_denied={net_ok}"));
    if report.appcontainer {
        report.network = if net_ok { "denied" } else { "not_enforced" }.to_owned();
        report.filesystem = "appcontainer_acl".to_owned();
    } else {
        report.network = "not_enforced".to_owned();
        report.filesystem = "not_enforced".to_owned();
    }
    if policy.is_strict() {
        if !report.appcontainer {
            return Err(EngineError::Sandbox {
                message: "worker token is not an AppContainer token".to_owned(),
            });
        }
        if !missing.is_empty() {
            return Err(EngineError::Sandbox {
                message: format!("mitigation policies not in effect: {missing:?}"),
            });
        }
        if !net_ok {
            return Err(EngineError::Sandbox {
                message: "network self-test: a TCP connect was not denied (is the Windows \
                          Firewall service, MpsSvc, stopped or disabled? AppContainer \
                          network isolation depends on it)"
                    .to_owned(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{APPCONTAINER_PREFIX, appcontainer_name};
    use std::path::Path;

    #[test]
    fn appcontainer_name_has_a_128_bit_hash() {
        let name = appcontainer_name(Path::new(r"C:\nonexistent\llamacage-worker.exe"));
        let hex = name
            .strip_prefix(APPCONTAINER_PREFIX)
            .and_then(|h| h.strip_prefix('.'))
            .expect("prefix");
        assert_eq!(hex.len(), 32);
        assert!(hex.bytes().all(|b| b.is_ascii_hexdigit()));
        // Case-folded: the same path in another case maps to the same name.
        assert_eq!(
            name,
            appcontainer_name(Path::new(r"C:\NONEXISTENT\LLAMACAGE-WORKER.EXE"))
        );
        // AppContainer names are limited to 64 characters.
        assert!(name.len() <= 64);
    }
}
