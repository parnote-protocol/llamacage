// SPDX-License-Identifier: MIT OR Apache-2.0

//! Platform-independent decisions behind the Windows containment in
//! `worker/windows.rs`, kept free of FFI so they are unit tested on every OS:
//!
//! - [`granted_rights`]: the rights a DACL effectively grants a set of
//!   trustees (the AppContainer SID and `ALL APPLICATION PACKAGES`), walking
//!   the ACEs in order the way the kernel access check does, so an explicit
//!   deny is never counted as granted. It replaces
//!   `GetEffectiveRightsFromAclW`, which fails with `ERROR_NONE_MAPPED`
//!   (1332) for derived AppContainer SIDs and evaluates one trustee at a
//!   time.
//! - [`mitigation_flags_ok`]: the read-back check of process mitigation
//!   policy flags against the exact bits requested.
//! - [`with_appcontainer_bootstrap`] and [`environment_block`]: the worker's
//!   minimal environment and its `CreateProcessW` UTF-16 block.

#![forbid(unsafe_code)]
#![cfg_attr(not(windows), allow(dead_code))]

/// `GENERIC_READ`.
pub(crate) const GENERIC_READ: u32 = 0x8000_0000;
/// `GENERIC_WRITE`.
pub(crate) const GENERIC_WRITE: u32 = 0x4000_0000;
/// `GENERIC_EXECUTE`.
pub(crate) const GENERIC_EXECUTE: u32 = 0x2000_0000;
/// `GENERIC_ALL`.
pub(crate) const GENERIC_ALL: u32 = 0x1000_0000;
/// `FILE_GENERIC_READ`.
pub(crate) const FILE_GENERIC_READ: u32 = 0x0012_0089;
/// `FILE_GENERIC_WRITE`.
pub(crate) const FILE_GENERIC_WRITE: u32 = 0x0012_0116;
/// `FILE_GENERIC_EXECUTE`.
pub(crate) const FILE_GENERIC_EXECUTE: u32 = 0x0012_00A0;
/// `FILE_ALL_ACCESS`.
pub(crate) const FILE_ALL_ACCESS: u32 = 0x001F_01FF;

/// `ImageLoadPolicy` flags set at creation and by the worker:
/// `NoRemoteImages | NoLowMandatoryLabelImages | PreferSystem32Images`.
pub(crate) const IMAGE_LOAD_FLAGS: u32 = 0b111;
/// `StrictHandleCheckPolicy` flags set at creation (`ALWAYS_ON`) and by the
/// worker: `RaiseExceptionOnInvalidHandleReference |
/// HandleExceptionsPermanentlyEnabled`.
pub(crate) const STRICT_HANDLE_FLAGS: u32 = 0b11;

/// Whether every requested mitigation flag bit is in effect.
#[must_use]
pub(crate) fn mitigation_flags_ok(actual: u32, requested: u32) -> bool {
    actual & requested == requested
}

/// Variables `CreateProcessW` requires in the environment block of an
/// AppContainer process: it reads them to redirect the container's profile
/// and temporary directories into its private `AC` folder, and fails with
/// `ERROR_ENVVAR_NOT_FOUND` (203) when one is missing.
pub(crate) const APPCONTAINER_BOOTSTRAP_VARS: [&str; 4] =
    ["USERPROFILE", "LOCALAPPDATA", "TEMP", "TMP"];

/// `env` plus, for an AppContainer launch only, each of
/// [`APPCONTAINER_BOOTSTRAP_VARS`] that `env` does not already name
/// (case-insensitively), with the value from `lookup` (the parent's
/// environment). A missing or empty value is skipped. Nothing else is ever
/// added: no `PATH`, `APPDATA`, `PATHEXT`, tokens, or other parent
/// variables.
pub(crate) fn with_appcontainer_bootstrap(
    env: &[(String, String)],
    appcontainer: bool,
    lookup: impl Fn(&str) -> Option<String>,
) -> Vec<(String, String)> {
    let mut out = env.to_vec();
    if !appcontainer {
        return out;
    }
    for key in APPCONTAINER_BOOTSTRAP_VARS {
        if out.iter().any(|(k, _)| k.eq_ignore_ascii_case(key)) {
            continue;
        }
        if let Some(v) = lookup(key).filter(|v| !v.is_empty()) {
            out.push((key.to_owned(), v));
        }
    }
    out
}

/// The UTF-16 environment block for `CreateProcessW`
/// (`CREATE_UNICODE_ENVIRONMENT`): `NAME=value` entries, each NUL
/// terminated, sorted case-insensitively by name (uppercase), with one more
/// NUL at the end. Names are deduplicated case-insensitively, and the first
/// entry in `env` wins. Entries that cannot be encoded unambiguously are
/// skipped: an empty name, a name containing `=` or NUL, or a value
/// containing NUL. An empty `env` gives `[0, 0]`, a valid empty block.
pub(crate) fn environment_block(env: &[(String, String)]) -> Vec<u16> {
    let mut vars: Vec<&(String, String)> = Vec::with_capacity(env.len());
    for entry in env {
        let (k, v) = entry;
        if k.is_empty() || k.contains(['=', '\0']) || v.contains('\0') {
            continue;
        }
        if !vars
            .iter()
            .any(|(k, _)| k.to_uppercase() == entry.0.to_uppercase())
        {
            vars.push(entry);
        }
    }
    if vars.is_empty() {
        return vec![0, 0];
    }
    vars.sort_by_key(|(k, _)| k.to_uppercase());
    let mut block = Vec::new();
    for (k, v) in vars {
        block.extend(format!("{k}={v}").encode_utf16());
        block.push(0);
    }
    block.push(0);
    block
}

/// What one ACE means for the trustees being evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AceKind {
    /// `ACCESS_ALLOWED_ACE_TYPE`.
    Allowed,
    /// `ACCESS_DENIED_ACE_TYPE`, or a conditional (callback) deny, which is
    /// counted as a deny to stay conservative.
    Denied,
    /// An object deny ACE whose trustee is not evaluated here: the rights
    /// cannot be determined, so the DACL is treated as not granting.
    UnknownDeny,
    /// Anything else (conditional allows, audit and label ACEs): grants
    /// nothing.
    Other,
}

/// One ACE of a DACL, reduced to what [`granted_rights`] needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ace {
    /// Kind.
    pub(crate) kind: AceKind,
    /// `INHERIT_ONLY_ACE`: applies to children only, not to this object.
    pub(crate) inherit_only: bool,
    /// `OBJECT_INHERIT_ACE`: files created in (or moved into and re-ACLed
    /// within) a directory inherit it.
    pub(crate) object_inherit: bool,
    /// Access mask (generic bits are mapped with the file mapping).
    pub(crate) mask: u32,
    /// The ACE's SID is one of the evaluated trustees.
    pub(crate) for_trustee: bool,
}

/// Map generic access bits to file-specific rights.
#[must_use]
pub(crate) fn map_generic(mask: u32) -> u32 {
    let mut m = mask & !(GENERIC_READ | GENERIC_WRITE | GENERIC_EXECUTE | GENERIC_ALL);
    if mask & GENERIC_READ != 0 {
        m |= FILE_GENERIC_READ;
    }
    if mask & GENERIC_WRITE != 0 {
        m |= FILE_GENERIC_WRITE;
    }
    if mask & GENERIC_EXECUTE != 0 {
        m |= FILE_GENERIC_EXECUTE;
    }
    if mask & GENERIC_ALL != 0 {
        m |= FILE_ALL_ACCESS;
    }
    m
}

/// Rights the ACEs grant the evaluated trustees, walked in order: a bit is
/// granted by the first matching allow ACE that precedes every matching deny
/// ACE for it. For a `directory` target an allow ACE only counts when it
/// also carries `OBJECT_INHERIT_ACE`, since the worker needs the access on
/// the files inside it too, not on the directory alone. `None` when an ACE
/// makes the result undeterminable.
#[must_use]
pub(crate) fn granted_rights(aces: &[Ace], directory: bool) -> Option<u32> {
    let (mut granted, mut denied) = (0u32, 0u32);
    for ace in aces.iter().filter(|a| !a.inherit_only) {
        match ace.kind {
            AceKind::UnknownDeny => return None,
            AceKind::Other => {}
            _ if !ace.for_trustee => {}
            AceKind::Allowed if directory && !ace.object_inherit => {}
            AceKind::Allowed => granted |= map_generic(ace.mask) & !denied,
            AceKind::Denied => denied |= map_generic(ace.mask) & !granted,
        }
    }
    Some(granted)
}

/// Whether the ACEs already grant every bit of `needed` to the trustees
/// (for a `directory`, also to the files that inherit from it).
#[must_use]
pub(crate) fn already_granted(aces: &[Ace], needed: u32, directory: bool) -> bool {
    granted_rights(aces, directory).is_some_and(|g| g & needed == needed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ace(kind: AceKind, mask: u32, for_trustee: bool) -> Ace {
        Ace {
            kind,
            inherit_only: false,
            object_inherit: false,
            mask,
            for_trustee,
        }
    }

    const RX: u32 = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE;

    #[test]
    fn explicit_denies_are_never_counted_as_granted() {
        // Deny before allow (canonical order): the denied bits stay denied.
        let aces = [
            ace(AceKind::Denied, FILE_GENERIC_EXECUTE, true),
            ace(AceKind::Allowed, RX, true),
        ];
        assert!(already_granted(
            &aces,
            FILE_GENERIC_READ & !FILE_GENERIC_EXECUTE,
            false
        ));
        assert!(!already_granted(&aces, RX, false));
        // Allow before deny: the earlier allow wins for its bits.
        let aces = [
            ace(AceKind::Allowed, RX, true),
            ace(AceKind::Denied, FILE_GENERIC_EXECUTE, true),
        ];
        assert!(already_granted(&aces, RX, false));
        // A deny for the container SID also blocks an `ALL APPLICATION
        // PACKAGES` allow that follows it (both are evaluated trustees).
        let aces = [
            ace(AceKind::Denied, FILE_GENERIC_READ, true),
            ace(AceKind::Allowed, FILE_ALL_ACCESS, true),
        ];
        assert!(!already_granted(&aces, FILE_GENERIC_READ, false));
    }

    #[test]
    fn other_trustees_inherit_only_and_conditional_aces_grant_nothing() {
        let mut inherit_only = ace(AceKind::Allowed, RX, true);
        inherit_only.inherit_only = true;
        assert!(!already_granted(&[inherit_only], FILE_GENERIC_READ, false));
        assert!(!already_granted(
            &[ace(AceKind::Allowed, RX, false)],
            FILE_GENERIC_READ,
            false
        ));
        assert!(!already_granted(
            &[ace(AceKind::Other, RX, true)],
            FILE_GENERIC_READ,
            false
        ));
        // A deny for another trustee does not matter.
        let aces = [
            ace(AceKind::Denied, RX, false),
            ace(AceKind::Allowed, RX, true),
        ];
        assert!(already_granted(&aces, RX, false));
        // An undeterminable deny forces the explicit grant path.
        let aces = [
            ace(AceKind::UnknownDeny, RX, false),
            ace(AceKind::Allowed, RX, true),
        ];
        assert_eq!(granted_rights(&aces, false), None);
        assert!(!already_granted(&aces, FILE_GENERIC_READ, false));
    }

    #[test]
    fn generic_rights_are_mapped_to_file_rights() {
        assert!(already_granted(
            &[ace(AceKind::Allowed, GENERIC_READ | GENERIC_EXECUTE, true)],
            RX,
            false
        ));
        assert!(already_granted(
            &[ace(AceKind::Allowed, GENERIC_ALL, true)],
            RX,
            false
        ));
        assert!(!already_granted(
            &[ace(AceKind::Allowed, GENERIC_READ, true)],
            RX,
            false
        ));
        assert_eq!(map_generic(GENERIC_ALL), FILE_ALL_ACCESS);
    }

    #[test]
    fn mitigation_read_back_requires_every_requested_bit() {
        // Image load: NoRemote | NoLowLabel | PreferSystem32.
        assert!(mitigation_flags_ok(0b111, IMAGE_LOAD_FLAGS));
        assert!(mitigation_flags_ok(0b1111, IMAGE_LOAD_FLAGS));
        assert!(
            !mitigation_flags_ok(0b011, IMAGE_LOAD_FLAGS),
            "PreferSystem32 missing"
        );
        // Strict handle checks: raise on invalid handle and permanent.
        assert!(mitigation_flags_ok(0b11, STRICT_HANDLE_FLAGS));
        assert!(!mitigation_flags_ok(0b01, STRICT_HANDLE_FLAGS));
        assert!(!mitigation_flags_ok(0b10, STRICT_HANDLE_FLAGS));
    }

    /// A directory grant must reach the files inside it: an allow ACE that
    /// covers only the directory object (no `OBJECT_INHERIT_ACE`, for
    /// example `CONTAINER_INHERIT_ACE` alone) is not enough, while the same
    /// ACE fully grants a plain file.
    #[test]
    fn directory_targets_require_object_inherit() {
        let mut container_only = ace(AceKind::Allowed, RX, true);
        assert!(already_granted(&[container_only], RX, false));
        assert!(!already_granted(&[container_only], RX, true));
        container_only.object_inherit = true;
        assert!(already_granted(&[container_only], RX, true));
        // An inherit-only ACE never counts, even with object inheritance.
        container_only.inherit_only = true;
        assert!(!already_granted(&[container_only], RX, true));
        // Denies still apply to a directory whatever their inheritance flags.
        let mut allow = ace(AceKind::Allowed, RX, true);
        allow.object_inherit = true;
        let aces = [ace(AceKind::Denied, FILE_GENERIC_EXECUTE, true), allow];
        assert!(!already_granted(&aces, RX, true));
    }

    fn kv(k: &str, v: &str) -> (String, String) {
        (k.to_owned(), v.to_owned())
    }

    fn decode(block: &[u16]) -> Vec<String> {
        assert_eq!(block.last(), Some(&0));
        let body = &block[..block.len() - 1];
        body.split(|&c| c == 0)
            .filter(|s| !s.is_empty())
            .map(String::from_utf16_lossy)
            .collect()
    }

    #[test]
    fn environment_block_skips_malformed_entries() {
        let env = [
            kv("", "empty-name"),
            kv("A=B", "name-with-equals"),
            kv("=C:", "drive-cwd"),
            kv("N\0UL", "name-with-nul"),
            kv("V", "value\0with-nul"),
            kv("OK", "1"),
            kv("v", "later-valid"),
        ];
        let block = environment_block(&env);
        assert_eq!(decode(&block), vec!["OK=1", "v=later-valid"]);
        assert_eq!(environment_block(&[kv("", "x")]), vec![0, 0]);
    }

    #[test]
    fn empty_environment_block_is_double_nul() {
        assert_eq!(environment_block(&[]), vec![0, 0]);
    }

    #[test]
    fn environment_block_sorts_and_dedups_case_insensitively() {
        let env = [
            kv("b_var", "2"),
            kv("SystemRoot", "C:\\Windows"),
            kv("A_VAR", "1"),
            kv("SYSTEMROOT", "ignored"),
            kv("Temp", "t"),
        ];
        let block = environment_block(&env);
        assert_eq!(
            decode(&block),
            vec!["A_VAR=1", "b_var=2", "SystemRoot=C:\\Windows", "Temp=t"]
        );
        // Every entry is NUL terminated and the block ends with one more NUL.
        assert_eq!(&block[block.len() - 2..], &[0, 0]);
        // Non-ASCII values survive as UTF-16.
        let block = environment_block(&[kv("X", "\u{e9}\u{65e5}")]);
        assert_eq!(decode(&block), vec!["X=\u{e9}\u{65e5}"]);
    }

    #[test]
    fn appcontainer_launch_adds_only_the_bootstrap_variables() {
        let parent = |k: &str| match k {
            "USERPROFILE" => Some("C:\\Users\\u".to_owned()),
            "LOCALAPPDATA" => Some("C:\\Users\\u\\AppData\\Local".to_owned()),
            "TEMP" => Some("C:\\Temp".to_owned()),
            "TMP" => Some(String::new()),
            "PATH" | "APPDATA" | "PATHEXT" | "GITHUB_TOKEN" => Some("leak".to_owned()),
            _ => None,
        };
        let base = vec![kv("LLAMACAGE_PARENT_PID", "1"), kv("temp", "C:\\Mine")];
        let env = with_appcontainer_bootstrap(&base, true, parent);
        let names: Vec<&str> = env.iter().map(|(k, _)| k.as_str()).collect();
        // `temp` is already present (case-insensitively) and keeps its value;
        // an empty `TMP` is skipped; nothing outside the bootstrap set leaks.
        assert_eq!(
            names,
            vec![
                "LLAMACAGE_PARENT_PID",
                "temp",
                "USERPROFILE",
                "LOCALAPPDATA"
            ]
        );
        assert_eq!(env[1].1, "C:\\Mine");
        assert!(env.iter().all(|(_, v)| v != "leak"));
    }

    #[test]
    fn non_appcontainer_launch_passes_the_environment_through() {
        let base = vec![
            kv("LLAMACAGE_PARENT_PID", "1"),
            kv("SystemRoot", "C:\\Windows"),
        ];
        let env = with_appcontainer_bootstrap(&base, false, |_| Some("x".to_owned()));
        assert_eq!(env, base);
    }
}
