// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pinned model manifest: Hugging Face repository, immutable revision,
//! file name, size, and SHA-256 for each tier.
//!
//! Values were read from the Hugging Face tree API (`lfs.oid`) of the pinned
//! revisions and the E2B file was re-hashed locally after download.

#![forbid(unsafe_code)]

use serde::Serialize;

use crate::hw::ModelTier;

/// One pinned single-file GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelManifest {
    /// Tier.
    pub tier: ModelTier,
    /// Hugging Face repository id.
    pub hf_repo: &'static str,
    /// Immutable 40-hex commit.
    pub revision: &'static str,
    /// File name inside the repository.
    pub filename: &'static str,
    /// Exact size in bytes.
    pub size_bytes: u64,
    /// Lowercase hex SHA-256.
    pub sha256: &'static str,
}

impl ModelManifest {
    /// Pinned HTTPS download URL.
    #[must_use]
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.hf_repo, self.revision, self.filename
        )
    }
}

/// `google/gemma-4-E2B-it-qat-q4_0-gguf`.
pub const GEMMA4_E2B_QAT: ModelManifest = ModelManifest {
    tier: ModelTier::E2B,
    hf_repo: "google/gemma-4-E2B-it-qat-q4_0-gguf",
    revision: "675cff42a74c774d6cb76f76d8eacb49b48c9b93",
    filename: "gemma-4-E2B_q4_0-it.gguf",
    size_bytes: 3_349_516_256,
    sha256: "fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634",
};

/// `google/gemma-4-E4B-it-qat-q4_0-gguf`.
pub const GEMMA4_E4B_QAT: ModelManifest = ModelManifest {
    tier: ModelTier::E4B,
    hf_repo: "google/gemma-4-E4B-it-qat-q4_0-gguf",
    revision: "4b4a2c1d584be7264f87aac328a1bc739ce81b6c",
    filename: "gemma-4-E4B_q4_0-it.gguf",
    size_bytes: 5_154_941_280,
    sha256: "676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee",
};

/// Manifest for a tier.
#[must_use]
pub const fn manifest_for(tier: ModelTier) -> &'static ModelManifest {
    match tier {
        ModelTier::E2B => &GEMMA4_E2B_QAT,
        ModelTier::E4B => &GEMMA4_E4B_QAT,
    }
}

/// SHA-256 of `assets/gemma4_chat_template.jinja`. The file is the verbatim
/// `tokenizer.chat_template` of both pinned GGUFs (identical in E2B and E4B).
pub const VENDORED_TEMPLATE_SHA256: &str =
    "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5";
