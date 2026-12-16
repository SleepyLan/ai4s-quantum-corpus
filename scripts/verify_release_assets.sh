#!/usr/bin/env bash
# Verify SHA256 checksums of downloaded GitHub Release v2.2 corpus archives
# and extract them into a target corpus root directory.
#
# Usage:
#   ./scripts/verify_release_assets.sh <download_dir> [extract_target_dir]
#
# Example:
#   gh release download v2.2 -D ./downloads
#   ./scripts/verify_release_assets.sh ./downloads ./ai4s_corpus_v2

set -euo pipefail

DOWNLOAD_DIR="${1:-.}"
TARGET_DIR="${2:-}"

if [[ ! -d "${DOWNLOAD_DIR}" ]]; then
    echo "[error] Download directory does not exist: ${DOWNLOAD_DIR}" >&2
    exit 1
fi
DOWNLOAD_DIR="$(cd "${DOWNLOAD_DIR}" && pwd)"

SHA_FILE="${DOWNLOAD_DIR}/RELEASE_SHA256SUMS.txt"
if [[ ! -f "${SHA_FILE}" ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    SHA_FILE="${SCRIPT_DIR}/../manifests/RELEASE_SHA256SUMS.txt"
fi

if [[ ! -f "${SHA_FILE}" ]]; then
    echo "[error] RELEASE_SHA256SUMS.txt not found in ${DOWNLOAD_DIR} or manifests/." >&2
    exit 1
fi

echo "[verify] Checking archive SHA256 checksums using ${SHA_FILE}..."
(
    cd "${DOWNLOAD_DIR}"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c "${SHA_FILE}"
    else
        shasum -a 256 -c "${SHA_FILE}"
    fi
)
echo "[verify] All archive SHA256 checksums PASSED."

if [[ -n "${TARGET_DIR}" ]]; then
    mkdir -p "${TARGET_DIR}"
    echo "[extract] Extracting core domain corpus -> ${TARGET_DIR}"
    tar -xf "${DOWNLOAD_DIR}/ai4s_corpus_v2.2_core_domain.tar" -C "${TARGET_DIR}"

    echo "[extract] Extracting post-training exports -> ${TARGET_DIR}"
    if command -v zstd >/dev/null 2>&1; then
        zstd -dc "${DOWNLOAD_DIR}/ai4s_corpus_v2.2_exports.tar.zst" | tar -xf - -C "${TARGET_DIR}"
    else
        echo "[error] zstd CLI is required to extract ai4s_corpus_v2.2_exports.tar.zst" >&2
        exit 1
    fi

    echo "[extract] Extracting Scheme-B general replay pool -> ${TARGET_DIR}"
    tar -xf "${DOWNLOAD_DIR}/ai4s_corpus_v2.2_replay_scheme_b.tar" -C "${TARGET_DIR}"

    echo "[verify] Checking inner shard SHA256 manifests (26 core + 7 exports + 4 replay = 37 files)..."
    CHECK_CMD="sha256sum"
    command -v sha256sum >/dev/null 2>&1 || CHECK_CMD="shasum -a 256"
    (cd "${TARGET_DIR}" && grep -v "  quarantine_v2/" manifests/checksums.sha256 | ${CHECK_CMD} -c -)
    (cd "${TARGET_DIR}/exports" && ${CHECK_CMD} -c checksums.sha256)
    (cd "${TARGET_DIR}/replay" && ${CHECK_CMD} -c checksums.sha256)
    echo "[done] AI4S Quantum Corpus V2.2 verified and ready at ${TARGET_DIR}."
fi
