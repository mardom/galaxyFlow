#!/usr/bin/env bash
# Download and unpack the raw h277 z=0 snapshot (snapshot 00512, 2.22 GB) from EUDAT B2SHARE.
# Record 9c9ma-sex71 is Part 5 of the h277-g14 series (Part 1 is 0653h-as743).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
SNAP_DIR="${DATA_DIR}/h277_00512"
mkdir -p "${DATA_DIR}" "${SNAP_DIR}"

PARAM_URL="https://b2share.eudat.eu/records/9c9ma-sex71/files/h277.cosmo50cmb.3072g14HMbwK.param?download=1"
TAR_URL="https://b2share.eudat.eu/records/9c9ma-sex71/files/h277.g14.00512.tar.gz?download=1"

echo "Downloading h277 parameter file..."
curl -fL -C - "${PARAM_URL}" -o "${DATA_DIR}/h277.cosmo50cmb.3072g14HMbwK.param"

echo "Downloading h277 z=0 snapshot tarball (2.22 GB)..."
curl -fL -C - "${TAR_URL}" -o "${DATA_DIR}/h277.g14.00512.tar.gz"

echo "Unpacking snapshot into ${SNAP_DIR}..."
tar -xzf "${DATA_DIR}/h277.g14.00512.tar.gz" -C "${SNAP_DIR}"
cp "${DATA_DIR}/h277.cosmo50cmb.3072g14HMbwK.param" "${SNAP_DIR}/"

echo "Done! You can now run: uv run python src/extract_h277.py"
