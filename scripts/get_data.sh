#!/usr/bin/env bash
# Download the Dakshina dataset (Google Research, CC BY-SA 4.0) and keep the Bangla part.
# The full archive is about 2 GB; Bangla is the first language in it.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
curl -L https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar \
  | tar -x -C data/raw --wildcards 'dakshina_dataset_v1.0/bn/*'
echo "Bangla data is in data/raw/dakshina_dataset_v1.0/bn"
