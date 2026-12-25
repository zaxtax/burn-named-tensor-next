#!/bin/sh
# Fetches all-MiniLM-L6-v2 (about 91 MB of weights plus the vocabulary) into
# models/all-MiniLM-L6-v2, where examples/minilm_encoder.rs looks for it.
set -eu
dir=${1:-models/all-MiniLM-L6-v2}
base=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main
mkdir -p "$dir"
for f in model.safetensors vocab.txt config.json; do
    if [ -s "$dir/$f" ]; then
        echo "have $dir/$f"
        continue
    fi
    echo "fetching $f"
    curl -fL --progress-bar -o "$dir/$f" "$base/$f"
done
echo "done: $dir"
