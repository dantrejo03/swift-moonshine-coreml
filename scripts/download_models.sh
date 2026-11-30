#!/usr/bin/env bash
# Downloads the Core ML models, the decoder's tables and the tokenizer this version of MoonshineCoreML works with, from
# Hugging Face, into Models/ at the top of the repo (gitignored), where this repo's code looks for them. To put them
# somewhere else, such as an app's repo, pass that folder as the first argument. The folder is replaced whole, so give
# the models one of their own. Everything lands side by side, the tables included, as the transcriber expects them.
#
# Hugging Face caches every download (in ~/.cache/huggingface) by commit, so running this again, or going back to an
# earlier release, doesn't download anything.
set -euo pipefail

huggingface_repository=dantrejo03/moonshine-coreml
# The release, by commit: a commit can't change, where a tag can be moved to another commit.
release_commit=30f570913e33ceefa453b4330dfb8a099302eb1d

repository_root=$(cd "$(dirname "$0")/.." && pwd)
models_directory=${1:-$repository_root/Models}
models_directory=${models_directory%/}
partial_directory=$models_directory.partial

# The repo's own virtual environment if it has one, otherwise hf from the PATH.
if [[ -x $repository_root/.venv/bin/hf ]]; then
  hf=$repository_root/.venv/bin/hf
elif command -v hf > /dev/null; then
  hf=hf
else
  echo "Needs the Hugging Face CLI (hf). From the top of the repo:" >&2
  echo "  python3 -m venv .venv && .venv/bin/pip install huggingface_hub" >&2
  echo "or for the whole system: brew install huggingface-cli" >&2
  exit 1
fi

# The folder gets replaced whole, so refuse anything that holds more than models (Finder's .DS_Store aside).
# tokenizer.bin is the streaming models' tokenizer, from package 0.2.0 and earlier, so an old Models/ is replaced too.
if [[ -e $models_directory ]]; then
  if [[ ! -d $models_directory ]]; then
    echo "$models_directory is a file, not a folder." >&2
    exit 1
  fi
  unexpected_entries=$(find "$models_directory" -mindepth 1 -maxdepth 1 \
    ! -name "*.mlpackage" ! -name "*.f32" ! -name tokenizer.json ! -name tokenizer.bin ! -name .DS_Store)
  if [[ -n $unexpected_entries ]]; then
    echo "$models_directory holds more than models:" >&2
    echo "$unexpected_entries" >&2
    echo "This script replaces the whole folder, so give the models a folder of their own." >&2
    exit 1
  fi
fi

snapshot_directory=$("$hf" download "$huggingface_repository" --revision "$release_commit" \
  --include "*.mlpackage/*" --include "DecoderTables/*" --include tokenizer.json --quiet)

# Copy into a folder beside the destination, then swap it in, so an interrupted run never leaves a folder that looks
# complete. -L: the cache's files are symlinks to its blobs. -c: on APFS the copy is a clone and takes no extra space.
rm -rf "$partial_directory"
mkdir -p "$partial_directory"
cp -cRL "$snapshot_directory"/*.mlpackage "$snapshot_directory"/DecoderTables/*.f32 "$snapshot_directory"/tokenizer.json \
  "$partial_directory"
rm -rf "$models_directory"
mv "$partial_directory" "$models_directory"
echo "Models $release_commit are in $models_directory"
