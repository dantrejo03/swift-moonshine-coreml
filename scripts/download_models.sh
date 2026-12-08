#!/usr/bin/env bash

set -euo pipefail

huggingface_repository=dantrejo03/moonshine-streaming-tiny-coreml
# The release, by commit: a commit can't change, where a tag can be moved to another commit.
release_commit=a6be71762097bc3b62876834ade2a4fd94aa6ae4

repository_root=$(cd "$(dirname "$0")/.." && pwd)

exit_with_usage() {
  echo "Usage: $0 [--destination folder]" >&2
  echo "Downloads the batch models into <folder>/batch; the folder is Models/ at the top of the repo unless given." >&2
  exit 1
}

destination_directory=$repository_root/Models
while [[ $# -gt 0 ]]; do
  case $1 in
    --destination)
      [[ $# -ge 2 ]] || exit_with_usage
      destination_directory=$2
      shift 2
      ;;
    *)
      exit_with_usage
      ;;
  esac
done
models_directory=${destination_directory%/}/batch

# Never overwrite: to download again, delete the folder first.
if [[ -e $models_directory ]]; then
  echo "$models_directory already exists. Delete it to download again, or pass another --destination." >&2
  exit 1
fi

# The files, as paths inside the batch folder on Hugging Face. Every .mlpackage holds the same three files.
file_paths=(tokenizer.json audio_positions.f32 rotary_cos.f32 rotary_sin.f32)
for model_name in AudioEncoder TextDecoder; do
  file_paths+=(
    "$model_name.mlpackage/Manifest.json"
    "$model_name.mlpackage/Data/com.apple.CoreML/model.mlmodel"
    "$model_name.mlpackage/Data/com.apple.CoreML/weights/weight.bin"
  )
done

mkdir -p "$destination_directory"
# Download into a new folder of the script's own beside the destination, then rename it, so an interrupted run never
# leaves a folder that looks complete.
partial_directory=$(mktemp -d "$models_directory.partial.XXXXXX")
trap 'rm -rf "$partial_directory"' EXIT
# mktemp makes it readable by its owner only; give it a normal folder's permissions.
chmod 755 "$partial_directory"
base_url=https://huggingface.co/$huggingface_repository/resolve/$release_commit/batch
for file_path in "${file_paths[@]}"; do
  echo "$file_path"
  # -f: an HTTP error fails the run instead of saving the error page as the file.
  curl --fail --silent --show-error --location --retry 3 --create-dirs \
    --output "$partial_directory/$file_path" "$base_url/$file_path"
done

mv "$partial_directory" "$models_directory"
partial_directory=
echo "The batch models from $release_commit are in $models_directory"
