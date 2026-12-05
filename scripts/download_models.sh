#!/usr/bin/env bash

set -euo pipefail

huggingface_repository=dantrejo03/moonshine-streaming-tiny-coreml
# The release, by commit: a commit can't change, where a tag can be moved to another commit.
release_commit=a6be71762097bc3b62876834ade2a4fd94aa6ae4

repository_root=$(cd "$(dirname "$0")/.." && pwd)

exit_with_usage() {
  echo "Usage: $0 batch|streaming... [--destination folder]" >&2
  echo "Downloads each product's models into <folder>/<product>; the folder is Models/ at the top of the repo unless given." >&2
  exit 1
}

products=()
destination_directory=$repository_root/Models
while [[ $# -gt 0 ]]; do
  case $1 in
    batch | streaming)
      if [[ " ${products[*]-} " == *" $1 "* ]]; then
        echo "$1 is named twice." >&2
        exit 1
      fi
      products+=("$1")
      shift
      ;;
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
[[ ${#products[@]} -gt 0 ]] || exit_with_usage
destination_directory=${destination_directory%/}

# Never overwrite: to download again, delete the folder first. Every product is checked before anything downloads.
for product in "${products[@]}"; do
  if [[ -e $destination_directory/$product ]]; then
    echo "$destination_directory/$product already exists. Delete it to download again, or pass another --destination." >&2
    exit 1
  fi
done

# The product's files, as paths inside its folder on Hugging Face, into file_paths.
list_file_paths() {
  local model_names other_file_names model_name
  case $1 in
    batch)
      model_names=(AudioEncoder TextDecoder)
      other_file_names=(audio_positions.f32 rotary_cos.f32 rotary_sin.f32)
      ;;
    streaming)
      model_names=(Frontend Encoder Adapter CrossKV DecoderStep)
      other_file_names=()
      ;;
  esac
  file_paths=(${other_file_names[@]+"${other_file_names[@]}"})
  # Every file of an .mlpackage: Core ML writes the same three.
  for model_name in "${model_names[@]}"; do
    file_paths+=(
      "$model_name.mlpackage/Manifest.json"
      "$model_name.mlpackage/Data/com.apple.CoreML/model.mlmodel"
      "$model_name.mlpackage/Data/com.apple.CoreML/weights/weight.bin"
    )
  done
}

mkdir -p "$destination_directory"
partial_directory=
partial_tokenizer_file=
trap 'rm -rf "$partial_directory" "$partial_tokenizer_file"' EXIT

# Every product uses the same tokenizer, so it goes at the top of the destination, beside the products' folders. One that
# is already there is kept as it is. Hugging Face has a copy in each product's folder; take the first product's.
tokenizer_file=$destination_directory/tokenizer.json
if [[ -e $tokenizer_file ]]; then
  echo "Keeping the tokenizer already at $tokenizer_file"
else
  echo "tokenizer.json"
  partial_tokenizer_file=$(mktemp "$tokenizer_file.partial.XXXXXX")
  curl --fail --silent --show-error --location --retry 3 --output "$partial_tokenizer_file" \
    "https://huggingface.co/$huggingface_repository/resolve/$release_commit/${products[0]}/tokenizer.json"
  chmod 644 "$partial_tokenizer_file"
  mv "$partial_tokenizer_file" "$tokenizer_file"
  partial_tokenizer_file=
fi
for product in "${products[@]}"; do
  models_directory=$destination_directory/$product
  list_file_paths "$product"

  # Download into a new folder of the script's own beside the destination, then rename it, so an interrupted run never
  # leaves a folder that looks complete.
  partial_directory=$(mktemp -d "$models_directory.partial.XXXXXX")
  # mktemp makes it readable by its owner only; give it a normal folder's permissions.
  chmod 755 "$partial_directory"
  base_url=https://huggingface.co/$huggingface_repository/resolve/$release_commit/$product
  for file_path in "${file_paths[@]}"; do
    echo "$product/$file_path"
    # -f: an HTTP error fails the run instead of saving the error page as the file.
    curl --fail --silent --show-error --location --retry 3 --create-dirs \
      --output "$partial_directory/$file_path" "$base_url/$file_path"
  done

  mv "$partial_directory" "$models_directory"
  partial_directory=
  echo "The $product models from $release_commit are in $models_directory"
done
