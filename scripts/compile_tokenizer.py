#!/usr/bin/env python3
"""Compiles a Hugging Face tokenizer.json into tokens.bin: the decoding table the Swift Tokenizer loads, so the device
never parses the 1.6 MB JSON. Every check on the tokenizer happens here, once, instead of at every launch.

A maintainer's tool: tokens.bin is committed as a resource of MoonshineCore, so the package's users never run this. Run
it again, after scripts/download_models.sh, only when the release's tokenizer changes, and commit the new tokens.bin.

tokens.bin, little-endian, one record per token id from 0 up, in id order:

    magic           4 bytes   b"MSTK"
    format version  uint32    1
    token count     uint32    every id from 0 to token count - 1 has a record
    records:
      kind          uint8     0 special: dropped from the text
                              1 byte:    one byte of a character the vocabulary lacks (<0xNN>)
                              2 text:    text, with each ▁ already turned into a space
      byte                    kind 1 only: uint8, the byte
      text length             kind 2 only: uint8, how many UTF-8 bytes follow
      text                    kind 2 only: the UTF-8 bytes

Usage: scripts/compile_tokenizer.py [--tokenizer Models/tokenizer.json]
                                    [--output Sources/MoonshineCore/Resources/tokens.bin]
"""

import argparse
import json
import os
import re
import struct
import sys
import tempfile

MAGIC = b"MSTK"
FORMAT_VERSION = 1

TOKEN_KIND_SPECIAL = 0
TOKEN_KIND_BYTE = 1
TOKEN_KIND_TEXT = 2

# The decoder chain the Swift Tokenizer implements. A tokenizer that decodes any other way is refused.
EXPECTED_DECODER_CHAIN = {
    "type": "Sequence",
    "decoders": [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
        {"type": "Strip", "content": " ", "start": 1, "stop": 0},
    ],
}

BYTE_TOKEN_PATTERN = re.compile(r"<0x([0-9A-Fa-f]{2})>")
SENTENCEPIECE_SPACE = "▁"
MAXIMUM_TEXT_BYTE_COUNT = 255


class TokenizerError(Exception):
    pass


def reject_duplicate_keys(pairs):
    """json.load keeps the last of two equal keys without a word; a vocab with a key twice would lose a token."""
    dictionary = {}
    for key, value in pairs:
        if key in dictionary:
            raise TokenizerError(f"the key {key!r} appears twice in one object")
        dictionary[key] = value
    return dictionary


def token_for_vocabulary_entry(content):
    """<0xNN> is a byte; anything else is text, with each ▁ (SentencePiece's "a space goes here") made a space."""
    byte_match = BYTE_TOKEN_PATTERN.fullmatch(content)
    if byte_match:
        return (TOKEN_KIND_BYTE, int(byte_match.group(1), 16))
    return (TOKEN_KIND_TEXT, content.replace(SENTENCEPIECE_SPACE, " ").encode("utf-8"))


def compile_tokens(tokenizer_file):
    """The token for every id, in id order, after checking the tokenizer is one the Swift Tokenizer decodes right."""
    model = tokenizer_file.get("model")
    if not isinstance(model, dict):
        raise TokenizerError("the tokenizer file has no model")
    if model.get("type") != "BPE" or model.get("byte_fallback") is not True:
        raise TokenizerError(
            f"the tokenizer is {model.get('type')} with byte_fallback {model.get('byte_fallback')}; "
            "the Swift Tokenizer decodes a BPE tokenizer with byte fallback")
    if tokenizer_file.get("decoder") != EXPECTED_DECODER_CHAIN:
        raise TokenizerError(
            "the tokenizer's decoder chain isn't the one the Swift Tokenizer implements "
            "(Replace ▁ with a space, ByteFallback, Fuse, Strip one leading space): "
            f"{json.dumps(tokenizer_file.get('decoder'), ensure_ascii=False)}")

    vocabulary = model.get("vocab")
    added_tokens = tokenizer_file.get("added_tokens")
    if not isinstance(vocabulary, dict) or not isinstance(added_tokens, list):
        raise TokenizerError("the tokenizer file has no model.vocab or added_tokens")

    token_by_token_id = {}
    for content, token_id in vocabulary.items():
        if not isinstance(token_id, int) or token_id < 0:
            raise TokenizerError(f"the vocabulary entry {content!r} has token id {token_id!r}")
        if token_id in token_by_token_id:
            raise TokenizerError(f"token id {token_id} is in the vocabulary twice")
        token_by_token_id[token_id] = token_for_vocabulary_entry(content)

    # After the vocabulary, and winning over it: <unk>, <s> and </s> are in both, and here they're marked special.
    for added_token in added_tokens:
        token_id, content, is_special = added_token.get("id"), added_token.get("content"), added_token.get("special")
        if not isinstance(token_id, int) or token_id < 0 or not isinstance(content, str) \
                or not isinstance(is_special, bool):
            raise TokenizerError(f"an entry of added_tokens has no id, content and special: {added_token!r}")
        token_by_token_id[token_id] = (TOKEN_KIND_SPECIAL, None) if is_special \
            else token_for_vocabulary_entry(content)

    token_count = max(token_by_token_id) + 1
    missing_token_ids = [token_id for token_id in range(token_count) if token_id not in token_by_token_id]
    if missing_token_ids:
        raise TokenizerError(
            f"the tokenizer has no token for {len(missing_token_ids)} of ids 0 to {token_count - 1}, "
            f"starting with {', '.join(map(str, missing_token_ids[:5]))}")

    tokens = [token_by_token_id[token_id] for token_id in range(token_count)]
    for token_id, (kind, value) in enumerate(tokens):
        if kind == TOKEN_KIND_TEXT and len(value) > MAXIMUM_TEXT_BYTE_COUNT:
            raise TokenizerError(f"token {token_id} is {len(value)} bytes of text; "
                                 f"tokens.bin holds at most {MAXIMUM_TEXT_BYTE_COUNT}")
    return tokens


def encode_tokens_file(tokens):
    encoded = bytearray(MAGIC)
    encoded += struct.pack("<II", FORMAT_VERSION, len(tokens))
    for kind, value in tokens:
        encoded.append(kind)
        if kind == TOKEN_KIND_BYTE:
            encoded.append(value)
        elif kind == TOKEN_KIND_TEXT:
            encoded.append(len(value))
            encoded += value
    return bytes(encoded)


def main():
    repository_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Compiles tokenizer.json into the tokens.bin the Swift Tokenizer loads.")
    parser.add_argument("--tokenizer", default=os.path.join(repository_root, "Models", "tokenizer.json"),
                        help="the Hugging Face tokenizer.json to read (default: Models/tokenizer.json)")
    parser.add_argument("--output",
                        default=os.path.join(repository_root, "Sources", "MoonshineCore", "Resources", "tokens.bin"),
                        help="where to write tokens.bin (default: Sources/MoonshineCore/Resources/tokens.bin, "
                             "the package's committed copy)")
    arguments = parser.parse_args()

    try:
        with open(arguments.tokenizer, encoding="utf-8") as tokenizer_json:
            tokenizer_file = json.load(tokenizer_json, object_pairs_hook=reject_duplicate_keys)
        tokens = compile_tokens(tokenizer_file)
    except (OSError, ValueError, TokenizerError) as error:
        print(f"{arguments.tokenizer}: {error}", file=sys.stderr)
        sys.exit(1)

    # Written beside the output and renamed into place, so a failed run never leaves half a file.
    output_directory = os.path.dirname(os.path.abspath(arguments.output))
    with tempfile.NamedTemporaryFile(dir=output_directory, delete=False) as partial_output:
        partial_output.write(encode_tokens_file(tokens))
    # NamedTemporaryFile makes the file readable by its owner only; give it the permissions a new file normally gets.
    current_umask = os.umask(0)
    os.umask(current_umask)
    os.chmod(partial_output.name, 0o666 & ~current_umask)
    os.replace(partial_output.name, arguments.output)

    token_count_by_kind = [sum(1 for kind, _ in tokens if kind == wanted) for wanted in
                           (TOKEN_KIND_SPECIAL, TOKEN_KIND_BYTE, TOKEN_KIND_TEXT)]
    print(f"{arguments.output}: {len(tokens)} tokens ({token_count_by_kind[0]} special, "
          f"{token_count_by_kind[1]} byte, {token_count_by_kind[2]} text)")


if __name__ == "__main__":
    main()
