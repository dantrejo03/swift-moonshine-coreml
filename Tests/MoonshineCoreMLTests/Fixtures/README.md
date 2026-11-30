# Test fixtures

Recordings and what the original model makes of them, for checking the package against real models end to end.
About 1.7 MB.

| File | What it is |
|---|---|
| `clips.json` | For each LibriSpeech recording: its `sample_count`, `real_encoder_frame_count`, and the `hugging_face_token_ids` and `hugging_face_transcript` the original model gives. |
| `*.f32` | The recordings, raw little-endian float32, 16 kHz mono. |

`clips.json` lists 6 recordings, but only 5 have their audio here:

- `7729-102255-0028.f32` is in `Sources/MoonshineCoreML/Resources/`, because the on-device check ships it.
- `4507-16021-0047` is 35 s, longer than the transcriber takes, so its audio (2.2 MB) is left out.

Both files come unchanged from `data/watch_benchmark/` in the conversion repo
([moonshine-coreml](https://github.com/dantrejo03/moonshine-coreml)), written by its
`scripts/export_watch_benchmark_clips.py`. The tokens are from Hugging Face's `generate()` on the original PyTorch
model, and the transcripts are `tokenizer.decode(tokens, skip_special_tokens=True)`.

## Attribution

The recordings are from [LibriSpeech](https://www.openslr.org/12) test-clean (Panayotov et al., 2015), released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
