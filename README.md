# swift-moonshine-coreml

Speech-to-text on Apple devices, with no network: [Moonshine Streaming
Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny) (English) converted to Core ML for the Neural
Engine, and the Swift code that runs it. It was built to transcribe on an Apple Watch, and builds for iOS and macOS too.

It's push-to-talk: record up to 15 s, then transcribe the whole recording. On an Apple Watch Series 9, 9.6 s of speech
becomes text 354 ms after the recording ends.

## Requirements

- iOS 18, macOS 15 or watchOS 11, for `MLState`, which holds the decoder's self-attention cache.
- On the Mac, Apple silicon. The package uses Swift's `Float16`, which doesn't exist on Intel Macs, so building for
  Intel macOS stops with an error that says so. A universal macOS app has to remove x86_64 from its Architectures.
  iPhones, every Apple Watch (arm64 and arm64_32) and the iOS Simulator, even on an Intel Mac, aren't affected.
- On a watch, it has been measured on a Series 9 only.

## Installation

In Xcode, choose File > Add Package Dependencies and enter `https://github.com/dantrejo03/swift-moonshine-coreml.git`.
In a `Package.swift`:

```swift
.package(url: "https://github.com/dantrejo03/swift-moonshine-coreml.git", from: "0.3.0"),
```

and add the `MoonshineCoreML` product to your target. The models are a separate download, below.

## Models

The Core ML models, the decoder's tables and the tokenizer aren't in this repo or in the Swift package. They're on
Hugging Face as [dantrejo03/moonshine-coreml](https://huggingface.co/dantrejo03/moonshine-coreml), and
`scripts/download_models.sh` downloads the release this version of the package works with:

```sh
python3 -m venv .venv && .venv/bin/pip install huggingface_hub   # once, for the Hugging Face CLI
scripts/download_models.sh
```

That puts six things side by side in `Models/` at the top of the repo (gitignored): `AudioEncoder.mlpackage`,
`TextDecoder.mlpackage`, the decoder's tables `audio_positions.f32`, `rotary_cos.f32` and `rotary_sin.f32`, and
`tokenizer.json`. **Keep them there:** code in this repo that needs the models looks in `Models/` and nowhere else.
The script pins one release by its commit. Run it again whenever a change to it comes in: it replaces `Models/` with
that release. Hugging Face caches what it downloads, so a run that changes nothing is instant. (Instead of the virtual
environment, `brew install huggingface-cli` works too.)

To use the models in an app, download them into a folder of the app's own:

```sh
scripts/download_models.sh ~/Developer/MyApp/Models
```

Add all six to the app's target, and pass `Bundle.main.resourceURL` to `Moonshine.Transcriber(modelsDirectory:)`.
Xcode compiles each `.mlpackage` into the `.mlmodelc` the transcriber loads; a watch can't compile models itself. The
script replaces the folder it's given, so don't point it at a folder that holds anything else.

Loading checks that every file is there, and that each model's inputs and outputs have the shapes the code expects. It
doesn't check which release the models are from: they carry no version. A release with other weights but the same
shapes loads without an error and can transcribe wrongly, so use the release the script downloads.

## Usage

```swift
import MoonshineCoreML

// Load once, for example at launch. The first load on a device takes seconds while Core ML prepares the models.
let transcriber = try await Moonshine.Transcriber(modelsDirectory: Bundle.main.resourceURL!)

// After the recording ends: 16 kHz mono Floats in [-1, 1], at most 15 s.
let text = try await transcriber.transcribe(recordedSamples)
```

The package doesn't record audio. Capture it with `AVAudioEngine` and convert it to 16 kHz mono `Float` with
`AVAudioConverter`.

`Moonshine.Transcriber` is an actor. Its Core ML work runs on its own serial queue, never on the caller's thread, so
calling it from the main actor doesn't block the UI. It transcribes one recording at a time, and can be reused for as
many as you like.

- **Recording length:** at most 15 s (`Moonshine.Transcriber.maximumRecordingDuration`). Longer audio throws; split it
  into several recordings.
- **Errors:** every failure is a `Moonshine.Error` whose description says what went wrong.

## Checking the device

Core ML can compute wrong numbers on a particular device without any error. The checks at load can't see that; only
running the models can. So before trusting transcripts on a device, run the package's check once:

```swift
let result = try await transcriber.checkOnThisDevice()  // throws, naming the first wrong token, if it fails
print("\(result.realTimeFactor)x real time")
```

It transcribes a 9.6 s LibriSpeech recording that ships with the package (614 KB) and compares the tokens with the
ones the original model gives for it. Remember a pass for the device model, OS version and package version, and run it
again when any of them changes: an OS update can change how Core ML runs a model.

## Checking your models

The tests in this repo check the downloaded models end to end. From a clone, with the models in `Models/`:

```sh
swift test
```

They check that the models load and have the shapes the code expects, that the tokenizer gives the original model's
text, and that 5 LibriSpeech recordings of 1.3 to 15 s transcribe to exactly the original model's tokens, twice
through one transcriber. That takes about 15 s on an Apple silicon Mac. Without `Models/`, the tests that need the
models are skipped and the rest still run.

## Versions

Each package version works with one model release, which its `scripts/download_models.sh` downloads:

| Package | Models |
|---|---|
| 0.1.0, 0.2.0 | [moonshine-streaming-tiny-coreml](https://huggingface.co/dantrejo03/moonshine-streaming-tiny-coreml) v1.1: the streaming conversion, with tentative transcripts while audio arrives |
| 0.3.0 | [moonshine-coreml](https://huggingface.co/dantrejo03/moonshine-coreml) at `30f5709`: push-to-talk |

## Performance

Measured on an Apple Watch Series 9 (watchOS 26.3) with the same pipeline, in the benchmark app of the conversion repo
([moonshine-coreml](https://github.com/dantrejo03/moonshine-coreml)). Medians of 5 runs per recording, after 1 warm-up:

| Recording | From the end of the recording to the text |
|---|---|
| 1.3 s | 72 ms |
| 3.7 s | 175 ms |
| 5.8 s | 279 ms |
| 9.6 s | 354 ms |
| 15.0 s | 919 ms |

- Each decoder step takes 12.3 ms, from the first token to the last.
- Memory: 24 MB while transcribing, 29 MB at peak.
- Loading the models took 15 s.

## Accuracy

On the 2,382 recordings of LibriSpeech test-clean up to 15 s, the word error rate is 4.32%, against 4.31% for the
original model in PyTorch on the same recordings.

## Limitations

- English only, like the original model. It can make up or repeat words, especially on short or noisy audio.
- Recordings of at most 15 s. Split longer audio into several.
- Push-to-talk: transcription starts after the recording ends, not while the person speaks.
- Decoding is greedy: the top-scoring token at each step.

## Glossary

These terms mean one thing each, in code, comments and docs.

| Term | Means |
|---|---|
| **sample** | One 16 kHz mono audio value, a `Float` in [-1, 1]. |
| **recording** | The audio one `transcribe` call takes, at most 15 s (240,000 samples). |
| **audio frame** | 80 samples (5 ms): the embedder's unit. |
| **encoder frame** | One row of encoder output, 320 values covering 20 ms of audio (4 audio frames). A recording makes at most 750. |
| **chunk** | 256 encoder frames: what the encoder takes in one call. Every chunk but the last keeps its first 240. |
| **token** | One id the decoder picks; the tokenizer turns tokens into text. |

## License

MIT; see [LICENSE](LICENSE). The model weights and `tokenizer.json` are Useful Sensors', also under the MIT License
([UsefulSensors/moonshine-streaming-tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny)). This repo
only runs them. The test recordings are from [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0).
