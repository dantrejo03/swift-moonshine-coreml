# swift-moonshine-coreml

A Swift package for on-device speech-to-text with
[Moonshine Streaming Tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny) (English), converted to
Core ML for the Neural Engine. Its product, `MoonshineBatch`, runs the batch conversion of the
[Core ML models](https://huggingface.co/dantrejo03/moonshine-streaming-tiny-coreml): it turns a recording of up to
15 s into text once the recording ends, push-to-talk style. On an Apple Watch Series 9, a 9.6 s recording transcribes
in 354 ms.

## Requirements

- iOS 18, macOS 15 or watchOS 11.
- Swift 6 (Xcode 16 or later).
- On the Mac, Apple silicon only: a universal macOS app has to remove x86_64 from its architectures.
- On Apple Watch, tested on a Series 9 only.

## Installation

In Xcode, choose File > Add Package Dependencies and enter `https://github.com/dantrejo03/swift-moonshine-coreml.git`.
In a `Package.swift`:

```swift
.package(url: "https://github.com/dantrejo03/swift-moonshine-coreml.git", from: "0.1.0"),
```

and add `.product(name: "MoonshineBatch", package: "swift-moonshine-coreml")` to your target. The models are a
separate download, below.

## Models

The Core ML models, the decoder's tables and the tokenizer aren't in this repo or in the Swift package. They're in the
`batch/` folder of [dantrejo03/moonshine-streaming-tiny-coreml](https://huggingface.co/dantrejo03/moonshine-streaming-tiny-coreml)
on Hugging Face (its `streaming/` folder holds another conversion, which this package doesn't run).
`scripts/download_models.sh` downloads them at the commit this version of the package works with. It needs only
`curl`:

```sh
scripts/download_models.sh
```

That puts six things side by side in `Models/batch/` at the top of the repo (gitignored): `AudioEncoder.mlpackage`,
`TextDecoder.mlpackage`, the decoder's tables `audio_positions.f32`, `rotary_cos.f32` and `rotary_sin.f32`, and
`tokenizer.json`. **Keep them there:** the tests look in `Models/batch/` and nowhere else. The script never overwrites
the folder, so when a change to the script pins another commit, delete the folder and run it again.

To use the models in an app, download them into a folder of the app's own:

```sh
scripts/download_models.sh --destination ~/Developer/MyApp/Models
```

That makes `~/Developer/MyApp/Models/batch/`. Add all six to the app's target, as files rather than a folder
reference, so that they end up side by side in the app's resources, and pass `Bundle.main.resourceURL` to
`Moonshine.BatchTranscriber(modelsDirectory:)`. Xcode compiles each `.mlpackage` into the `.mlmodelc` the
transcriber loads; a watch can't compile models itself.

Loading checks that every file is there, and that each model's inputs and outputs have the shapes the code expects. It
doesn't check which commit the models are from: they carry no version. Models with other weights but the same shapes
load without an error and can transcribe wrongly, so use the ones the script downloads.

## Usage

```swift
import MoonshineBatch

// Load once, for example at launch. The first load on a device takes seconds while Core ML prepares the models.
let transcriber = try await Moonshine.BatchTranscriber(modelsDirectory: Bundle.main.resourceURL!)

// After the recording ends: 16 kHz mono Floats in [-1, 1], at most 15 s.
let text = try await transcriber.transcribe(recordedSamples)
```

The package doesn't record audio. Capture it with `AVAudioEngine` and convert it to 16 kHz mono `Float` with
`AVAudioConverter`.

`Moonshine.BatchTranscriber` is an actor. Its Core ML work runs on its own serial queue, never on the caller's thread,
so calling it from the main actor doesn't block the UI. It transcribes one recording at a time, and can be reused for
as many as you like.

- **Recording length:** at most 15 s (`Moonshine.BatchTranscriber.maximumRecordingDuration`). Longer audio throws;
  split it into several recordings.
- **Measuring:** `transcribeWithTiming(_:)` also returns how long each part of the transcription took, and
  `modelLoadDurations` how long loading each model took.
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

The tests in this repo check the downloaded models end to end. From a clone, with the models in `Models/batch/`:

```sh
swift test
```

They check that the models load and have the shapes the code expects, that the tokenizer gives the original model's
text, that the on-device check passes on the Mac, and that 5 LibriSpeech recordings of 1.3 to 15 s transcribe to
exactly the original model's tokens, twice through one transcriber. That takes about 15 s on an Apple silicon Mac.
Without the models, the tests that need them are skipped and the rest still run.

## Versions

Each package version works with one commit of the Hugging Face repo, which its `scripts/download_models.sh` downloads:

| Package | Models                                                                                                                        |
| ------- | ----------------------------------------------------------------------------------------------------------------------------- |
| 0.1.0   | `batch/` of [moonshine-streaming-tiny-coreml](https://huggingface.co/dantrejo03/moonshine-streaming-tiny-coreml) at `a6be717` |

## Performance

These are benchmark numbers, measured under the best conditions for the package: a Release build, an app that does
nothing but transcribe, one warm-up run per recording and the median of 5 timed runs. An app that also records audio
and draws its screen, or a watch that's warm or in Low Power Mode, will see longer times.

They were measured on an Apple Watch Series 9 (watchOS 26.3) with the same pipeline, in the benchmark app of the
conversion repo ([moonshine-coreml](https://github.com/dantrejo03/moonshine-coreml)). The benchmark below measures them
from this package's own code:

| Recording | From the end of the recording to the text |
| --------- | ----------------------------------------- |
| 1.3 s     | 72 ms                                     |
| 3.7 s     | 175 ms                                    |
| 5.8 s     | 279 ms                                    |
| 9.6 s     | 354 ms                                    |
| 15.0 s    | 919 ms                                    |

- Each decoder step takes 12.3 ms, from the first token to the last.
- Memory: 24 MB while transcribing, 29 MB at peak.
- Loading the models took 15 s.

### Running the benchmark

`Benchmark/` holds a watch app that runs the package and nothing else. It isn't part of the package: `Package.swift`
doesn't list it, so apps that use the package never build it. With the models downloaded:

```sh
open Benchmark/MoonshineBatchBenchmark.xcodeproj
```

Choose your team under Signing & Capabilities, choose your watch as the run destination, and run: the scheme builds
for Release. Keep the app in front until it says Done. It loads the models, timing each, then runs the on-device check
and stops if that fails, since times for wrong transcripts mean nothing. Then it transcribes each LibriSpeech recording
of the tests once to warm up and 5 more times, checking every transcript against Hugging Face's. The watch shows each
recording's median; Xcode's console has every run, part by part, in lines that start with `benchmark |`.

The first launch after an install includes Core ML preparing the models for the watch, so only later launches give
comparable load times. Simulators can't run the benchmark: Core ML computes these models wrongly there, and the
on-device check stops it.

## Accuracy

On the 2,382 recordings of LibriSpeech test-clean up to 15 s, the word error rate is 4.32%, against 4.31% for the
original model in PyTorch on the same recordings.

## Limitations

- English only, like the original model. It can make up or repeat words, especially on short or noisy audio.
- Recordings of at most 15 s. Split longer audio into several.
- Push-to-talk: transcription starts after the recording ends, not while the person speaks.
- Decoding is greedy: the top-scoring token at each step.

## License

MIT; see [LICENSE](LICENSE). The model weights and `tokenizer.json` are Useful Sensors', also under the MIT License
([UsefulSensors/moonshine-streaming-tiny](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny)). This repo
only runs them. The test recordings are from [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0).
