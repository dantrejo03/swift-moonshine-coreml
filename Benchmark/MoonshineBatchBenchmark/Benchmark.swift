import Foundation
import MoonshineBatch
import os

/// Measures the package on this watch: where the README's Performance numbers come from.
///
/// The conditions are a benchmark's, not an app's: a Release build, this app in front with nothing else to do, the
/// package's LibriSpeech test clips, one warm-up run per clip and the median of 5 timed runs. It runs once per launch:
///
/// 1. Loads the models from the app bundle, timing each. The first launch after an install includes Core ML preparing
///    them for this watch, so it takes far longer than later ones.
/// 2. Runs the package's on-device check, and stops if it fails: times for wrong transcripts mean nothing.
/// 3. Transcribes each clip, shortest first, and checks every timed run's transcript against Hugging Face's.
///
/// Every line goes to the log (subsystem com.dantrejo03.MoonshineBatchBenchmark, category benchmark) and to standard
/// output, starting "benchmark |". The screen shows the progress and each clip's median.
@MainActor @Observable
final class Benchmark {
    static let warmUpRunsPerClip = 1
    static let timedRunsPerClip = 5

    private(set) var status = "Starting"
    /// One line per clip measured so far: its length and the median time from the end of the recording to the text.
    private(set) var clipMedians: [String] = []
    private var hasStarted = false

    /// Runs the benchmark the first time it's called; later calls, such as when the view appears again, do nothing.
    func runOnce() async {
        guard !hasStarted else { return }
        hasStarted = true
        do {
            try await measure()
            status = "Done. The full results are in the log."
        } catch {
            status = "Failed: \(error)"
            log("FAILED: \(error)")
        }
    }

    private func measure() async throws {
        log("run start: \(deviceDescription()), \(buildConfiguration), low power mode "
            + "\(ProcessInfo.processInfo.isLowPowerModeEnabled ? "on" : "off"), thermal \(thermalStateDescription())")

        status = "Loading the models"
        guard let modelsDirectory = Bundle.main.resourceURL else {
            throw BenchmarkError("the app bundle has no resource folder")
        }
        let transcriber = try await Moonshine.BatchTranscriber(modelsDirectory: modelsDirectory)
        let loadDurations = transcriber.modelLoadDurations
        log("model load: audio encoder \(oneDecimal(loadDurations.audioEncoder.inMilliseconds)) ms, text decoder "
            + "\(oneDecimal(loadDurations.textDecoder.inMilliseconds)) ms | \(try memoryDescription())")

        status = "Checking this watch"
        let check = try await transcriber.checkOnThisDevice()
        log("on-device check: PASS, its \(oneDecimal(check.recordingDuration / .seconds(1))) s recording took "
            + "\(oneDecimal(check.timing.total.inMilliseconds)) ms")

        let clips = try loadClips()
        log("clips: \(clips.count), \(Self.warmUpRunsPerClip) warm-up and \(Self.timedRunsPerClip) timed runs each")
        for (clipIndex, (clip, samples)) in clips.enumerated() {
            status = "Clip \(clipIndex + 1) of \(clips.count): \(oneDecimal(clip.durationSeconds)) s"
            var timedRuns: [Moonshine.BatchTranscriber.Timing] = []
            var timedRunsMatchingHuggingFace = 0
            for runIndex in 0 ..< Self.warmUpRunsPerClip + Self.timedRunsPerClip {
                let isWarmUp = runIndex < Self.warmUpRunsPerClip
                let (text, timing) = try await transcriber.transcribeWithTiming(samples)
                let runLabel = isWarmUp
                    ? "warm-up" : "timed \(runIndex - Self.warmUpRunsPerClip + 1)/\(Self.timedRunsPerClip)"
                log("run \(clip.utteranceID), \(oneDecimal(clip.durationSeconds)) s, \(runLabel): "
                    + timing.oneLineDescription)
                if !isWarmUp {
                    timedRuns.append(timing)
                    if text == clip.huggingFaceTranscript {
                        timedRunsMatchingHuggingFace += 1
                    }
                }
            }
            log(summary(of: clip, timedRuns, timedRunsMatchingHuggingFace: timedRunsMatchingHuggingFace))
            log("memory after \(clip.utteranceID): \(try memoryDescription())")
            let medianTotal = median(timedRuns.map(\.total.inMilliseconds))
            clipMedians.append("\(oneDecimal(clip.durationSeconds)) s: \(oneDecimal(medianTotal)) ms")
        }
        log("run end: thermal \(thermalStateDescription())")
    }

    private let logger = Logger(subsystem: "com.dantrejo03.MoonshineBatchBenchmark", category: "benchmark")

    /// Xcode's console shows these lines, and so does Console.app when the watch isn't attached to Xcode.
    private func log(_ line: String) {
        logger.notice("benchmark | \(line, privacy: .public)")
    }
}

/// One clip of clips.json, the package's test fixture: LibriSpeech audio as raw float32, and what Hugging Face's
/// original model makes of it.
private struct Clip: Decodable {
    let utteranceID: String
    let audioFileName: String
    let sampleCount: Int
    let huggingFaceTranscript: String

    enum CodingKeys: String, CodingKey {
        case utteranceID = "utterance_id"
        case audioFileName = "audio_file_name"
        case sampleCount = "sample_count"
        case huggingFaceTranscript = "hugging_face_transcript"
    }

    var durationSeconds: Double { Double(sampleCount) / Double(Moonshine.BatchTranscriber.sampleRateHz) }
}

/// Every clip whose audio is in the bundle, shortest first. clips.json also lists a 35 s clip that has no audio here,
/// since the transcriber takes at most 15 s.
private func loadClips() throws -> [(Clip, [Float])] {
    guard let resourcesDirectory = Bundle.main.resourceURL else {
        throw BenchmarkError("the app bundle has no resource folder")
    }
    struct ClipList: Decodable { let clips: [Clip] }
    let clips = try JSONDecoder().decode(
        ClipList.self, from: Data(contentsOf: resourcesDirectory.appending(path: "clips.json"))
    ).clips.sorted { $0.sampleCount < $1.sampleCount }
    return try clips.compactMap { clip in
        let audioURL = resourcesDirectory.appending(path: clip.audioFileName)
        guard FileManager.default.fileExists(atPath: audioURL.path) else { return nil }
        let data = try Data(contentsOf: audioURL)
        let samples = [Float](unsafeUninitializedCapacity: data.count / MemoryLayout<Float>.stride) { buffer, count in
            count = data.copyBytes(to: buffer) / MemoryLayout<Float>.stride
        }
        guard samples.count == clip.sampleCount else {
            throw BenchmarkError("\(clip.audioFileName) has \(samples.count) samples, clips.json says \(clip.sampleCount)")
        }
        return (clip, samples)
    }
}

private func summary(
    of clip: Clip, _ timedRuns: [Moonshine.BatchTranscriber.Timing], timedRunsMatchingHuggingFace: Int
) -> String {
    func range(_ duration: (Moonshine.BatchTranscriber.Timing) -> Duration) -> String {
        let milliseconds = timedRuns.map { duration($0).inMilliseconds }.sorted()
        return "median \(oneDecimal(median(milliseconds))) ms "
            + "(\(oneDecimal(milliseconds.first ?? .nan)) to \(oneDecimal(milliseconds.last ?? .nan)))"
    }
    let tokenCount = (timedRuns.first?.decoderSteps.count ?? 0) + 1
    let medianStepPrediction = median(timedRuns.flatMap { $0.decoderSteps.map(\.prediction.inMilliseconds) })
    return "summary \(clip.utteranceID), \(oneDecimal(clip.durationSeconds)) s, \(tokenCount) tokens: "
        + "total \(range(\.total)), encoding \(range(\.encoding)), decoding \(range(\.decoding)) | "
        + "encoder predictions \(range(\.encoderPredictionTotal)), decoder predictions \(range(\.decoderPredictionTotal)), "
        + "outside predictions \(range(\.outsidePredictions)) | decoder step prediction median "
        + "\(String(format: "%.2f", medianStepPrediction)) ms | "
        + "Hugging Face's transcript on \(timedRunsMatchingHuggingFace) of \(timedRuns.count) timed runs"
}

extension Moonshine.BatchTranscriber.Timing {
    /// Every part's time on one line, in milliseconds: the encoding parts in the order they ran (a part that runs once
    /// per chunk added up), then the decoder steps.
    var oneLineDescription: String {
        func milliseconds(_ duration: Duration) -> String { String(format: "%.1f", duration.inMilliseconds) }
        let partDescriptions = EncodingPart.allCases
            .filter { part in encodingParts.contains { $0.part == part } }
            .map { "\($0.name) \(milliseconds(total(of: $0)))" }
        let chunkCount = encodingParts.filter { $0.part == .encoderPrediction }.count
        let medianStepPrediction = median(decoderSteps.map(\.prediction.inMilliseconds))
        return "total \(milliseconds(total)) ms = encoding \(milliseconds(encoding)) "
            + "(\(partDescriptions.joined(separator: " + ")), not in any part \(milliseconds(encodingNotInAnyPart)); "
            + "\(chunkCount) chunks) + decoding \(milliseconds(decoding)) (\(decoderSteps.count) steps, "
            + "predictions \(milliseconds(decoderPredictionTotal)), step prediction median "
            + "\(String(format: "%.2f", medianStepPrediction)), not in any step \(milliseconds(decodingNotInAnyStep)))"
    }
}

/// For example "Watch7,1, Version 26.6 (Build 23U67)".
private func deviceDescription() -> String {
    var systemInformation = utsname()
    uname(&systemInformation)
    let hardwareModelIdentifier = withUnsafeBytes(of: &systemInformation.machine) { bytes in
        String(decoding: bytes.prefix(while: { $0 != 0 }), as: UTF8.self)
    }
    return "\(hardwareModelIdentifier), \(ProcessInfo.processInfo.operatingSystemVersionString)"
}

#if DEBUG
private let buildConfiguration = "Debug build: Swift code is unoptimized, so these times aren't the benchmark's"
#else
private let buildConfiguration = "Release build"
#endif

/// The memory watchOS counts against the app's limit.
private func memoryDescription() throws -> String {
    var information = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &information) { pointer in
        pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { integerPointer in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), integerPointer, &count)
        }
    }
    guard result == KERN_SUCCESS else {
        throw BenchmarkError("task_info failed with \(result)")
    }
    func megabytes(_ byteCount: UInt64) -> String { String(format: "%.0f", Double(byteCount) / 1_000_000) }
    return "footprint \(megabytes(information.phys_footprint)) MB, "
        + "peak since launch \(megabytes(UInt64(information.ledger_phys_footprint_peak))) MB, "
        + "available before the limit \(megabytes(UInt64(os_proc_available_memory()))) MB"
}

private func thermalStateDescription() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: "nominal"
    case .fair: "fair"
    case .serious: "serious"
    case .critical: "critical"
    @unknown default: "unknown"
    }
}

private func median(_ values: [Double]) -> Double {
    let sorted = values.sorted()
    guard !sorted.isEmpty else { return .nan }
    let middle = sorted.count / 2
    return sorted.count.isMultiple(of: 2) ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
}

private func oneDecimal(_ value: Double) -> String { String(format: "%.1f", value) }

extension Duration {
    var inMilliseconds: Double { self / .milliseconds(1) }
}

struct BenchmarkError: Error, CustomStringConvertible {
    let description: String

    init(_ description: String) {
        self.description = description
    }
}
