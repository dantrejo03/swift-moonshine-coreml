import Testing
@testable import MoonshineCoreML

struct ModelShapeTests {
    @Test func encoderFrameCountsAreHuggingFaces() throws {
        for clip in try BenchmarkClip.loadAll() {
            #expect(
                ModelShape.countRealEncoderFrames(sampleCount: clip.sampleCount) == clip.realEncoderFrameCount,
                "\(clip.utteranceID)")
        }
    }

    @Test func theLongestRecordingFillsTheDecoder() {
        #expect(ModelShape.maximumSampleCount == 240_000)
        #expect(ModelShape.countRealEncoderFrames(sampleCount: ModelShape.maximumSampleCount) == ModelShape.decoderFrameCount)
        #expect(ModelShape.maximumTokenCount(sampleCount: ModelShape.maximumSampleCount) == ModelShape.decoderStepCount + 1)
    }

    @Test func maximumRecordingDurationIs15Seconds() {
        #expect(Moonshine.Transcriber.maximumRecordingDuration == .seconds(15))
    }
}
