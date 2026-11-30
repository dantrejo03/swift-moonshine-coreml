import Testing
@testable import MoonshineCoreML

/// The expected plans are plan_chunks(frames, overlap_frame_count=0) from the conversion repo's
/// versions/v1/pytorch_support.py, as (first frame, kept frame count).
struct ChunkedEncoderTests {
    @Test(arguments: [
        (1, [(0, 1)]),
        (240, [(0, 240)]),
        (256, [(0, 256)]),
        (257, [(0, 240), (240, 17)]),
        (480, [(0, 240), (240, 240)]),
        (750, [(0, 240), (240, 240), (480, 240), (720, 30)]),
    ])
    func chunkPlanIsPythons(realEncoderFrameCount: Int, expectedChunks: [(Int, Int)]) {
        let expected = expectedChunks.map { ChunkedEncoder.Chunk(firstFrame: $0.0, keptFrameCount: $0.1) }
        #expect(ChunkedEncoder.plan(realEncoderFrameCount: realEncoderFrameCount) == expected)
    }
}
