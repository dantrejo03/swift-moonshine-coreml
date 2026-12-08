// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "swift-moonshine-coreml",
    // MLState (the decoder's self-attention cache) needs iOS 18, watchOS 11 and macOS 15.
    platforms: [.iOS(.v18), .macOS(.v15), .watchOS(.v11)],
    products: [
        .library(name: "MoonshineBatch", targets: ["MoonshineBatch"]),
    ],
    targets: [
        // What isn't specific to batch transcription, kept apart so that another product could share it. Not a
        // product: MoonshineBatch brings it along.
        .target(name: "MoonshineCore"),
        .target(
            name: "MoonshineBatch",
            dependencies: ["MoonshineCore"],
            // The on-device check's test recording (BatchTranscriber.checkOnThisDevice): 9.6 s of LibriSpeech, 614 KB.
            resources: [.copy("Resources/7729-102255-0028.f32")]
        ),

        .testTarget(name: "MoonshineCoreTests", dependencies: ["MoonshineCore"]),
        .testTarget(
            name: "MoonshineBatchTests",
            dependencies: ["MoonshineBatch"],
            // Recordings and expected transcripts, read from the checkout (RepositoryPaths), not from the bundle.
            exclude: ["Fixtures"]
        ),
    ]
)
