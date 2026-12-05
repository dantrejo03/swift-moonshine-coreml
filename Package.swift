// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MoonshineCoreML",
    platforms: [.iOS(.v18), .macOS(.v15), .watchOS(.v11)],
    products: [
        .library(name: "MoonshineBatch", targets: ["MoonshineBatch"]),
        .library(name: "MoonshineStreaming", targets: ["MoonshineStreaming"]),
    ],
    targets: [
        // What both products share. Not a product: each product brings it along.
        .target(
            name: "MoonshineCore",
            // The tokenizer's decoding table, compiled from the release's tokenizer.json by scripts/compile_tokenizer.py.
            resources: [.copy("Resources/tokens.bin")]
        ),
        .target(
            name: "MoonshineBatch",
            dependencies: ["MoonshineCore"],
            // The on-device check's test recording (Transcriber.checkOnThisDevice): 9.6 s of LibriSpeech, 614 KB.
            resources: [.copy("Resources/7729-102255-0028.f32")]
        ),
        .target(
            name: "MoonshineStreaming",
            dependencies: ["MoonshineCore"],
            // The on-device check's test recording (Transcriber.checkOnThisDevice): 10 s, 312 KB.
            resources: [.copy("Resources/beckett.wav")]
        ),

        .testTarget(name: "MoonshineCoreTests", dependencies: ["MoonshineCore"]),
        .testTarget(
            name: "MoonshineBatchTests",
            dependencies: ["MoonshineBatch"],
            // Recordings and expected transcripts, read from the checkout (RepositoryPaths), not from the bundle.
            exclude: ["Fixtures"]
        ),
        .testTarget(
            name: "MoonshineStreamingTests",
            dependencies: ["MoonshineStreaming"],
            // Recordings and expected transcripts, read from the checkout (RepositoryPaths), not from the bundle.
            exclude: ["Fixtures"]
        ),
    ]
)
