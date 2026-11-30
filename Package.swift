// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MoonshineCoreML",
    // MLState (the decoder's self-attention cache) needs iOS 18, watchOS 11 and macOS 15.
    platforms: [.iOS(.v18), .macOS(.v15), .watchOS(.v11)],
    products: [
        .library(name: "MoonshineCoreML", targets: ["MoonshineCoreML"]),
    ],
    targets: [
        .target(
            name: "MoonshineCoreML",
            // The on-device check's test recording (Transcriber.checkOnThisDevice): 9.6 s of LibriSpeech, 614 KB.
            resources: [.copy("Resources/7729-102255-0028.f32")]
        ),
        .testTarget(
            name: "MoonshineCoreMLTests",
            dependencies: ["MoonshineCoreML"],
            // Recordings and expected transcripts, read from the checkout (RepositoryPaths), not from the bundle.
            exclude: ["Fixtures"]
        ),
    ]
)
