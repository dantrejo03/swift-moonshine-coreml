import Foundation

/// Places in this repo, found from this file's location: the tests always run from a checkout of the repo.
enum RepositoryPaths {
    static let root = URL(filePath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    /// Where scripts/download_models.sh puts the models.
    static let downloadedModels = root.appending(path: "Models")
    static let fixtures = root.appending(path: "Tests/MoonshineCoreMLTests/Fixtures")
    /// The library's resources: the device check's recording lives there, since the package ships it.
    static let libraryResources = root.appending(path: "Sources/MoonshineCoreML/Resources")

    /// A clip's audio: a fixture, or the library's own recording.
    static func clipAudio(named fileName: String) -> URL {
        let fixture = fixtures.appending(path: fileName)
        return FileManager.default.fileExists(atPath: fixture.path) ? fixture : libraryResources.appending(path: fileName)
    }
}
