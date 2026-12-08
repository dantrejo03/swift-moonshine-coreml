import Foundation

/// The folder the transcriber loads from: the two compiled models, the decoder's tables and the tokenizer, side by side,
/// as Xcode puts them in an app bundle. They aren't part of this package; scripts/download_models.sh downloads them.
enum ModelsDirectory {
    static let audioEncoderName = "AudioEncoder"
    static let textDecoderName = "TextDecoder"

    private static let modelNames = [audioEncoderName, textDecoderName]

    static func compiledModelURL(named name: String, in directory: URL) -> URL {
        directory.appending(path: "\(name).mlmodelc")
    }

    /// Fails unless every file is there, naming all the missing ones and saying where they come from, so a wrong folder
    /// or a skipped download doesn't show up as one file's load error.
    static func verifyEveryFileIsPresent(in directory: URL) throws {
        let requiredFileNames = modelNames.map { "\($0).mlmodelc" } + DecoderTable.allCases.map(\.fileName)
            + [Moonshine.Tokenizer.fileName]
        let missingFileNames = requiredFileNames.filter { !fileExists(named: $0, in: directory) }
        guard !missingFileNames.isEmpty else { return }

        let missing = "\(directory.path) is missing \(missingFileNames.joined(separator: ", "))."
        let uncompiledModelFileNames = modelNames.map { "\($0).mlpackage" }.filter { fileExists(named: $0, in: directory) }
        if !uncompiledModelFileNames.isEmpty {
            throw Moonshine.Error(
                "\(missing) It has \(uncompiledModelFileNames.joined(separator: " and ")), but the transcriber loads "
                    + "compiled models (.mlmodelc). In an app, add the .mlpackage files to the target and Xcode compiles "
                    + "them into the bundle; on a Mac, compile each one with MLModel.compileModel(at:).")
        }
        throw Moonshine.Error(
            "\(missing) Is it the right folder? The models aren't part of this package; "
                + "\(Moonshine.modelsDownloadInstructionsURL) says how to download them. In an app, add the two .mlpackage "
                + "files, the three .f32 tables and tokenizer.json to the target and pass Bundle.main.resourceURL.")
    }

    private static func fileExists(named fileName: String, in directory: URL) -> Bool {
        FileManager.default.fileExists(atPath: directory.appending(path: fileName).path)
    }
}
