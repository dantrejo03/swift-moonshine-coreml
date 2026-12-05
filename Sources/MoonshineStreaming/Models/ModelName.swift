/// The five Core ML models, in the order audio flows through them.
enum ModelName: String, CaseIterable, Sendable {
    case frontend = "Frontend"
    case encoder = "Encoder"
    case adapter = "Adapter"
    case crossKeyValue = "CrossKV"
    case decoderStep = "DecoderStep"

    /// The model as released on Hugging Face: what you add to an app's target.
    var packageFileName: String { "\(rawValue).mlpackage" }
    /// What Xcode compiles packageFileName into, and what the transcriber loads.
    var compiledFileName: String { "\(rawValue).mlmodelc" }
}
