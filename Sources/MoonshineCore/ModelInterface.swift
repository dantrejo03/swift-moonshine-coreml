import CoreML

/// One input, output or state of a Core ML model: its name, shape and number type, as the code that runs the model
/// expects them. Each model's code lists every one the model has, and loading checks the model against that list.
package struct ModelFeature: Hashable, CustomStringConvertible, Sendable {
    package enum Kind: String, Sendable {
        case input, output, state
    }

    package let kind: Kind
    package let name: String
    package let shape: [Int]
    package let dataType: MLMultiArrayDataType

    package init(_ kind: Kind, _ name: String, shape: [Int], _ dataType: MLMultiArrayDataType) {
        self.kind = kind
        self.name = name
        self.shape = shape
        self.dataType = dataType
    }

    package var description: String { "\(kind.rawValue) \(name) \(shape) \(dataType.name)" }
}

extension MLModel {
    /// Fails unless the model has exactly the expected inputs, outputs and state, with their shapes and number types,
    /// naming what's missing and what's extra. A model from another release then fails here, at load, instead of
    /// transcribing wrongly.
    /// - Parameter modelName: the model's file name without its extension, for the error.
    package func verifyInterface(_ expectedFeatures: Set<ModelFeature>, modelName: String) throws {
        var actualFeatures = Set<String>()
        for (kind, descriptionsByName) in [
            (ModelFeature.Kind.input, modelDescription.inputDescriptionsByName),
            (.output, modelDescription.outputDescriptionsByName),
            (.state, modelDescription.stateDescriptionsByName),
        ] {
            for (featureName, featureDescription) in descriptionsByName {
                if let array = featureDescription.multiArrayConstraint {
                    actualFeatures.insert(ModelFeature(
                        kind, featureName, shape: array.shape.map(\.intValue), array.dataType).description)
                } else if let state = featureDescription.stateConstraint {
                    actualFeatures.insert(ModelFeature(
                        kind, featureName, shape: state.bufferShape, state.dataType).description)
                } else {
                    actualFeatures.insert(
                        "\(kind.rawValue) \(featureName): not an array (feature type \(featureDescription.type.rawValue))")
                }
            }
        }
        let expectedFeatures = Set(expectedFeatures.map(\.description))
        guard actualFeatures == expectedFeatures else {
            throw Moonshine.Error(
                "\(modelName) doesn't have the expected interface, so it's likely a different version of the model. "
                    + "Expected but missing: \(expectedFeatures.subtracting(actualFeatures).sorted()); "
                    + "present but not expected: \(actualFeatures.subtracting(expectedFeatures).sorted())")
        }
    }
}

extension MLMultiArrayDataType {
    /// The number type's name, for error messages.
    package var name: String {
        switch self {
        case .float32: "float32"
        case .float16: "float16"
        case .int32: "int32"
        case .double: "float64"
        default: "data type \(rawValue)"
        }
    }
}
