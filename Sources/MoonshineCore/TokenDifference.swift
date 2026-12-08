/// nil when the token ids are identical; otherwise where they first differ, with each side's token and its text.
package func describeFirstDifference(
    between tokenIDs: [Int], and referenceTokenIDs: [Int], tokenizer: Moonshine.Tokenizer
) -> String? {
    guard tokenIDs != referenceTokenIDs else { return nil }
    let position = zip(tokenIDs, referenceTokenIDs).enumerated().first { $0.element.0 != $0.element.1 }?.offset
        ?? min(tokenIDs.count, referenceTokenIDs.count)
    func describeToken(at position: Int, of tokenIDs: [Int]) -> String {
        guard position < tokenIDs.count else { return "(none: the decode had stopped)" }
        return "\(tokenIDs[position]) \((try? tokenizer.text(fromTokenIDs: [tokenIDs[position]])).debugDescription)"
    }
    return "first difference at position \(position) of \(tokenIDs.count) tokens (reference \(referenceTokenIDs.count)): "
        + "this run \(describeToken(at: position, of: tokenIDs)), reference \(describeToken(at: position, of: referenceTokenIDs))"
}
