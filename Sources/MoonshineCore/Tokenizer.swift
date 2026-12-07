import Foundation


extension Moonshine {
    package enum Token: Sendable {
        case special
        case byte(UInt8)
        case text(String)
    }
}


extension Moonshine {
    /// Turns token ids into text exactly as Hugging Face's `tokenizer.decode(ids, skip_special_tokens=True)` does with
    /// Moonshine's tokenizer.json.
    package struct Tokenizer: Sendable {
        /// The tokenizer's file in a models directory.
        package static let fileName = "tokenizer.json"

        package let tokens: [Token]

        package init(tokens: [Token]) {
            self.tokens = tokens
        }

        package func text(fromTokenIDs tokenIDs: [Int]) throws -> String {
            var text = ""
            var pendingBytes: [UInt8] = []
            func flushPendingBytes() {
                guard !pendingBytes.isEmpty else { return }
                text += String(validating: pendingBytes, as: UTF8.self)
                ?? String(repeating: "\u{FFFD}", count: pendingBytes.count)
                pendingBytes.removeAll()
            }
            for tokenID in tokenIDs {
                guard tokens.indices.contains(tokenID) else {
                    throw Moonshine.Error("token \(tokenID) is outside the vocabulary of \(tokens.count) tokens")
                }
                switch tokens[tokenID] {
                case .special:
                    continue
                case .byte(let byte):
                    pendingBytes.append(byte)
                case .text(let tokenText):
                    flushPendingBytes()
                    text += tokenText
                }
            }
            flushPendingBytes()
            return text.hasPrefix(" ") ? String(text.dropFirst()) : text
        }
    }
}

/// Reads the token for every id from 0 up to `vocabularySize` from a Hugging Face tokenizer.json.
package func loadTokenTable(from tokenizerFileURL: URL, vocabularySize: Int) throws -> [Moonshine.Token] {
    try loadTokenTable(fromTokenizerFileData: Data(contentsOf: tokenizerFileURL), vocabularySize: vocabularySize)
}

func loadTokenTable(fromTokenizerFileData tokenizerFileData: Data, vocabularySize: Int) throws -> [Moonshine.Token] {
    // JSONSerialization, not JSONDecoder: NSDictionary compares keys code unit by code unit, while Swift's Dictionary
    // compares them by canonical equivalence and would merge pieces such as "ί" with tonos (U+03AF, token 30207) and
    // with oxia (U+1F77, token 30873).
    guard let tokenizerFile = try? JSONSerialization.jsonObject(with: tokenizerFileData) as? NSDictionary,
          let vocabulary = (tokenizerFile["model"] as? NSDictionary)?["vocab"] as? NSDictionary,
          let addedTokens = tokenizerFile["added_tokens"] as? [NSDictionary],
          let decoderChain = tokenizerFile["decoder"] as? NSDictionary
    else {
        throw Moonshine.Error("the tokenizer file isn't a Hugging Face tokenizer.json with model.vocab, "
            + "added_tokens and decoder")
    }

    let moonshineDecoderChain = try JSONSerialization.jsonObject(with: Data(#"""
        {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]}
        """#.utf8)) as! NSDictionary
    guard decoderChain == moonshineDecoderChain else {
        throw Moonshine.Error("the tokenizer's decoder chain isn't the one this code implements "
            + "(Replace ▁ with a space, ByteFallback, Fuse, Strip one leading space)")
    }

    var tokens = [Moonshine.Token?](repeating: nil, count: vocabularySize)
    func setToken(_ token: Moonshine.Token, forTokenID tokenID: Int) throws {
        guard tokens.indices.contains(tokenID) else {
            throw Moonshine.Error("the tokenizer has token \(tokenID); the model's vocabulary is \(vocabularySize) tokens")
        }
        tokens[tokenID] = token
    }

    for (content, tokenID) in vocabulary {
        guard let content = content as? String, let tokenID = tokenID as? Int else {
            throw Moonshine.Error("a tokenizer vocabulary entry isn't text and a token id: \(content): \(tokenID)")
        }
        try setToken(token(fromVocabularyEntry: content), forTokenID: tokenID)
    }
    // After the vocabulary, so added tokens win: <unk>, <s> and </s> are in both, and here they're marked special.
    for addedToken in addedTokens {
        guard let tokenID = addedToken["id"] as? Int,
              let content = addedToken["content"] as? String,
              let isSpecial = addedToken["special"] as? Bool
        else {
            throw Moonshine.Error("an entry of the tokenizer's added_tokens has no id, content and special")
        }
        try setToken(isSpecial ? .special : token(fromVocabularyEntry: content), forTokenID: tokenID)
    }

    let missingTokenIDs = tokens.indices.filter { tokens[$0] == nil }
    guard missingTokenIDs.isEmpty else {
        throw Moonshine.Error("the tokenizer has no text for \(missingTokenIDs.count) of the model's \(vocabularySize) "
            + "token ids, starting with \(missingTokenIDs.prefix(5).map(String.init).joined(separator: ", "))")
    }
    return tokens.compactMap { $0 }
}

/// `<0xNN>` is a byte; anything else is text, with each ▁ (SentencePiece's "a space goes here") made a space.
private func token(fromVocabularyEntry content: String) -> Moonshine.Token {
    if content.count == 6, content.hasPrefix("<0x"), content.hasSuffix(">"),
       let byte = UInt8(content.dropFirst(3).dropLast(), radix: 16) {
        return .byte(byte)
    }
    return .text(content.replacingOccurrences(of: "▁", with: " "))
}
