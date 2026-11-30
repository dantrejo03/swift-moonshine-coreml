import Foundation

/// Turns token ids into text from the model's `tokenizer.json` exactly as Hugging Face's
/// `tokenizer.decode(ids, skip_special_tokens=True)` does. Special tokens are dropped. Then the file's own decoder chain
/// runs: each ▁ becomes a space, each run of byte tokens (`<0xE2>` …) becomes its UTF-8 text, or one U+FFFD per byte if
/// the run as a whole isn't valid UTF-8, everything is joined, and one leading space is stripped.
///
/// Loading checks that the file's decoder chain is exactly that one, so a tokenizer that decodes differently fails
/// instead of giving text that is subtly wrong.
struct Tokenizer: Sendable {
    private enum Piece: Sendable {
        /// Dropped from the text.
        case special
        /// `<0xNN>`: one byte of a character the vocabulary lacks.
        case byte(UInt8)
        /// Text, with each ▁ already turned into a space.
        case text(String)
    }

    private let pieceByTokenID: [Piece]

    init(contentsOf tokenizerFileURL: URL) throws {
        try self.init(tokenizerFileData: Data(contentsOf: tokenizerFileURL), vocabularySize: ModelShape.vocabularySize)
    }

    /// - Parameter vocabularySize: how many token ids the file must cover, every one from 0 up.
    init(tokenizerFileData: Data, vocabularySize: Int) throws {
        let file: TokenizerFile
        let vocabulary: [(content: String, tokenID: Int)]
        do {
            file = try JSONDecoder().decode(TokenizerFile.self, from: tokenizerFileData)
            vocabulary = try Self.vocabulary(fromTokenizerFileData: tokenizerFileData)
        } catch {
            throw Moonshine.Error("the tokenizer file isn't a Hugging Face tokenizer.json this code can read: \(error)")
        }
        guard file.model.type == "BPE", file.model.byteFallback == true else {
            throw Moonshine.Error("the tokenizer is \(file.model.type) with byte_fallback \(file.model.byteFallback.map { "\($0)" } ?? "unset"); "
                + "this code decodes a BPE tokenizer with byte fallback")
        }
        guard file.decoder == TokenizerFile.Decoder.expected else {
            throw Moonshine.Error("the tokenizer's decoder chain isn't the one this code implements "
                + "(Replace ▁ with a space, ByteFallback, Fuse, Strip one leading space)")
        }

        var pieces = [Piece?](repeating: nil, count: vocabularySize)
        func add(_ piece: Piece, forTokenID tokenID: Int) throws {
            guard pieces.indices.contains(tokenID) else {
                throw Moonshine.Error("the tokenizer has token \(tokenID); the model's vocabulary is \(vocabularySize) tokens")
            }
            pieces[tokenID] = piece
        }
        for (content, tokenID) in vocabulary {
            try add(Self.piece(forVocabularyEntry: content), forTokenID: tokenID)
        }
        // After the vocabulary: <unk>, <s> and </s> are in both, and here they're marked special.
        for addedToken in file.addedTokens {
            try add(addedToken.special ? .special : Self.piece(forVocabularyEntry: addedToken.content), forTokenID: addedToken.id)
        }
        let missingTokenIDs = pieces.indices.filter { pieces[$0] == nil }
        guard missingTokenIDs.isEmpty else {
            throw Moonshine.Error("the tokenizer has no text for \(missingTokenIDs.count) of the model's \(vocabularySize) "
                + "token ids, starting with \(missingTokenIDs.prefix(5).map(String.init).joined(separator: ", "))")
        }
        pieceByTokenID = pieces.compactMap { $0 }
    }

    func text(forTokenIDs tokenIDs: [Int]) throws -> String {
        var text = ""
        var pendingBytes: [UInt8] = []
        func flushPendingBytes() {
            guard !pendingBytes.isEmpty else { return }
            if let decoded = String(validating: pendingBytes, as: UTF8.self) {
                text += decoded
            } else {
                text += String(repeating: "\u{FFFD}", count: pendingBytes.count)
            }
            pendingBytes.removeAll()
        }
        for tokenID in tokenIDs {
            guard pieceByTokenID.indices.contains(tokenID) else {
                throw Moonshine.Error("token \(tokenID) is outside the vocabulary of \(pieceByTokenID.count) tokens")
            }
            switch pieceByTokenID[tokenID] {
            case .special:
                continue
            case .byte(let byte):
                pendingBytes.append(byte)
            case .text(let pieceText):
                flushPendingBytes()
                text += pieceText
            }
        }
        flushPendingBytes()
        return text.hasPrefix(" ") ? String(text.dropFirst()) : text
    }

    /// model.vocab, read with JSONSerialization because its dictionary compares keys code unit by code unit. Swift's
    /// String compares them by canonical equivalence, so JSONDecoder would merge pieces such as "ί" with tonos (U+03AF,
    /// token 30207) and with oxia (U+1F77, token 30873), and lose one of each pair.
    private static func vocabulary(fromTokenizerFileData data: Data) throws -> [(content: String, tokenID: Int)] {
        guard let file = try JSONSerialization.jsonObject(with: data) as? NSDictionary,
              let model = file["model"] as? NSDictionary,
              let vocab = model["vocab"] as? NSDictionary
        else {
            throw Moonshine.Error("the tokenizer file has no model.vocab")
        }
        var vocabulary: [(content: String, tokenID: Int)] = []
        vocabulary.reserveCapacity(vocab.count)
        var unreadableEntryCount = 0
        vocab.enumerateKeysAndObjects { key, value, _ in
            guard let content = key as? NSString, let tokenID = value as? NSNumber else {
                unreadableEntryCount += 1
                return
            }
            vocabulary.append((content as String, tokenID.intValue))
        }
        guard unreadableEntryCount == 0 else {
            throw Moonshine.Error("\(unreadableEntryCount) of the tokenizer's vocabulary entries aren't text and a token id")
        }
        return vocabulary
    }

    /// `<0xNN>` is a byte; anything else is text, with each ▁ (SentencePiece's "a space goes here") made a space.
    private static func piece(forVocabularyEntry content: String) -> Piece {
        if content.count == 6, content.hasPrefix("<0x"), content.hasSuffix(">"),
           let byte = UInt8(content.dropFirst(3).dropLast(), radix: 16) {
            return .byte(byte)
        }
        return .text(content.replacingOccurrences(of: "▁", with: " "))
    }
}

/// The parts of a Hugging Face tokenizer.json that decoding uses.
private struct TokenizerFile: Decodable {
    /// Without its vocab: Tokenizer.vocabulary(fromTokenizerFileData:) reads that.
    struct Model: Decodable {
        let type: String
        let byteFallback: Bool?

        enum CodingKeys: String, CodingKey {
            case type
            case byteFallback = "byte_fallback"
        }
    }

    struct AddedToken: Decodable {
        let id: Int
        let content: String
        let special: Bool
    }

    struct Decoder: Decodable, Equatable {
        struct Step: Decodable, Equatable {
            struct Pattern: Decodable, Equatable {
                let string: String?

                enum CodingKeys: String, CodingKey {
                    case string = "String"
                }
            }

            let type: String
            var pattern: Pattern? = nil
            var content: String? = nil
            var start: Int? = nil
            var stop: Int? = nil
        }

        let type: String
        let decoders: [Step]

        /// Moonshine's chain, the one Tokenizer.text(forTokenIDs:) implements.
        static let expected = Decoder(type: "Sequence", decoders: [
            Step(type: "Replace", pattern: Step.Pattern(string: "▁"), content: " "),
            Step(type: "ByteFallback"),
            Step(type: "Fuse"),
            Step(type: "Strip", content: " ", start: 1, stop: 0),
        ])
    }

    let model: Model
    let addedTokens: [AddedToken]
    let decoder: Decoder

    enum CodingKeys: String, CodingKey {
        case model, decoder
        case addedTokens = "added_tokens"
    }
}
