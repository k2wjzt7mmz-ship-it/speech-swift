import Foundation
import MLX
import MLXFast
import MLXNN
import MLXCommon
import os

// Swift port of the EchoDraft draft model and its decoding loop, from examples/mlx_try.py in
// https://github.com/maxkuo-gc/qwen3-asr-draft (Apache-2.0), revision fe34259c329284d4140d9deb061690abbc1ebde4.
// Changes: MLX Swift modules, a cache that is trimmed by slicing, and one GPU synchronization per round.

private let draftLog = Logger(subsystem: "com.felix.hushtype", category: "echoDraft")

public enum EchoDraftError: LocalizedError {
    case unsupported(String)
    public var errorDescription: String? {
        switch self { case .unsupported(let reason): return "Unsupported draft model: \(reason)" }
    }
}

public struct EchoDraftConfig: Codable, Sendable {
    public var width: Int
    public var heads: Int
    public var kvHeads: Int
    public var headDim: Int
    public var hidden: Int
    public var blocks: Int
    /// 1-based decoder layers whose outputs start the carried state.
    public var middle: [Int]
    public var guesses: Int
    public var eps: Float
    public var ropeTheta: Float
    public var memory: String
    /// 1-based decoder layer whose outputs at the audio positions the draft attends to.
    public var memoryLayer: Int
    public var carry: String

    enum CodingKeys: String, CodingKey {
        case width, heads, hidden, blocks, middle, guesses, eps, memory, carry
        case kvHeads = "kv_heads", headDim = "head_dim", ropeTheta = "rope_theta", memoryLayer = "memory_layer"
    }

    /// Throws unless this port implements the variant and it fits the decoder's shape.
    func validate(for text: TextDecoderConfig) throws {
        guard memory == "deep" else { throw EchoDraftError.unsupported("memory \(memory)") }
        guard carry == "post" || carry == "add" else { throw EchoDraftError.unsupported("carry \(carry)") }
        guard width == text.hiddenSize else {
            throw EchoDraftError.unsupported("width \(width), decoder has \(text.hiddenSize)")
        }
        guard blocks > 0, guesses > 0, heads > 0, kvHeads > 0, headDim > 0, hidden > 0, ropeTheta > 0,
              !middle.isEmpty, (middle + [memoryLayer]).allSatisfy({ (1...text.numLayers).contains($0) }) else {
            throw EchoDraftError.unsupported("invalid dimensions or layers")
        }
    }
}

final class EchoDraftBlock: Module {
    let c: EchoDraftConfig
    @ModuleInfo var n1: RMSNorm
    @ModuleInfo var n2: RMSNorm
    @ModuleInfo var nm: RMSNorm
    @ModuleInfo var q: Linear
    @ModuleInfo var k: Linear
    @ModuleInfo var v: Linear
    @ModuleInfo var o: Linear
    @ModuleInfo var qn: RMSNorm
    @ModuleInfo var kn: RMSNorm
    @ModuleInfo var gate: Linear
    @ModuleInfo var up: Linear
    @ModuleInfo var down: Linear

    init(_ c: EchoDraftConfig) {
        self.c = c
        _n1.wrappedValue = RMSNorm(dimensions: c.width, eps: c.eps)
        _n2.wrappedValue = RMSNorm(dimensions: c.width, eps: c.eps)
        _nm.wrappedValue = RMSNorm(dimensions: c.width, eps: c.eps)
        _q.wrappedValue = Linear(c.width, c.heads * c.headDim, bias: false)
        _k.wrappedValue = Linear(c.width, c.kvHeads * c.headDim, bias: false)
        _v.wrappedValue = Linear(c.width, c.kvHeads * c.headDim, bias: false)
        _o.wrappedValue = Linear(c.heads * c.headDim, c.width, bias: false)
        _qn.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.eps)
        _kn.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.eps)
        _gate.wrappedValue = Linear(c.width, c.hidden, bias: false)
        _up.wrappedValue = Linear(c.width, c.hidden, bias: false)
        _down.wrappedValue = Linear(c.hidden, c.width, bias: false)
        super.init()
    }

    private func rope(_ x: MLXArray, _ offset: Int) -> MLXArray {
        MLXFast.RoPE(x, dimensions: c.headDim, traditional: false, base: c.ropeTheta, scale: 1, offset: offset)
    }

    func audio(_ memory: MLXArray, offset: Int) -> (MLXArray, MLXArray) {
        let (b, n) = (memory.dim(0), memory.dim(1))
        let m = nm(memory)
        let keys = kn(k(m).reshaped(b, n, c.kvHeads, c.headDim)).transposed(0, 2, 1, 3)
        let values = v(m).reshaped(b, n, c.kvHeads, c.headDim).transposed(0, 2, 1, 3)
        return (rope(keys, offset), values)
    }

    func callAsFunction(_ x: MLXArray, audio: (MLXArray, MLXArray), offset: Int) -> MLXArray {
        let (b, t) = (x.dim(0), x.dim(1))
        let queries = rope(
            qn(q(n1(x)).reshaped(b, t, c.heads, c.headDim)).transposed(0, 2, 1, 3), offset)
        let y = MLXFast.scaledDotProductAttention(
            queries: queries, keys: audio.0, values: audio.1, scale: 1 / sqrt(Float(c.headDim)), mask: nil)
        let x = x + o(y.transposed(0, 2, 1, 3).reshaped(b, t, c.heads * c.headDim))
        let h = n2(x)
        return x + down(silu(gate(h)) * up(h))
    }
}

/// Guesses the next tokens for Qwen3-ASR. The decoder checks every guess, so a bad draft costs speed, not text.
public final class EchoDraft: Module {
    public let config: EchoDraftConfig
    @ModuleInfo var fuse: Linear
    @ModuleInfo var blocks: [EchoDraftBlock]
    @ModuleInfo var we: Linear
    @ModuleInfo var out: RMSNorm

    /// Token ids the draft scores, or nil for the whole vocabulary. Not a parameter: it stays Int32.
    private var vocab: [MLXArray] = []
    /// Rows of the decoder's quantized embedding for `vocab`: weight, scales, biases.
    private var rows: [MLXArray] = []

    init(_ config: EchoDraftConfig) {
        self.config = config
        _fuse.wrappedValue = Linear((1 + config.middle.count) * config.width, config.width, bias: false)
        _blocks.wrappedValue = (0..<config.blocks).map { _ in EchoDraftBlock(config) }
        _we.wrappedValue = Linear(config.width, config.width, bias: false)
        _out.wrappedValue = RMSNorm(dimensions: config.width, eps: config.eps)
        super.init()
    }

    static func load(from directory: URL, for decoder: QuantizedTextModel) throws -> EchoDraft {
        let config = try JSONDecoder().decode(
            EchoDraftConfig.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        try config.validate(for: decoder.config)

        let file = directory.appendingPathComponent("model.safetensors")
        try checkComplete(file)
        var weights = try WeightLoader.loadSafetensors(url: file)
        let ids = weights.removeValue(forKey: "vocab_ids")
        if let last = weights.removeValue(forKey: "post_norm.weight") { weights["out.weight"] = last }

        let draft = EchoDraft(config)
        let dtype = decoder.embedTokens.scales.dtype
        try draft.update(
            parameters: ModuleParameters.unflattened(weights.mapValues { $0.asType(dtype) }), verify: .all)

        let embed = decoder.embedTokens
        if let ids {
            guard ids.ndim == 1, ids.dim(0) > 0,
                  ids.min().item(Int.self) >= 0, ids.max().item(Int.self) < embed.embeddingCount else {
                throw EchoDraftError.unsupported("vocab_ids outside the decoder's vocabulary")
            }
            let vocab = ids.asType(.int32)
            draft.vocab = [vocab]
            draft.rows = embed.bits == 0
                ? [embed.weight[vocab]] : [embed.weight[vocab], embed.scales[vocab], embed.biases[vocab]]
        }
        eval(draft.parameters(), draft.vocab, draft.rows)
        return draft
    }

    /// MLX reads a cut-off safetensors file without an error, and the missing weights would only make it slow.
    static func checkComplete(_ url: URL) throws {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        let size = try file.seekToEnd()
        try file.seek(toOffset: 0)
        let prefix = try file.read(upToCount: 8) ?? Data()
        let length = prefix.reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
        guard prefix.count == 8, size > 8, length <= min(size - 8, 100_000_000),
              let header = try file.read(upToCount: Int(length)),
              let tensors = try JSONSerialization.jsonObject(with: header) as? [String: Any] else {
            throw EchoDraftError.unsupported("model.safetensors is incomplete")
        }
        let end = tensors.values.compactMap { (($0 as? [String: Any])?["data_offsets"] as? [Int])?.last }.max() ?? 0
        guard UInt64(end) + 8 + length == size else {
            throw EchoDraftError.unsupported("model.safetensors is incomplete")
        }
    }

    private func score(_ x: MLXArray, _ embed: PreQuantizedEmbedding) -> MLXArray {
        switch rows.count {
        case 1: return matmul(x, rows[0].T)
        case 3: return quantizedMM(
            x, rows[0], scales: rows[1], biases: rows[2], transpose: true,
            groupSize: embed.groupSize, bits: embed.bits)
        default: return embed.asLinear(x)
        }
    }

    func encodeAudio(_ memory: MLXArray, offset: Int) -> [(MLXArray, MLXArray)] {
        blocks.map { $0.audio(memory, offset: offset) }
    }

    /// - Parameters:
    ///   - last: decoder output after its final norm at the last accepted position, [1, width]
    ///   - middle: outputs of `config.middle` at that position, each [1, width], not normalized
    ///   - token: the token the decoder just chose, [1]; it will be read at `position`
    /// - Returns: lazily evaluated token ids, [count]
    func guess(
        last: MLXArray, middle: [MLXArray], token: MLXArray, position: Int, count: Int,
        audio: [(MLXArray, MLXArray)], embed: PreQuantizedEmbedding
    ) -> MLXArray {
        let ones = MLXArray.ones([config.width], dtype: last.dtype)
        let normed = middle.map { MLXFast.rmsNorm($0, weight: ones, eps: config.eps) }
        var state = fuse(concatenated([last] + normed, axis: -1)).expandedDimensions(axis: 1)
        var token = token
        var guesses: [MLXArray] = []
        for step in 0..<count {
            state = state + we(embed(token)).expandedDimensions(axis: 1)
            for (block, seen) in zip(blocks, audio) {
                state = block(state, audio: seen, offset: position + step)
            }
            let output = out(state)
            let best = argMax(score(output[0..., 0], embed), axis: -1).asType(.int32)
            if config.carry == "post" { state = output }
            token = vocab.first.map { $0[best] } ?? best
            guesses.append(token)
        }
        return concatenated(guesses, axis: 0)
    }

    var extraBytes: Int { (vocab + rows).reduce(0) { $0 + $1.nbytes } }

    func releaseTables() { vocab = []; rows = [] }
}

/// What one decode did; `rounds` counts decoder passes, the prompt included.
public struct ASRDecodeStats: Sendable {
    public var tokens = 0
    public var rounds = 0
    public var usedDraft = false
}

extension EchoDraft {
    /// Accepts the guesses the decoder agrees with plus the decoder's own next token, up to the end token.
    static func accepted(guesses: [Int32], choices: [Int32], end: Int32) -> (tokens: [Int32], agreed: Int) {
        var agreed = 0
        while agreed < guesses.count, agreed + 1 < choices.count, guesses[agreed] == choices[agreed] { agreed += 1 }
        var tokens = Array(choices.prefix(agreed + 1))
        if let stop = tokens.firstIndex(of: end) { tokens = Array(tokens[...stop]) }
        return (tokens, agreed)
    }
}

extension Qwen3ASRModel {
    /// Folder inside a model folder that holds the draft model's `config.json` and `model.safetensors`.
    public static let draftFolderName = "echodraft"

    /// Loads the draft model beside the weights. Any problem leaves ordinary decoding in place.
    func loadDraftIfPresent(modelDirectory: URL) {
        let folder = modelDirectory.appendingPathComponent(Self.draftFolderName, isDirectory: true)
        guard let textDecoder, FileManager.default.fileExists(atPath: folder.path) else { return }
        do {
            // Without this handler an MLX error, such as a truncated weight file, ends the process.
            draft = try withError { try EchoDraft.load(from: folder, for: textDecoder) }
            draftLog.info("Draft model loaded, \(self.draft?.config.guesses ?? 0, privacy: .public) guesses per round")
        } catch {
            draft = nil
            draftLog.error("Draft model not used: \(error.localizedDescription, privacy: .public)")
        }
    }

    /// Runs every weight and GPU kernel once, so the first real transcription does not pay for loading them.
    public func warmUp() {
        isWarmingUp = true
        defer { isWarmingUp = false }
        // Two lengths: some kernels are chosen by input size.
        for seconds in [2, 8] {
            let audio = (0..<(16_000 * seconds)).map { 0.05 * sin(Float($0) * 0.08) }
            _ = transcribe(audio: audio, sampleRate: 16_000, language: nil, maxTokens: 12)
        }
    }

    /// Greedy decoding from prompt embeddings [1, n, width]. Returns the tokens, with the end token if it was reached.
    /// `shouldStop` is asked between decoder passes; once it is true the tokens so far are returned.
    public func decodeGreedily(
        inputEmbeds: MLXArray, audioRange: Range<Int>, maxTokens: Int, shouldStop: () -> Bool = { false }
    ) -> [Int32] {
        guard let textDecoder, maxTokens > 0 else { return [] }
        let tokens: [Int32]
        if let draft, usesDraft, !audioRange.isEmpty {
            tokens = decodeWithDraft(draft, textDecoder, inputEmbeds, audioRange, maxTokens, shouldStop)
        } else {
            tokens = decodePlainly(textDecoder, inputEmbeds, maxTokens, shouldStop)
        }
        let stats = lastDecodeStats
        draftLog.info("decode draft=\(stats.usedDraft, privacy: .public) tokens=\(stats.tokens, privacy: .public) rounds=\(stats.rounds, privacy: .public)")
        return tokens
    }

    private var endToken: Int32 { isWarmingUp ? -1 : Int32(Qwen3ASRTokens.eosTokenId) }

    private func decodePlainly(
        _ decoder: QuantizedTextModel, _ prompt: MLXArray, _ maxTokens: Int, _ shouldStop: () -> Bool
    ) -> [Int32] {
        var written: [Int32] = []
        var cache: [(MLXArray, MLXArray)]?
        var x = prompt
        var rounds = 0
        while true {
            let (hidden, newCache) = decoder(inputsEmbeds: x, cache: cache)
            cache = newCache
            rounds += 1
            let logits = decoder.embedTokens.asLinear(hidden[0..., (-1)..., 0...])
            let token = argMax(logits, axis: -1).squeezed().item(Int32.self)
            written.append(token)
            if token == endToken || written.count >= maxTokens || shouldStop() { break }
            x = decoder.embedTokens(MLXArray([token]).expandedDimensions(axis: 0))
        }
        lastDecodeStats = ASRDecodeStats(tokens: written.count, rounds: rounds, usedDraft: false)
        return written
    }

    private func decodeWithDraft(
        _ draft: EchoDraft, _ decoder: QuantizedTextModel, _ prompt: MLXArray,
        _ audioRange: Range<Int>, _ maxTokens: Int, _ shouldStop: () -> Bool
    ) -> [Int32] {
        let end = endToken
        let c = draft.config
        let embed = decoder.embedTokens
        var written: [Int32] = []
        var rounds = 1

        var (hidden, cache, kept) = decoder.forward(
            prompt, cache: nil, keeping: Set(c.middle + [c.memoryLayer]))
        let seen = draft.encodeAudio(kept[c.memoryLayer]![0..., audioRange, 0...], offset: audioRange.lowerBound)
        // Position, in the last pass, of the newest token's predecessor; and cache rows that hold accepted tokens.
        var position = prompt.dim(1) - 1
        var length = prompt.dim(1)
        written.append(argMax(embed.asLinear(hidden[0, position...position]), axis: -1).item(Int32.self))

        while written.last != end, written.count < maxTokens, !shouldStop() {
            let count = min(c.guesses, maxTokens - written.count)
            let token = MLXArray([written.last!])
            let guessed = draft.guess(
                last: hidden[0, position...position], middle: c.middle.map { kept[$0]![0, position...position] },
                token: token, position: length, count: count, audio: seen, embed: embed)

            // The guesses are still lazy here, so drafting and checking run as one GPU submission.
            let x = embed(concatenated([token, guessed], axis: 0).expandedDimensions(axis: 0))
            (hidden, cache, kept) = decoder.forward(x, cache: cache, keeping: Set(c.middle))
            let chosen = argMax(embed.asLinear(hidden[0]), axis: -1).asType(.int32)
            eval(guessed, chosen)
            rounds += 1

            let step = EchoDraft.accepted(
                guesses: guessed.asArray(Int32.self), choices: chosen.asArray(Int32.self), end: end)
            written += step.tokens
            position = step.agreed
            length += step.agreed + 1
            if step.agreed < count {
                cache = cache.map { ($0.0[0..., 0..., 0..<length, 0...], $0.1[0..., 0..., 0..<length, 0...]) }
            }
        }
        written = Array(written.prefix(maxTokens))
        lastDecodeStats = ASRDecodeStats(tokens: written.count, rounds: rounds, usedDraft: true)
        return written
    }
}
