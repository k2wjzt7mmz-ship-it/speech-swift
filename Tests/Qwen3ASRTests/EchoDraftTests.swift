import XCTest
@testable import Qwen3ASR

final class EchoDraftTests: XCTestCase {
    private func config(_ changes: [String: Any] = [:]) throws -> EchoDraftConfig {
        var json: [String: Any] = [
            "width": 2048, "heads": 16, "kv_heads": 8, "head_dim": 128, "hidden": 6144, "blocks": 1,
            "middle": [7, 14, 21], "guesses": 5, "eps": 1e-6, "rope_theta": 1_000_000.0,
            "memory": "deep", "memory_layer": 21, "carry": "post",
        ]
        json.merge(changes) { $1 }
        return try JSONDecoder().decode(EchoDraftConfig.self, from: JSONSerialization.data(withJSONObject: json))
    }

    func testAcceptsAgreedGuessesPlusTheDecodersOwnToken() {
        let all = EchoDraft.accepted(guesses: [1, 2, 3], choices: [1, 2, 3, 4], end: 9)
        XCTAssertEqual(all.tokens, [1, 2, 3, 4]); XCTAssertEqual(all.agreed, 3)
        let some = EchoDraft.accepted(guesses: [1, 7, 3], choices: [1, 2, 3, 4], end: 9)
        XCTAssertEqual(some.tokens, [1, 2]); XCTAssertEqual(some.agreed, 1)
        let none = EchoDraft.accepted(guesses: [7, 2, 3], choices: [1, 2, 3, 4], end: 9)
        XCTAssertEqual(none.tokens, [1]); XCTAssertEqual(none.agreed, 0)
    }

    func testNothingIsKeptAfterTheEndToken() {
        XCTAssertEqual(EchoDraft.accepted(guesses: [1, 9, 3], choices: [1, 9, 3, 4], end: 9).tokens, [1, 9])
        XCTAssertEqual(EchoDraft.accepted(guesses: [1, 2], choices: [9, 2, 3], end: 9).tokens, [9])
    }

    func testConfigMustFitTheDecoder() throws {
        XCTAssertNoThrow(try config().validate(for: .large8bit))
        XCTAssertThrowsError(try config().validate(for: .small8bit))
        for change in [["memory": "aut"], ["carry": "other"], ["memory_layer": 29], ["middle": [0]], ["guesses": 0]] as [[String: Any]] {
            XCTAssertThrowsError(try config(change).validate(for: .large8bit), "\(change)")
        }
    }

    func testIncompleteWeightFileIsRefused() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        let header = Data(#"{"a":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#.utf8)
        var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header + Data(count: 8)
        try file.write(to: url)
        XCTAssertNoThrow(try EchoDraft.checkComplete(url))
        file.removeLast()
        try file.write(to: url)
        XCTAssertThrowsError(try EchoDraft.checkComplete(url))
        try Data([1, 2]).write(to: url)
        XCTAssertThrowsError(try EchoDraft.checkComplete(url))
    }
}
