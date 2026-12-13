import Foundation
import SwiftUI
import Translation
import MacDubCore

/// Bridges the pipeline to a translation engine.
///
/// Apple's `Translation` framework: `TranslationSession` is only obtainable through the SwiftUI
/// `.translationTask` modifier and is valid only while that modifier's closure is running. So
/// `TranslationHostView` (an invisible view in the main window) calls `run(session:)` and keeps
/// it alive as a job loop; the rest of the app just calls `translate(_:)`.
///
/// Hy-MT3: the local Ollama model on :11434, with the system prompt and glossary read from
/// editable files under ~/.macdub on every sentence (edits apply to the next sentence).
@MainActor
final class TranslationBridge: ObservableObject {
    enum Status: Equatable {
        case idle
        case preparing
        case ready
        case unavailable(String)
    }

    enum Engine {
        case apple
        case hymt3
    }

    /// Which engine `translate(_:)` uses; set from Settings before each session starts.
    var engine: Engine = .hymt3

    /// Bound by `TranslationHostView`. Changing it restarts the session.
    @Published var configuration: TranslationSession.Configuration?
    @Published private(set) var status: Status = .idle

    private struct Job {
        let text: String
        let completion: (Result<String, Error>) -> Void
    }

    private var pending: [Job] = []
    private var waiter: CheckedContinuation<Job?, Never>?
    private let maxPending = 32

    // MARK: Public API

    func configure(source: Locale.Language, target: Locale.Language) {
        if let c = configuration, c.source == source, c.target == target {
            return
        }
        status = .idle
        configuration = TranslationSession.Configuration(source: source, target: target)
    }

    /// Ask the session to (re)prepare; shows the model download sheet if needed.
    func prepare() {
        if configuration == nil { return }
        status = .idle
        configuration?.invalidate()
    }

    func translate(_ text: String, onClause: ((String) -> Void)? = nil) async throws -> String {
        if engine == .hymt3 { return try await translateWithHyMT3(text, onClause: onClause) }
        if case .unavailable(let msg) = status { throw MacDubError.translationFailed(msg) }
        return try await withCheckedThrowingContinuation { cont in
            enqueue(Job(text: text) { cont.resume(with: $0) })
        }
    }

    func cancelPending() {
        let jobs = pending
        pending.removeAll()
        for job in jobs { job.completion(.failure(CancellationError())) }
    }

    // MARK: Hy-MT3 (local Ollama on :11434)

    /// System prompt and glossary live in editable files under ~/.macdub; re-read per sentence
    /// so hand edits apply to the next sentence without a rebuild or restart.
    static let hyMT3SystemPromptURL = MacDubPaths.dataDirectory.appendingPathComponent("hy-mt3-system.txt")
    static let hyMT3GlossaryURL = MacDubPaths.dataDirectory.appendingPathComponent("hy-mt3-glossary.txt")

    static let defaultHyMT3SystemPrompt = """
    你现在是翻译小助手。你此时的工作环境为：输入的信息是对话者说的内容，输出为内容连贯、逻辑合理、且最小限度调整原句的一句一句流利的中文。你输出的内容将会以语音的方式播放给用户。禁止私自替换对话者说的内容。
    """

    static let defaultHyMT3Glossary = """
    agents → 智能体
    shipped → 交付
    PRs → PR
    tailwind → 利好
    robotaxi → Robotaxi（无人出租车）
    """

    /// Writes the two editable prompt files with their defaults on first launch.
    static func installHyMT3PromptFiles() {
        let fm = FileManager.default
        try? fm.createDirectory(at: MacDubPaths.dataDirectory, withIntermediateDirectories: true)
        if !fm.fileExists(atPath: hyMT3SystemPromptURL.path) {
            try? defaultHyMT3SystemPrompt.write(to: hyMT3SystemPromptURL, atomically: true, encoding: .utf8)
        }
        if !fm.fileExists(atPath: hyMT3GlossaryURL.path) {
            try? defaultHyMT3Glossary.write(to: hyMT3GlossaryURL, atomically: true, encoding: .utf8)
        }
    }

    /// Prompt + glossary lines, as sent to the model ("术语表" block omitted when the file is empty).
    private func hyMT3SystemPrompt(previous: String?) -> String {
        let prompt = (try? String(contentsOf: Self.hyMT3SystemPromptURL, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? Self.defaultHyMT3SystemPrompt
        var system = prompt
        if let glossary = (try? String(contentsOf: Self.hyMT3GlossaryURL, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines), !glossary.isEmpty {
            system += "\n\n术语表（必须遵守）：\n" + glossary
        }
        // Previous source sentence as disambiguation context (verified not to pollute the output).
        if let previous, !previous.isEmpty {
            system += "\n\n上一句原文（仅供消歧，不要翻译它）：" + previous
        }
        return system
    }

    /// Source text of the previous translated sentence, for disambiguation context.
    private var hyMT3PreviousSource: String?

    private func translateWithHyMT3(_ text: String, onClause: ((String) -> Void)?) async throws -> String {
        var request = URLRequest(url: LocalLLM.ollamaBase.appendingPathComponent("api/generate"))
        request.httpMethod = "POST"
        request.timeoutInterval = 15
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body: [String: Any] = [
            "model": "hy-mt3",
            "system": hyMT3SystemPrompt(previous: hyMT3PreviousSource),
            "prompt": text,
            // Stream so clauses can go out (cascade TTS) while the rest is still generating.
            "stream": true,
            // keep_alive -1 keeps the model resident; num_ctx bounds the KV cache (GGUF default is 128K).
            "keep_alive": -1,
            "options": ["num_ctx": 4096],
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        if let http = response as? HTTPURLResponse, http.statusCode != 200 {
            throw MacDubError.translationFailed("Ollama HTTP \(http.statusCode)")
        }

        // NDJSON: one {"response": "..."} per generated piece. Cut a clause at Chinese/ASCII
        // punctuation, or after 30 characters of unpunctuated text, and hand it to `onClause`.
        let terminators: Set<Character> = ["，", "。", "！", "？", "；", "：", "、", "…", ",", ".", "!", "?", ";", ":"]
        var full = ""
        var clauseBuffer = ""
        for try await line in bytes.lines {
            guard let data = line.data(using: .utf8),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let piece = json["response"] as? String else { continue }
            full += piece
            clauseBuffer += piece
            while let end = clauseBuffer.firstIndex(where: { terminators.contains($0) }) {
                let cut = clauseBuffer.index(after: end)
                let clause = String(clauseBuffer[..<cut]).trimmingCharacters(in: .whitespacesAndNewlines)
                clauseBuffer = String(clauseBuffer[cut...])
                if !clause.isEmpty { onClause?(clause) }
            }
            if clauseBuffer.count >= 30 {
                onClause?(clauseBuffer)
                clauseBuffer = ""
            }
        }
        let rest = clauseBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
        if !rest.isEmpty { onClause?(rest) }

        let translated = full.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !translated.isEmpty else {
            throw MacDubError.translationFailed("empty Hy-MT3 response")
        }
        hyMT3PreviousSource = text
        return translated
    }

    // MARK: Session loop (called by TranslationHostView)

    func run(session: TranslationSession) async {
        Log.translation.info("Translation session started")
        status = .preparing
        do {
            try await session.prepareTranslation()
            status = .ready
            Log.translation.info("Translation model ready")
        } catch {
            Log.translation.error("prepareTranslation failed: \(error.localizedDescription, privacy: .public)")
            status = .unavailable(error.localizedDescription)
            cancelPending()
            return
        }

        while !Task.isCancelled, let job = await nextJob() {
            do {
                let response = try await session.translate(job.text)
                job.completion(.success(response.targetText))
            } catch {
                Log.translation.error("translate failed: \(error.localizedDescription, privacy: .public)")
                job.completion(.failure(MacDubError.translationFailed(error.localizedDescription)))
            }
        }
        Log.translation.info("Translation session ended")
        if status == .ready { status = .idle }
    }

    // MARK: Queue

    private func enqueue(_ job: Job) {
        if let waiter {
            self.waiter = nil
            waiter.resume(returning: job)
            return
        }
        pending.append(job)
        if pending.count > maxPending {
            // Way behind: drop the oldest so the dub keeps up with the video.
            let dropped = pending.removeFirst()
            dropped.completion(.failure(CancellationError()))
        }
    }

    private func nextJob() async -> Job? {
        if !pending.isEmpty { return pending.removeFirst() }
        return await withTaskCancellationHandler {
            await withCheckedContinuation { (cont: CheckedContinuation<Job?, Never>) in
                if Task.isCancelled {
                    cont.resume(returning: nil)
                } else {
                    waiter = cont
                }
            }
        } onCancel: {
            Task { @MainActor in
                let w = self.waiter
                self.waiter = nil
                w?.resume(returning: nil)
            }
        }
    }
}

/// Invisible view that owns the `TranslationSession`. Put it anywhere in the main window.
struct TranslationHostView: View {
    @ObservedObject var bridge: TranslationBridge

    var body: some View {
        Color.clear
            .frame(width: 0, height: 0)
            .translationTask(bridge.configuration) { session in
                await bridge.run(session: session)
            }
    }
}

// MARK: - Language catalogue helpers

enum TranslationCatalog {
    /// Languages the Translation framework can produce, sorted by display name.
    static func supportedTargetLanguages() async -> [Locale.Language] {
        let langs = await LanguageAvailability().supportedLanguages
        return langs.sorted { displayName($0).localizedCaseInsensitiveCompare(displayName($1)) == .orderedAscending }
    }

    static func status(from source: Locale.Language, to target: Locale.Language) async -> LanguageAvailability.Status {
        await LanguageAvailability().status(from: source, to: target)
    }

    /// "español (es)", "español (México) (es-MX)". The minimal identifier: the maximal one
    /// spells out the inferred script and region ("español (latino, España)").
    static func displayName(_ language: Locale.Language) -> String {
        let id = language.minimalIdentifier
        let name = Locale.current.localizedString(forIdentifier: id) ?? id
        return "\(name) (\(language.minimalIdentifier))"
    }
}
