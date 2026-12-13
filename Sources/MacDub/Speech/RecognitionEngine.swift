import Foundation
import Speech
import AVFAudio

/// A streaming speech recognizer as `SpeechAndTranslationManager` sees it. Implementations:
/// `SFSpeechEngine` (macOS 15, `SFSpeechRecognizer`) and `SpeechAnalyzerEngine` (macOS 26).
///
/// A *run* is one cumulative transcript that keeps being revised. The manager may end a run
/// (`restart()`) after silence or when it grows too long; the engine may end one itself by
/// reporting `isFinal` or `onRunEnded`. Callbacks arrive on arbitrary threads.
protocol RecognitionEngine: AnyObject {
    /// Latest cumulative transcript of the current run.
    var onTranscript: ((_ text: String, _ isFinal: Bool) -> Void)? { get set }
    /// The run ended on its own (error, or the recognizer closed the task).
    var onRunEnded: ((Error?) -> Void)? { get set }
    /// Whether the manager should rotate runs periodically (`SFSpeechRecognizer` tasks degrade).
    var needsPeriodicRestart: Bool { get }

    func start(locale: Locale) throws
    func append(_ buffer: AVAudioPCMBuffer)
    /// Begin a new run; the manager has already flushed the previous one.
    func restart()
    func stop()

    /// Provisional text not yet part of `onTranscript` (engines that segment finals only), for
    /// showing live; "" when it was finalized.
    var onVolatile: ((String) -> Void)? { get set }

    /// True when the end of the current transcript is still provisional (it may grow, e.g.
    /// "predomin" → "predominates"). Engines that report finished words only return false.
    var tailIsVolatile: Bool { get }
    /// `restart()`, except that the last word of the volatile tail was *not* emitted by the
    /// manager: it must come back at the start of the next results.
    func restart(holdingBackLastWord: Bool)

    /// Whether `restart()` lets the previous run finish (its audio ended, not cancelled) and
    /// reports its last transcript through `onPreviousRunEnded`.
    var finishesPreviousRun: Bool { get }
    /// The speaker paused: turn what is still provisional into final results now instead of
    /// waiting for more speech (SpeechAnalyzer holds a lone sentence back for seconds).
    func finalizeAtPause()
    /// The last transcript of the run `restart()` ended, once it finished or gave up ("" if it
    /// said nothing more). Called exactly once per restart when `finishesPreviousRun`.
    var onPreviousRunEnded: ((String) -> Void)? { get set }
}

extension RecognitionEngine {
    var tailIsVolatile: Bool { false }
    func restart(holdingBackLastWord: Bool) { restart() }
    var finishesPreviousRun: Bool { false }
    func finalizeAtPause() {}
    var onPreviousRunEnded: ((String) -> Void)? { get { nil } set {} }
}

enum RecognitionEngineKind: String, CaseIterable, Identifiable {
    case auto      // analyzer when the OS offers it, else legacy
    case legacy    // SFSpeechRecognizer, macOS 15+
    case analyzer  // SpeechAnalyzer / SpeechTranscriber, macOS 26+
    case llama     // local Qwen3-ASR through llama-server (:8812), batch per chunk

    var id: String { rawValue }

    /// True only when the OS has SpeechAnalyzer *and* the app was built with an SDK that knows it.
    static var analyzerSupported: Bool {
        #if compiler(>=6.2)
        if #available(macOS 26.0, *) { return true }
        #endif
        return false
    }

    /// Why SpeechAnalyzer can't be used here, or nil when it can.
    static var analyzerUnavailableReason: String? {
        if analyzerSupported { return nil }
        if !SystemInfo.builtWithMacOS26SDK { return L("this build was compiled without the macOS 26 SDK") }
        return L("requires macOS 26")
    }

    /// Choices shown in the UI: on macOS 15 only "auto" and "legacy" make sense.
    static var available: [RecognitionEngineKind] {
        analyzerSupported ? [.auto, .analyzer, .legacy, .llama] : [.auto, .legacy, .llama]
    }

    /// The concrete engine `auto` resolves to on this machine.
    var resolved: RecognitionEngineKind {
        switch self {
        case .auto: return Self.analyzerSupported ? .analyzer : .legacy
        case .analyzer: return Self.analyzerSupported ? .analyzer : .legacy
        case .legacy: return .legacy
        case .llama: return .llama
        }
    }

    var title: String {
        switch self {
        case .auto: return Self.analyzerSupported
            ? L("Automatic · SpeechAnalyzer (macOS 26)")
            : L("Automatic · SFSpeechRecognizer (SpeechAnalyzer needs macOS 26)")
        case .legacy: return "SFSpeechRecognizer"
        case .analyzer: return "SpeechAnalyzer · macOS 26 (experimental)"
        case .llama: return L("Qwen3-ASR · local server (experimental)")
        }
    }
}

// MARK: - SFSpeechRecognizer engine

/// Wraps `SFSpeechRecognizer` on-device recognition. Each run is one `SFSpeechAudioBufferRecognitionRequest`.
final class SFSpeechEngine: RecognitionEngine {
    var onTranscript: ((String, Bool) -> Void)?
    var onRunEnded: ((Error?) -> Void)?
    var onVolatile: ((String) -> Void)?  // SFSpeechRecognizer's partials go through onTranscript
    var onPreviousRunEnded: ((String) -> Void)?
    let needsPeriodicRestart = true
    let finishesPreviousRun = true
    /// Longest wait for a run whose audio was ended to deliver its final result.
    var finishTimeout: TimeInterval = 2

    private var recognizer: SFSpeechRecognizer?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var generation = 0
    /// The current run already ended by itself (final result or error): nothing to finish.
    private var runEnded = false
    /// Runs being finished after `restart()`: generation → last transcript seen.
    private var finishing: [Int: (task: SFSpeechRecognitionTask?, text: String)] = [:]
    /// Restarts that came while a run was finishing (the next task not started yet): their
    /// empty reports must follow the finishing run's, in order.
    private var reportsAfterFinish = 0
    private let lock = NSLock()

    /// Whether this Mac can recognise that language without the network.
    ///
    /// The answer is **memoised**, and that is the whole point: asking means building an
    /// `SFSpeechRecognizer` and reading `supportsOnDeviceRecognition`, which is a *synchronous
    /// XPC round-trip* to the speech daemon. The picker of spoken languages asked it once per
    /// language inside a SwiftUI body, so every redraw fired one blocking call per language —
    /// and while dubbing runs the body redraws many times a second (level meter, partials).
    /// macOS filed CPU-exhaustion reports at 78 % average and the window froze.
    ///
    /// The cache can go stale in exactly one way: the person downloads a dictation language
    /// while the app is open. `invalidateOnDeviceCache()` covers it and is called wherever the
    /// app re-reads its capabilities.
    static func supportsOnDevice(_ locale: Locale) -> Bool {
        let key = locale.identifier
        onDeviceLock.lock()
        if let known = onDeviceCache[key] {
            onDeviceLock.unlock()
            return known
        }
        onDeviceLock.unlock()

        let answer = SFSpeechRecognizer(locale: locale)?.supportsOnDeviceRecognition == true

        onDeviceLock.lock()
        onDeviceCache[key] = answer
        onDeviceLock.unlock()
        return answer
    }

    /// Forget what was asked, so a language downloaded just now is seen.
    static func invalidateOnDeviceCache() {
        onDeviceLock.lock()
        onDeviceCache.removeAll()
        onDeviceLock.unlock()
    }

    private static var onDeviceCache: [String: Bool] = [:]
    private static let onDeviceLock = NSLock()

    func start(locale: Locale) throws {
        guard let recognizer = SFSpeechRecognizer(locale: locale) else {
            throw MacDubError.speechLocaleUnsupported(locale.identifier)
        }
        guard recognizer.supportsOnDeviceRecognition else {
            throw MacDubError.onDeviceRecognitionUnavailable(locale.identifier)
        }
        guard recognizer.isAvailable else {
            throw MacDubError.speechRecognizerUnavailable(locale.identifier)
        }
        recognizer.defaultTaskHint = .dictation
        recognizer.queue = OperationQueue()
        self.recognizer = recognizer
        restart()
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        lock.lock(); let request = self.request; lock.unlock()
        request?.append(buffer)
    }

    /// Cancelling the task (what this did before) threw away the audio the request had received
    /// but not transcribed yet — 0.5–1.5 s of speech at every rotation. Now the old request's
    /// audio is ended and its task finishes (final result in ~1 s, or `finishTimeout`); its last
    /// transcript goes to `onPreviousRunEnded`. The new request receives audio right away, but
    /// its task starts only then: a second on-device task cancels the first one (error 301),
    /// even on another `SFSpeechRecognizer`. It catches up on the buffered audio.
    func restart() {
        lock.lock()
        let previous = generation
        if task != nil, !runEnded {
            request?.endAudio()
            finishing[previous] = (task, lastText)
            DispatchQueue.global().asyncAfter(deadline: .now() + finishTimeout) { [weak self] in
                self?.finishRun(previous, cancel: true)
            }
        } else {
            task?.cancel()
        }
        let nothingToFinish = finishing[previous] == nil
        if nothingToFinish, deferredStart != nil {
            // Still finishing an older run: keep collecting audio in the waiting request.
            reportsAfterFinish += 1
            lock.unlock()
            return
        }
        generation += 1
        let gen = generation
        runEnded = false
        lastText = ""
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.requiresOnDeviceRecognition = true
        request.taskHint = .dictation
        request.addsPunctuation = true
        self.request = request
        if nothingToFinish {
            startTask(gen: gen, request: request)
        } else {
            task = nil
            deferredStart = (gen, request)
        }
        lock.unlock()
        if nothingToFinish { onPreviousRunEnded?("") }
    }

    /// The next run's request, collecting audio until the finishing run is done.
    private var deferredStart: (gen: Int, request: SFSpeechAudioBufferRecognitionRequest)?

    /// Called with `lock` held.
    private func startTask(gen: Int, request: SFSpeechAudioBufferRecognitionRequest) {
        guard let recognizer else { return }
        task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            self?.handle(result, error, gen: gen)
        }
    }

    private var lastText = ""

    private func handle(_ result: SFSpeechRecognitionResult?, _ error: Error?, gen: Int) {
        lock.lock()
        if finishing[gen] != nil {
            if let result { finishing[gen]?.text = result.bestTranscription.formattedString }
            let done = result?.isFinal == true || result == nil
            lock.unlock()
            if done { finishRun(gen, cancel: false) }
            return
        }
        guard generation == gen else { lock.unlock(); return } // stale run
        if let result {
            lastText = result.bestTranscription.formattedString
            if result.isFinal { runEnded = true }
        } else if error != nil {
            runEnded = true
        }
        lock.unlock()
        if let result {
            onTranscript?(result.bestTranscription.formattedString, result.isFinal)
        } else if let error {
            onRunEnded?(error)
        }
    }

    /// Report a finishing run's last transcript, once.
    private func finishRun(_ gen: Int, cancel: Bool) {
        lock.lock()
        guard let run = finishing.removeValue(forKey: gen) else { lock.unlock(); return }
        if let next = deferredStart, finishing.isEmpty {
            deferredStart = nil
            if next.gen == generation { startTask(gen: next.gen, request: next.request) }
        }
        let emptyReports = finishing.isEmpty ? reportsAfterFinish : 0
        if finishing.isEmpty { reportsAfterFinish = 0 }
        lock.unlock()
        if cancel { run.task?.cancel() }
        onPreviousRunEnded?(run.text)
        for _ in 0..<emptyReports { onPreviousRunEnded?("") }
    }

    func stop() {
        lock.lock()
        generation += 1
        for run in finishing.values { run.task?.cancel() }
        finishing.removeAll()
        deferredStart = nil
        reportsAfterFinish = 0
        task?.cancel()
        task = nil
        request?.endAudio()
        request = nil
        recognizer = nil
        lock.unlock()
    }
}

// MARK: - Remote ASR engine (llama-server / Qwen3-ASR)

/// Recognition through the local llama-server on :8812. Batch, not streaming: captured buffers
/// accumulate into a WAV file; the manager's signals close a chunk (`finalizeAtPause`,
/// `restart`) and the engine also closes one when audio exceeds `maxChunkSeconds`. Each closed
/// chunk is transcribed in one POST and reported through `onTranscript(_, isFinal: true)`, so
/// the manager treats it as a finished run and rotates. Uploads run serially to keep chunks in
/// order; there are no partial results (`onVolatile` is never called).
final class RemoteASREngine: RecognitionEngine {
    var onTranscript: ((String, Bool) -> Void)?
    var onRunEnded: ((Error?) -> Void)?
    /// Never called: the batch engine reports finished text only.
    var onVolatile: ((String) -> Void)?
    let needsPeriodicRestart = false
    let tailIsVolatile = false

    static let serverURL = URL(string: "http://127.0.0.1:8812")!
    /// Hard cap on a chunk's audio: longer and it is transcribed right away.
    static let maxChunkSeconds: TimeInterval = 10

    private let lock = NSLock()
    /// The WAV being written for the current chunk (Float32 in, 16-bit PCM on disk).
    private var file: AVAudioFile?
    private var framesWritten: AVAudioFramePosition = 0
    /// Sample rate of the WAV being written (set when it is opened).
    private var sampleRate: Double = 0
    private var language = "en"
    /// Closed chunks waiting for the serial uploader, oldest first.
    private var uploadURLs: [(url: URL, seconds: Double)] = []
    private var uploading = false
    private var stopped = false
    /// Transcripts of recent chunks (oldest first), sent back as the server's `prompt` so the
    /// model disambiguates with what was said before. Keeps roughly the last 60 s.
    private var contextChunks: [(seconds: Double, text: String)] = []

    /// Previous transcript text covering ~`contextWindowSeconds`, for the next request's prompt.
    private static let contextWindowSeconds: TimeInterval = 60

    private func asrContextPrompt() -> String {
        // Callers hold `lock`.
        var total = contextChunks.reduce(0.0) { $0 + $1.seconds }
        var start = contextChunks.startIndex
        while total > Self.contextWindowSeconds, start < contextChunks.endIndex - 1 {
            total -= contextChunks[start].seconds
            start += 1
        }
        let prompt = contextChunks[start...].map(\.text).joined(separator: " ")
        return prompt.count > 2000 ? String(prompt.suffix(2000)) : prompt
    }

    func start(locale: Locale) throws {
        lock.lock()
        stopped = false
        language = String(locale.identifier.prefix(2))
        lock.unlock()
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        lock.lock()
        if stopped { lock.unlock(); return }
        let capped = sampleRate > 0 && Double(framesWritten) / sampleRate >= Self.maxChunkSeconds
        if capped { closeFile() }
        if file == nil { openFile(sampleRate: buffer.format.sampleRate) }
        do {
            try file?.write(from: buffer)   // converts to the file's 16-bit PCM
            framesWritten += AVAudioFramePosition(buffer.frameLength)
        } catch {
            Log.speech.error("ASR chunk write failed: \(error.localizedDescription, privacy: .public)")
        }
        lock.unlock()
        if capped { pumpUploads() }
    }

    /// The speaker paused: close and transcribe what was said so far.
    func finalizeAtPause() {
        flush()
    }

    /// Begin a new chunk: transcribe whatever the old one still held.
    func restart() {
        flush()
    }

    func stop() {
        lock.lock()
        stopped = true
        closeFile()
        for pending in uploadURLs { try? FileManager.default.removeItem(at: pending.url) }
        uploadURLs.removeAll()
        lock.unlock()
    }

    /// Close the current WAV and queue it for the serial uploader (no-op on an empty chunk).
    private func flush() {
        lock.lock()
        guard !stopped else { lock.unlock(); return }
        closeFile()
        let pending = !uploadURLs.isEmpty
        lock.unlock()
        if pending { pumpUploads() }
    }

    private func openFile(sampleRate rate: Double) {
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: rate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
        ]
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("macdub-asr-\(UUID().uuidString).wav")
        do {
            file = try AVAudioFile(forWriting: url, settings: settings)
            framesWritten = 0
            sampleRate = rate
            fileURL = url
        } catch {
            Log.speech.error("ASR chunk create failed: \(error.localizedDescription, privacy: .public)")
            file = nil
        }
    }

    private var fileURL: URL?

    private func closeFile() {
        // Callers hold `lock`. The URL joins the queue; the file handle is released.
        if let url = fileURL {
            let seconds = sampleRate > 0 ? Double(framesWritten) / sampleRate : 0
            uploadURLs.append((url, seconds))
        }
        file = nil
        fileURL = nil
    }

    /// One chunk in flight at a time, oldest first, so transcripts stay in speech order.
    private func pumpUploads() {
        lock.lock()
        guard !uploading, !stopped, let chunk = uploadURLs.first else { lock.unlock(); return }
        uploading = true
        uploadURLs.removeFirst()
        let lang = language
        let contextPrompt = asrContextPrompt()
        lock.unlock()

        var request = URLRequest(url: Self.serverURL.appendingPathComponent("v1/audio/transcriptions"))
        request.httpMethod = "POST"
        request.timeoutInterval = 15
        let boundary = "macdub-\(UUID().uuidString)"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.httpBody = multipartBody(boundary: boundary, wav: chunk.url, language: lang, prompt: contextPrompt)

        URLSession.shared.dataTask(with: request) { [weak self] data, response, error in
            var text: String?
            if error == nil, let data,
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                text = json["text"] as? String
            }
            if error != nil {
                Log.speech.error("ASR request failed: \(error!.localizedDescription, privacy: .public)")
            } else if text == nil {
                Log.speech.error("ASR unexpected response: HTTP \((response as? HTTPURLResponse)?.statusCode ?? 0, privacy: .public)")
            }
            try? FileManager.default.removeItem(at: chunk.url)

            if let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                self?.onTranscript?(text, true)
                self?.lock.lock()
                self?.contextChunks.append((chunk.seconds, text))
                self?.lock.unlock()
            }
            guard let self else { return }
            self.lock.lock()
            self.uploading = false
            let more = !self.uploadURLs.isEmpty && !self.stopped
            self.lock.unlock()
            if more { self.pumpUploads() }
        }.resume()
    }

    private func multipartBody(boundary: String, wav url: URL, language lang: String, prompt: String) -> Data {
        let wavData = (try? Data(contentsOf: url)) ?? Data()
        var body = Data()
        let head = "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"\(url.lastPathComponent)\"\r\nContent-Type: audio/wav\r\n\r\n".data(using: .utf8)!
        let modelPart = "--\(boundary)\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen3-asr\r\n".data(using: .utf8)!
        let languagePart = "--\(boundary)\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n\(lang)\r\n".data(using: .utf8)!
        let closing = "--\(boundary)--\r\n".data(using: .utf8)!
        body.append(head)
        body.append(wavData)
        body.append("\r\n".data(using: .utf8)!)
        body.append(modelPart)
        body.append(languagePart)
        if !prompt.isEmpty {
            body.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n\(prompt)\r\n".data(using: .utf8)!)
        }
        body.append(closing)
        return body
    }
}
