import MacDubCore
import Foundation
import AVFAudio

/// Stage 3 of the pipeline: speaks translated segments.
///
/// Apple path: `AVSpeechSynthesizer` already serializes utterances, so sentences never overlap.
/// What we add is backlog management: when the dub falls behind the video, utterances are spoken
/// faster (up to `catchUpBoost`), and beyond `maxBacklog` the oldest queued sentences are skipped.
///
/// MLX path: the local Qwen3-TTS server (mlx-audio on :8642) synthesizes one sentence per HTTP
/// request; a serial job queue keeps sentence order. No word-level timing from the server, so
/// karaoke highlighting and the catch-up rate boost do not apply on this path.
final class VoiceSynthesisManager: NSObject {
    /// "apple" (AVSpeechSynthesizer) or "mlx" (local Qwen3-TTS server).
    var engine = "apple" {
        didSet { if engine == "mlx" { resolveMLXModel() } }
    }
    /// Voice identifier (`AVSpeechSynthesisVoice.identifier`). Falls back to `language`.
    var voiceIdentifier: String?
    /// BCP-47 language used when `voiceIdentifier` is nil or invalid.
    var language = "es-ES"
    /// Base speech rate, `AVSpeechUtteranceMinimumSpeechRate`…`AVSpeechUtteranceMaximumSpeechRate`.
    var rate: Float = AVSpeechUtteranceDefaultSpeechRate
    var volume: Float = 1
    /// Maximum queued utterances before the oldest are dropped. 0 disables dropping.
    var maxBacklog = 5
    /// Extra rate per queued utterance while catching up (0.15 = 15 % faster per pending sentence),
    /// capped at `maxCatchUpFactor` × base rate so it stays intelligible.
    var catchUpBoost: Float = 0.10
    var maxCatchUpFactor: Float = 1.4

    /// Number of utterances queued or speaking. Called on the main thread.
    var onBacklogChanged: ((Int) -> Void)?
    /// Text currently being spoken (nil when idle). Called on the main thread.
    var onSpeaking: ((String?) -> Void)?
    /// The segment whose utterance just started playing. Called on the main thread.
    var onSegmentStarted: ((UUID) -> Void)?
    /// The last utterance/chunk of a segment left the queue (whole sentence spoken or skipped).
    /// Called on the main thread. Pipeline trace ⑤.
    var onSegmentFinished: ((UUID) -> Void)?
    /// The word (character range of the spoken text) about to be pronounced, per segment.
    /// `nil` range when the utterance ends. Called on the main thread.
    var onWordRange: ((UUID, NSRange?) -> Void)?

    private let synthesizer = AVSpeechSynthesizer()
    private var queued: [AVSpeechUtterance] = []
    private var segmentIDs: [ObjectIdentifier: UUID] = [:]

    // MARK: MLX (local Qwen3-TTS server)

    static let mlxServerURL = URL(string: "http://127.0.0.1:8642")!
    /// Qwen3-TTS CustomVoice preset used for every sentence (the streaming path validates the
    /// name against the model's speaker list).
    static let mlxVoice = "serena"
    /// One sentence waiting for (or being) synthesized/played on the MLX path.
    private struct MLXJob {
        let text: String
        let segmentID: UUID?
    }
    private var mlxQueue: [MLXJob] = []
    /// The serial worker is busy (synthesizing or playing); the head job left `mlxQueue`.
    private var mlxPlaying = false
    /// Segment of the MLX job currently synthesizing/playing.
    private var mlxCurrentID: UUID?
    private var mlxPlayer: AVAudioPlayer?
    /// Model id from the server's /v1/models (the full local path it was started with).
    private var mlxModelID: String?

    override init() {
        super.init()
        synthesizer.delegate = self
    }

    // MARK: Voices

    static func voices(forLanguageCode code: String) -> [AVSpeechSynthesisVoice] {
        let prefix = code.lowercased()
        // Best first: the person's own Personal Voice, then premium > enhanced > compact; within a
        // tier, Apple's regular voices (Mónica, Paulina…) before the Eloquence novelty voices
        // (Eddy, Flo, Grandma…).
        func isNovelty(_ v: AVSpeechSynthesisVoice) -> Bool { v.identifier.contains(".eloquence.") }
        return AVSpeechSynthesisVoice.speechVoices()
            .filter { $0.language.lowercased().hasPrefix(prefix) }
            .sorted {
                if isPersonal($0) != isPersonal($1) { return isPersonal($0) }
                if $0.quality != $1.quality { return $0.quality.rawValue > $1.quality.rawValue }
                if isNovelty($0) != isNovelty($1) { return !isNovelty($0) }
                if $0.language != $1.language { return $0.language < $1.language }
                return $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending
            }
    }

    /// A Personal Voice the person recorded (Accessibility › Personal Voice). macOS lists it
    /// only once the app was allowed to use it (`requestPersonalVoiceAuthorization`).
    static func isPersonal(_ v: AVSpeechSynthesisVoice) -> Bool {
        v.voiceTraits.contains(.isPersonalVoice)
    }

    static var personalVoiceStatus: AVSpeechSynthesizer.PersonalVoiceAuthorizationStatus {
        AVSpeechSynthesizer.personalVoiceAuthorizationStatus
    }

    /// Asks macOS to let MacDub use the person's Personal Voice (a system prompt the first time).
    static func requestPersonalVoice() async -> AVSpeechSynthesizer.PersonalVoiceAuthorizationStatus {
        await withCheckedContinuation { cont in
            AVSpeechSynthesizer.requestPersonalVoiceAuthorization { cont.resume(returning: $0) }
        }
    }

    static func qualityLabel(_ q: AVSpeechSynthesisVoiceQuality) -> String {
        switch q {
        case .premium: return "Premium"
        case .enhanced: return "Enhanced"
        default: return "Compact"
        }
    }

    /// Coloured dot for menus (emoji survive NSMenu titles; SwiftUI colours don't):
    /// 👤 Personal Voice · 🟢 premium · 🟡 enhanced · ⚪ compact · ⚫ novelty (Eloquence).
    static func qualityDot(_ v: AVSpeechSynthesisVoice) -> String {
        if isPersonal(v) { return "👤" }
        if v.identifier.contains(".eloquence.") { return "⚫" }
        switch v.quality {
        case .premium: return "🟢"
        case .enhanced: return "🟡"
        default: return "⚪"
        }
    }

    /// "🟡 Paulina (mejorada) — es-MX". The dot is the quality; macOS already names Enhanced and
    /// Premium voices in the user's language, so an English "· Enhanced" only repeated it (and
    /// was what got truncated in narrow pickers). `qualityLabel` stays for the MCP status.
    static func menuTitle(for v: AVSpeechSynthesisVoice) -> String {
        "\(qualityDot(v)) \(v.name) — \(v.language)"
    }

    // MARK: Speaking

    var backlog: Int { queued.count + mlxQueue.count + (mlxPlaying ? 1 : 0) }

    /// Speech rate for a new utterance given how many are already queued (see `SpeechRate.catchUp`).
    static func catchUpRate(base: Float, backlog: Int, boost: Float, maxFactor: Float) -> Float {
        SpeechRate.catchUp(base: base, backlog: backlog, boost: boost, maxFactor: maxFactor,
                           maximum: AVSpeechUtteranceMaximumSpeechRate)
    }

    func speak(_ text: String, segmentID: UUID? = nil) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        if engine == "mlx" {
            enqueueMLX(trimmed, segmentID: segmentID)
            return
        }

        if maxBacklog > 0, queued.count >= maxBacklog {
            // Too far behind: drop everything not yet started, keep only the most recent.
            Log.voice.notice("Backlog \(self.queued.count) ≥ \(self.maxBacklog); skipping queued sentences")
            skipBacklog()
        }

        let utterance = AVSpeechUtterance(string: trimmed)
        utterance.voice = resolvedVoice()
        utterance.volume = volume
        utterance.postUtteranceDelay = 0.05
        utterance.rate = Self.catchUpRate(base: rate, backlog: queued.count, boost: catchUpBoost, maxFactor: maxCatchUpFactor)

        if let segmentID { segmentIDs[ObjectIdentifier(utterance)] = segmentID }
        queued.append(utterance)
        notifyBacklog()
        synthesizer.speak(utterance)
    }

    /// Cancel queued utterances but let the current one finish.
    func skipBacklog() {
        if !mlxQueue.isEmpty {
            // Too far behind: drop everything not yet playing, keep the one speaking.
            Log.voice.notice("Skipping \(self.mlxQueue.count) queued Qwen3-TTS sentences")
            mlxQueue.removeAll()
            notifyBacklog()
        }
        guard queued.count > 1 else { return }
        let current = synthesizer.isSpeaking ? queued.first : nil
        synthesizer.stopSpeaking(at: .word)
        queued.removeAll()
        if let current { queued.append(current) }
        notifyBacklog()
    }

    /// Holds the current utterance (History playback paused). `resume()` continues it.
    func pause() {
        guard synthesizer.isSpeaking, !synthesizer.isPaused else { return }
        synthesizer.pauseSpeaking(at: .word)
    }

    func resume() {
        guard synthesizer.isPaused else { return }
        synthesizer.continueSpeaking()
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
        queued.removeAll()
        mlxQueue.removeAll()
        mlxPlayer?.stop()
        mlxPlayer = nil
        mlxPlaying = false
        notifyBacklog()
        DispatchQueue.main.async { self.onSpeaking?(nil) }
    }

    private func resolvedVoice() -> AVSpeechSynthesisVoice? {
        if let id = voiceIdentifier, let v = AVSpeechSynthesisVoice(identifier: id) { return v }
        return AVSpeechSynthesisVoice(language: language)
            ?? Self.voices(forLanguageCode: String(language.prefix(2))).first
    }

    private func notifyBacklog() {
        let n = backlog
        DispatchQueue.main.async { self.onBacklogChanged?(n) }
    }

    // MARK: MLX speaking

    /// Asks the server for its model id once, so the app works with whatever path it was
    /// started with (no hardcoded model path).
    private func resolveMLXModel() {
        guard mlxModelID == nil else { return }
        URLSession.shared.dataTask(with: Self.mlxServerURL.appendingPathComponent("v1/models")) { [weak self] data, _, error in
            guard let data, error == nil,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let id = ((json["data"] as? [[String: Any]])?.first)?["id"] as? String else {
                Log.voice.error("Qwen3-TTS server not answering on :8642 (\(error?.localizedDescription ?? "no model", privacy: .public))")
                return
            }
            DispatchQueue.main.async {
                self?.mlxModelID = id
                Log.voice.info("Qwen3-TTS model: \(id, privacy: .public)")
            }
        }.resume()
    }

    private func enqueueMLX(_ text: String, segmentID: UUID?) {
        if maxBacklog > 0, backlog >= maxBacklog {
            Log.voice.notice("MLX backlog \(self.backlog) ≥ \(self.maxBacklog); skipping queued sentences")
            mlxQueue.removeAll()
        }
        mlxQueue.append(MLXJob(text: text, segmentID: segmentID))
        notifyBacklog()
        pumpMLX()
    }

    /// Serial worker: one sentence synthesizing or playing at a time, in order.
    private func pumpMLX() {
        guard !mlxPlaying, !mlxQueue.isEmpty else { return }
        guard let model = mlxModelID else {
            Log.voice.error("Qwen3-TTS model id not resolved yet; sentence lost")
            mlxQueue.removeAll()
            notifyBacklog()
            return
        }
        let job = mlxQueue.removeFirst()
        mlxPlaying = true
        mlxCurrentID = job.segmentID
        notifyBacklog()

        var request = URLRequest(url: Self.mlxServerURL.appendingPathComponent("v1/audio/speech"))
        request.httpMethod = "POST"
        request.timeoutInterval = 30
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: [
            "model": model, "input": job.text,
            "voice": Self.mlxVoice, "response_format": "wav",
        ])
        URLSession.shared.dataTask(with: request) { [weak self] data, response, error in
            DispatchQueue.main.async {
                guard let self else { return }
                guard error == nil, let data = data, !data.isEmpty,
                      (response as? HTTPURLResponse)?.statusCode == 200 else {
                    let reason = error?.localizedDescription ?? "HTTP \((response as? HTTPURLResponse)?.statusCode ?? 0)"
                    Log.voice.error("Qwen3-TTS failed: \(reason, privacy: .public)")
                    self.mlxDidFinish()
                    return
                }
                self.playMLX(data, job: job)
            }
        }.resume()
    }

    private func playMLX(_ data: Data, job: MLXJob) {
        do {
            let player = try AVAudioPlayer(data: data)  // RIFF header identifies the WAV
            player.volume = volume
            player.delegate = self
            mlxPlayer = player
            onSpeaking?(job.text)
            if let id = job.segmentID { onSegmentStarted?(id) }
            player.play()
        } catch {
            Log.voice.error("Qwen3-TTS audio failed: \(error.localizedDescription, privacy: .public)")
            mlxDidFinish()
        }
    }

    private func mlxDidFinish() {
        let finishedID = mlxCurrentID
        mlxPlayer?.stop()
        mlxPlayer = nil
        mlxPlaying = false
        mlxCurrentID = nil
        if let finishedID, !mlxQueue.contains(where: { $0.segmentID == finishedID }) {
            DispatchQueue.main.async { self.onSegmentFinished?(finishedID) }
        }
        if mlxQueue.isEmpty {
            onSpeaking?(nil)
        } else {
            pumpMLX()
        }
        notifyBacklog()
    }
}

extension VoiceSynthesisManager: AVAudioPlayerDelegate {
    func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        DispatchQueue.main.async {
            if player === self.mlxPlayer { self.mlxDidFinish() }
        }
    }
}

extension VoiceSynthesisManager: AVSpeechSynthesizerDelegate {
    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        let text = utterance.speechString
        let id = segmentIDs[ObjectIdentifier(utterance)]
        DispatchQueue.main.async {
            self.onSpeaking?(text)
            if let id { self.onSegmentStarted?(id) }
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, willSpeakRangeOfSpeechString characterRange: NSRange,
                           utterance: AVSpeechUtterance) {
        guard let id = segmentIDs[ObjectIdentifier(utterance)] else { return }
        DispatchQueue.main.async { self.onWordRange?(id, characterRange) }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        if let id = segmentIDs[ObjectIdentifier(utterance)] {
            DispatchQueue.main.async { self.onWordRange?(id, nil) }
        }
        dequeue(utterance)
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        dequeue(utterance)
    }

    private func dequeue(_ utterance: AVSpeechUtterance) {
        let doneID = segmentIDs[ObjectIdentifier(utterance)]
        queued.removeAll { $0 === utterance }
        segmentIDs[ObjectIdentifier(utterance)] = nil
        if let doneID, !queued.contains(where: { segmentIDs[ObjectIdentifier($0)] == doneID }) {
            DispatchQueue.main.async { self.onSegmentFinished?(doneID) }
        }
        notifyBacklog()
        if queued.isEmpty {
            DispatchQueue.main.async { self.onSpeaking?(nil) }
        }
    }
}
