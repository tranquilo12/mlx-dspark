import Foundation
import MLXMonitorCore

/// Tracks a single `mlx-dspark` instance via shared loopback `URLSession` (`Codable` HTTP)
/// and a persistent SSE subscription to `GET /events` for zero-polling real-time TPS.
@MainActor
final class ServerClient {
    let port: Int

    private static let httpSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 1.5
        cfg.timeoutIntervalForResource = 2.0
        cfg.httpMaximumConnectionsPerHost = 6
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        return URLSession(configuration: cfg)
    }()

    private static let sseSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 60
        cfg.timeoutIntervalForResource = 60 * 60 * 24
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        return URLSession(configuration: cfg)
    }()

    private static let adminLongSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 3600
        cfg.timeoutIntervalForResource = 3600
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        return URLSession(configuration: cfg)
    }()

    private struct RoundSample {
        let timestamp: CFAbsoluteTime
        let reqId: String
        let committed: Int
        let drafted: Int
        let accepted: Int
        let ms: Double
        let roundIndex: Int
    }

    private let decoder = JSONDecoder()
    private var lastMetrics: MetricsResponse?
    private var recentRounds: [RoundSample] = []
    private var lastRoundTime: CFAbsoluteTime = 0
    private var lastLiveDispatchTime: CFAbsoluteTime = 0
    private var lastNonZeroTps: Double = 0
    private var liveAcceptLen: Double = 0
    private var prefillProgress: PrefillProgressInfo?
    private var tpsHistory: [Double] = Array(repeating: 0, count: 40)

    private var sseTask: Task<Void, Never>?
    private var sseConnectedPort: Int?

    var hasActiveSSE: Bool {
        sseTask != nil
    }

    var onLiveMetricsTick: ((Int) -> Void)?
    var onStreamDisconnected: ((Int) -> Void)?

    init(port: Int) {
        self.port = port
    }

    deinit {
        sseTask?.cancel()
    }

    func stop() {
        sseTask?.cancel()
        sseTask = nil
        sseConnectedPort = nil
    }

    // MARK: - Polling `/health` and `/metrics`

    func poll(
        discovered: DiscoveredProcess?,
        isPrimary: Bool,
        managedByApp: Bool,
        includeMetrics: Bool = true
    ) async -> ModelInstanceSnapshot {
        let logPath = isPrimary
            ? "\(NSHomeDirectory())/.local/share/inkling-mlx/server.log"
            : "\(NSHomeDirectory())/.local/share/inkling-mlx/server-\(port).log"

        var snap = ModelInstanceSnapshot(
            port: port,
            pid: discovered?.pid,
            isPrimary: isPrimary,
            managedByApp: managedByApp,
            state: discovered == nil ? .stopped : .booting,
            modelName: discovered?.modelHint ?? (isPrimary ? "Inkling-2-Mini" : "mlx-dspark"),
            mode: discovered?.modeHint,
            tpsHistory: tpsHistory,
            processFootprintBytes: discovered?.footprintBytes ?? 0,
            logPath: logPath
        )

        guard let health = await fetchDecoded("/health", as: HealthResponse.self) else {
            stopSSE()
            lastMetrics = nil
            if discovered != nil {
                snap.state = .booting
                snap.loadProgress = LoadProgressInfo(
                    stage: "init",
                    percent: 0.03,
                    detail: "Starting Python & MLX runtime…",
                    elapsedSec: nil
                )
            } else {
                snap.state = .stopped
            }
            return snap
        }

        let statusStr = health.status ?? "unknown"
        if let pidVal = health.pid { snap.pid = pidVal }
        if let m = health.model, !m.isEmpty { snap.modelName = m }
        if let t = health.target, !t.isEmpty { snap.targetRepo = t }
        if let mode = health.mode, !mode.isEmpty { snap.mode = mode }
        if let drafter = health.drafter, !drafter.isEmpty {
            snap.drafterName = drafter.components(separatedBy: "/").last ?? drafter
        }
        if let md = health.max_draft { snap.maxDraft = md.stringValue }
        if let ctx = health.max_input_tokens ?? health.context_window { snap.contextWindow = max(0, ctx) }
        if let mo = health.max_output_tokens { snap.maxOutputTokens = max(0, mo) }
        snap.slotGiB = MemoryAdmission.slotGiB(
            forRepo: health.target ?? snap.modelName,
            declaredSlotGiB: health.slot_gib
        )
        if let re = health.reasoning_effort, !re.isEmpty { snap.reasoningEffort = re }
        if let fbr = health.fallback_reason, !fbr.isEmpty { snap.fallbackReason = fbr }
        if let turbo = health.turbo {
            snap.turboFamily = turbo.family
            snap.turboKernel = turbo.kernel
            snap.turboWidth = turbo.width
            snap.frspecVocab = turbo.frspec_v
            snap.nativeExt = turbo.native_ext
            snap.nativeQsa = turbo.native_qsa
            if let fbr = turbo.fallback_reason, !fbr.isEmpty {
                snap.fallbackReason = fbr
            }
            if turbo.enabled == true {
                if let prec = turbo.precision { snap.turboPrecision = prec }
                snap.megaMoe = turbo.mega_moe ?? false
                snap.qrsg = turbo.qrsg ?? false
                snap.drafterTurbo = turbo.drafter_turbo ?? false
            }
        }
        if let speedups = health.cpu_split?.speedup, let best = speedups.values.max(), best > 1.0 {
            snap.cpuSplitSpeedup = best
        }
        if let mb = health.max_batch { snap.maxBatch = max(1, mb) }
        if let ar = health.active_requests { snap.activeRequests = max(0, ar) }
        if let qr = health.queued_requests { snap.queuedRequests = max(0, qr) }
        if let warns = health.warnings {
            snap.warnings = warns.compactMap { $0.message }
        }
        if let mg = health.memory_guard {
            snap.memoryGuardLevel = mg.level ?? "normal"
            snap.memoryGuardSheds = mg.sheds ?? 0
        }

        if statusStr == "loading" {
            stopSSE()
            let phase = health.phase ?? "loading"
            snap.state = phase == "warming_up" ? .warmingUp : .loading
            if let prog = health.progress {
                let stage = prog.stage ?? phase
                let pct = prog.percent ?? (phase == "warming_up" ? 0.91 : 0.20)
                let detail = prog.detail ?? "Loading model…"
                snap.loadProgress = LoadProgressInfo(stage: stage, percent: pct, detail: detail, elapsedSec: prog.elapsed_s)
            } else {
                snap.loadProgress = LoadProgressInfo(
                    stage: phase,
                    percent: phase == "warming_up" ? 0.91 : 0.25,
                    detail: phase == "warming_up" ? "Warming Metal kernels…" : "Loading model weights…",
                    elapsedSec: nil
                )
            }
            if let dl = health.download, let total = dl.bytes_total, total > 0 {
                snap.downloadProgress = DownloadProgressInfo(
                    repo: dl.repo ?? snap.modelName,
                    bytesDone: dl.bytes_done ?? 0,
                    bytesTotal: total
                )
            }
            return snap
        }

        if statusStr == "no_model" {
            stopSSE()
            lastMetrics = nil
            if let err = health.error, !err.isEmpty {
                snap.state = .error(err)
            } else {
                snap.state = .noModel
            }
            return snap
        }

        // Ready! Ensure SSE is running and reuse cached metrics unless refresh requested
        ensureSSE()

        if includeMetrics, let fetched = await fetchDecoded("/metrics", as: MetricsResponse.self) {
            lastMetrics = fetched
        }
        if let metrics = lastMetrics {
            if let v = metrics.mean_decode_tokens_per_sec { snap.meanDecodeTps = v }
            if let v = metrics.mean_accept_len { snap.meanAcceptLen = v }
            if let v = metrics.requests { snap.totalRequests = max(0, v) }
            if let v = metrics.prompt_tokens { snap.promptTokens = max(0, v) }
            if let v = metrics.completion_tokens { snap.completionTokens = max(0, v) }
            if let rounds = metrics.rounds {
                snap.totalRounds = rounds.rounds ?? 0
                snap.draftAcceptance = rounds.draft_acceptance ?? 0
            }
            if let ar = metrics.active_requests { snap.activeRequests = max(snap.activeRequests, ar) }
            if let qr = metrics.queued_requests { snap.queuedRequests = max(snap.queuedRequests, qr) }
            if let mb = metrics.max_batch { snap.maxBatch = max(1, mb) }
            if let mem = metrics.memory, mem.available == true {
                snap.mlxActiveBytes = mem.active_bytes ?? 0
                snap.mlxPeakBytes = mem.peak_bytes ?? 0
                snap.mlxCacheBytes = mem.cache_bytes ?? 0
            }
            if let pc = metrics.prefix_cache {
                snap.prefixCachedTokens = pc.cached_tokens ?? 0
                snap.prefixCacheHits = pc.hits ?? 0
                snap.prefixReusedTokens = pc.reused_tokens ?? 0
            }
            if let mg = metrics.memory_guard {
                snap.memoryGuardLevel = mg.level ?? snap.memoryGuardLevel
                snap.memoryGuardSheds = mg.sheds ?? snap.memoryGuardSheds
            }
        }

        applyLiveState(to: &snap, recordHistory: true)
        return snap
    }

    /// Applies SSE-computed live TPS & prefill state purely in-memory (zero HTTP, zero syscalls).
    func applyLiveState(to snap: inout ModelInstanceSnapshot, recordHistory: Bool = true) {
        let live = computeLiveMetrics()
        snap.liveTps = live.tps
        snap.lastTps = lastNonZeroTps
        snap.liveAcceptedProposals = live.acceptedProposals
        snap.liveEmittedPerRound = live.emittedPerRound > 0 ? live.emittedPerRound : snap.meanAcceptLen
        snap.liveAcceptLen = snap.liveEmittedPerRound
        snap.activeStreamIds = live.activeStreams
        snap.prefillProgress = prefillProgress

        if let pf = prefillProgress, pf.totalTokens > 0 {
            snap.state = .prefilling
        } else if live.tps > 0.1 {
            snap.state = .generating
        } else if snap.activeRequests > 0 {
            snap.state = .prefilling
        } else {
            snap.state = .ready
        }

        if recordHistory {
            tpsHistory.append(snap.liveTps)
            if tpsHistory.count > 40 {
                tpsHistory.removeFirst(tpsHistory.count - 40)
            }
            snap.tpsHistory = tpsHistory
        }
    }

    // MARK: - Admin & Router Actions

    func unloadModel() async -> Bool {
        guard let data = await postJSONData("/admin/unload", body: [:]) else { return false }
        let resp = try? decoder.decode(AdminUnloadResponse.self, from: data)
        return resp?.ready == false
    }

    func reloadModel(_ modelRepo: String, mode: String? = nil) async -> (ok: Bool, error: String?) {
        var body: [String: Any] = ["model": modelRepo]
        if let mode { body["mode"] = mode }
        guard let url = URL(string: "http://127.0.0.1:\(port)/admin/load"),
              let payload = try? JSONSerialization.data(withJSONObject: body) else {
            return (false, "Invalid model request")
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.httpBody = payload
        req.timeoutInterval = 3600
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        do {
            let (data, response) = try await Self.adminLongSession.data(for: req)
            if let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) {
                return (true, nil)
            }
            let raw = String(data: data, encoding: .utf8) ?? "Load failed"
            return (false, String(raw.prefix(120)))
        } catch {
            return (false, error.localizedDescription)
        }
    }

    func cancelModelLoad() async -> Bool {
        await postJSONData("/admin/load/cancel", body: ["cleanup": false], timeout: 5.0) != nil
    }

    func fetchModelCatalog() async -> AdminModelsResponse? {
        await fetchDecoded("/admin/models", as: AdminModelsResponse.self)
    }

    func runLiveVerification(modelName: String, turboLabel: String?) async -> AdminVerifyResult {
        guard let url = URL(string: "http://127.0.0.1:\(port)/v1/chat/completions") else {
            return AdminVerifyResult(ok: false, summary: "Invalid verify URL")
        }
        let body: [String: Any] = [
            "model": modelName,
            "messages": [
                ["role": "user", "content": "Count from 1 to 10 separated by commas, with no extra text."]
            ],
            "max_tokens": 36,
            "temperature": 0.0,
            "stream": true,
            "stream_options": ["include_usage": true],
        ]
        guard let payload = try? JSONSerialization.data(withJSONObject: body) else {
            return AdminVerifyResult(ok: false, summary: "Failed to encode verify request")
        }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.httpBody = payload
        req.timeoutInterval = 30
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")

        let t0 = CFAbsoluteTimeGetCurrent()
        var firstTok: CFAbsoluteTime? = nil
        var chunkCount = 0
        var completionTokens: Int? = nil
        var gotText = false

        do {
            let (bytes, response) = try await Self.sseSession.bytes(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                let code = (response as? HTTPURLResponse)?.statusCode ?? 0
                return AdminVerifyResult(ok: false, summary: "Verify failed (HTTP \(code))")
            }
            for try await line in bytes.lines {
                let s = line.trimmingCharacters(in: .whitespaces)
                guard s.hasPrefix("data:") else { continue }
                let jsonStr = String(s.dropFirst(5)).trimmingCharacters(in: .whitespaces)
                if jsonStr == "[DONE]" { break }
                guard let data = jsonStr.data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
                if let usage = obj["usage"] as? [String: Any],
                   let ct = usage["completion_tokens"] as? Int {
                    completionTokens = ct
                }
                if let choices = obj["choices"] as? [[String: Any]],
                   let delta = choices.first?["delta"] as? [String: Any] {
                    let text = (delta["content"] as? String)
                        ?? (delta["reasoning_content"] as? String)
                        ?? (delta["reasoning"] as? String)
                        ?? ""
                    if !text.isEmpty {
                        if firstTok == nil { firstTok = CFAbsoluteTimeGetCurrent() }
                        gotText = true
                        chunkCount += 1
                    }
                }
            }
        } catch {
            return AdminVerifyResult(ok: false, summary: "Verify failed: \(error.localizedDescription)")
        }

        guard gotText else {
            return AdminVerifyResult(ok: false, summary: "Verify failed: empty response")
        }
        let tEnd = CFAbsoluteTimeGetCurrent()
        let ttftMs = ((firstTok ?? tEnd) - t0) * 1000.0
        let tokens = (completionTokens ?? 0) > 0 ? (completionTokens ?? chunkCount) : max(1, chunkCount)
        let decodeDur = max(0.001, tEnd - (firstTok ?? t0))
        var tps = tokens > 1 ? Double(tokens - 1) / decodeDur : Double(tokens) / max(0.001, tEnd - t0)
        if let m = await fetchDecoded("/metrics", as: MetricsResponse.self),
           let srvTps = m.mean_decode_tokens_per_sec, srvTps > 0.5 {
            tps = srvTps
        }
        let tag = turboLabel.map { " · \($0)" } ?? ""
        let summary = String(format: "Verified · %.1f t/s · %.0f ms%@", tps, ttftMs, tag)
        return AdminVerifyResult(ok: true, summary: summary, decodeTps: tps, ttftMs: ttftMs, tokens: tokens)
    }

    static func fetchRouterFanStatus() async -> (status: String, detail: String, readySlots: Int?) {
        guard let url = URL(string: "http://127.0.0.1:18128/health") else {
            return ("Router status unavailable", "", nil)
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 1.5
        do {
            let (data, response) = try await httpSession.data(for: request)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                return ("Router status unavailable", "", nil)
            }
            let decoded = try JSONDecoder().decode(RouterHealthResponse.self, from: data)
            let cooling = decoded.fan_control
            let detail = cooling.rpm.map { $0.map(String.init).joined(separator: " / ") + " RPM" }
                ?? cooling.detail ?? ""
            return (cooling.label, detail, decoded.ready_backends)
        } catch {
            return ("Router status unavailable", "", nil)
        }
    }

    // MARK: - SSE `/events`

    private func ensureSSE() {
        if sseTask != nil && sseConnectedPort == port { return }
        sseTask?.cancel()
        sseConnectedPort = port
        let targetPort = port
        sseTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let wasConnected = await self.runSSELoop(port: targetPort)
                if Task.isCancelled { return }
                if wasConnected {
                    self.onStreamDisconnected?(targetPort)
                }
                try? await Task.sleep(nanoseconds: 1_500_000_000)
            }
        }
    }

    private func stopSSE() {
        sseTask?.cancel()
        sseTask = nil
        sseConnectedPort = nil
        recentRounds.removeAll()
        prefillProgress = nil
    }

    private func runSSELoop(port: Int) async -> Bool {
        guard let url = URL(string: "http://127.0.0.1:\(port)/events") else { return false }
        var req = URLRequest(url: url)
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        req.timeoutInterval = 60

        var wasConnected = false
        do {
            let (bytes, response) = try await Self.sseSession.bytes(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { return false }
            wasConnected = true

            var currentEvent = "round"
            // Server replays up to 32 historical rounds followed by one `stats` event on connect.
            // Ignore replayed rounds for live TPS until the initial `stats` sentinel arrives.
            var replayDone = false

            for try await line in bytes.lines {
                if Task.isCancelled { return wasConnected }
                if line.isEmpty || line.hasPrefix(":") { continue }
                if line.hasPrefix("event:") {
                    currentEvent = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
                    continue
                }
                if line.hasPrefix("data:") {
                    let payloadStr = String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces)
                    if currentEvent == "stats" {
                        replayDone = true
                        continue
                    }
                    guard let data = payloadStr.data(using: .utf8),
                          let ev = try? decoder.decode(SseEventData.self, from: data) else {
                        continue
                    }
                    if let evType = ev.type {
                        handlePublishedEvent(type: evType, ev: ev)
                    } else if currentEvent == "round" {
                        handleRoundEvent(ev: ev, isLive: replayDone)
                    }
                }
            }
        } catch {
            // Reconnect cleanly on next iteration if server is still ready
        }
        return wasConnected
    }

    private func handlePublishedEvent(type: String, ev: SseEventData) {
        if type == "prefill" {
            let done = ev.done ?? ev.processed ?? 0
            let total = ev.total ?? ev.prompt_tokens ?? 0
            if total > 0 && done < total {
                prefillProgress = PrefillProgressInfo(doneTokens: done, totalTokens: total)
            } else {
                prefillProgress = nil
            }
            emitThrottledLiveTick()
        }
    }

    private func handleRoundEvent(ev: SseEventData, isLive: Bool) {
        let committed = ev.committed ?? 0
        let drafted = ev.drafted ?? 0
        let accepted = ev.accepted ?? 0
        let ms = ev.ms ?? 0
        let roundIdx = ev.i ?? 0
        let reqId = ev.req ?? "default"

        if !isLive {
            // Seed last known speed from replay without triggering active state
            if roundIdx > 0 && ms > 0 && committed > 0 {
                lastNonZeroTps = Double(committed) / (ms / 1000.0)
            }
            return
        }

        // First decode round clears prefill bar
        prefillProgress = nil
        let now = CFAbsoluteTimeGetCurrent()
        lastRoundTime = now
        recentRounds.append(RoundSample(
            timestamp: now,
            reqId: reqId,
            committed: committed,
            drafted: drafted,
            accepted: accepted,
            ms: ms,
            roundIndex: roundIdx
        ))
        pruneRounds(now: now)
        emitThrottledLiveTick()
    }

    private func emitThrottledLiveTick() {
        let now = CFAbsoluteTimeGetCurrent()
        if now - lastLiveDispatchTime >= 0.25 {
            lastLiveDispatchTime = now
            onLiveMetricsTick?(port)
        }
    }

    private func pruneRounds(now: CFAbsoluteTime) {
        let cutoff = now - 2.0
        if recentRounds.count > 128 {
            recentRounds.removeFirst(recentRounds.count - 128)
        }
        recentRounds.removeAll { $0.timestamp < cutoff }
    }

    private func computeLiveMetrics() -> (tps: Double, acceptedProposals: Double, emittedPerRound: Double, activeStreams: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        pruneRounds(now: now)
        guard !recentRounds.isEmpty, (now - lastRoundTime) <= 2.2 else {
            return (0, 0, 0, 0)
        }

        let decodeRounds = recentRounds.filter { $0.roundIndex > 0 && $0.ms > 0 }
        let usable = decodeRounds.isEmpty ? recentRounds.filter { $0.ms > 0 } : decodeRounds
        let totalCommitted = usable.reduce(0) { $0 + $1.committed }
        let totalAccepted = usable.reduce(0) { $0 + $1.accepted }
        let totalMs = usable.reduce(0.0) { $0 + $1.ms }
        let tps = totalMs > 0 ? (Double(totalCommitted) / (totalMs / 1000.0)) : 0

        let acceptedAvg = usable.isEmpty ? 0 : (Double(totalAccepted) / Double(usable.count))
        let emittedAvg = usable.isEmpty ? 0 : (Double(totalCommitted) / Double(usable.count))
        let streams = Set(recentRounds.map { $0.reqId }).count

        if tps > 0.5 {
            lastNonZeroTps = tps
        }
        return (tps, acceptedAvg, emittedAvg, streams)
    }

    // MARK: - Shared HTTP Helpers

    private func fetchDecoded<T: Decodable>(_ path: String, as type: T.Type) async -> T? {
        guard let url = URL(string: "http://127.0.0.1:\(port)\(path)") else { return nil }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.2
        do {
            let (data, response) = try await Self.httpSession.data(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { return nil }
            return try decoder.decode(T.self, from: data)
        } catch {
            return nil
        }
    }

    private func postJSONData(_ path: String, body: [String: Any], timeout: TimeInterval = 5.0) async -> Data? {
        guard let url = URL(string: "http://127.0.0.1:\(port)\(path)"),
              let payload = try? JSONSerialization.data(withJSONObject: body) else { return nil }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.httpBody = payload
        req.timeoutInterval = timeout
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        do {
            let (data, response) = try await Self.httpSession.data(for: req)
            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else { return nil }
            return data
        } catch {
            return nil
        }
    }
}
