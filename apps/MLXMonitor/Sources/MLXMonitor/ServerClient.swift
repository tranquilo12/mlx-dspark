import Foundation

/// Tracks a single `mlx-dspark` instance via HTTP (`/health`, `/metrics`, `/admin/*`)
/// and a persistent SSE subscription to `GET /events` for zero-polling real-time TPS.
@MainActor
final class ServerClient {
    let port: Int
    private let session: URLSession
    private let sseSession: URLSession

    private struct RoundSample {
        let timestamp: CFAbsoluteTime
        let reqId: String
        let committed: Int
        let drafted: Int
        let accepted: Int
        let ms: Double
        let roundIndex: Int
    }

    private var recentRounds: [RoundSample] = []
    private var lastRoundTime: CFAbsoluteTime = 0
    private var lastNonZeroTps: Double = 0
    private var liveAcceptLen: Double = 0
    private var prefillProgress: PrefillProgressInfo?
    private var tpsHistory: [Double] = Array(repeating: 0, count: 40)

    private var sseTask: Task<Void, Never>?
    private var sseConnectedPort: Int?

    var onLiveEvent: (() -> Void)?

    init(port: Int) {
        self.port = port

        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 1.5
        cfg.timeoutIntervalForResource = 2.0
        cfg.httpMaximumConnectionsPerHost = 4
        self.session = URLSession(configuration: cfg)

        let sseCfg = URLSessionConfiguration.ephemeral
        sseCfg.timeoutIntervalForRequest = 60
        sseCfg.timeoutIntervalForResource = 60 * 60 * 24
        self.sseSession = URLSession(configuration: sseCfg)
    }

    deinit {
        sseTask?.cancel()
        session.invalidateAndCancel()
        sseSession.invalidateAndCancel()
    }

    func stop() {
        sseTask?.cancel()
        sseTask = nil
        sseConnectedPort = nil
    }

    // MARK: - Polling `/health` and `/metrics`

    func poll(discovered: DiscoveredProcess?, isPrimary: Bool, managedByApp: Bool) async -> ModelInstanceSnapshot {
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
            drafterName: nil,
            turboPrecision: nil,
            maxDraft: nil,
            contextWindow: 0,
            reasoningEffort: nil,
            megaMoe: false,
            qrsg: false,
            drafterTurbo: false,
            cpuSplitSpeedup: nil,
            loadProgress: nil,
            downloadProgress: nil,
            prefillProgress: nil,
            liveTps: 0,
            lastTps: lastNonZeroTps,
            meanDecodeTps: 0,
            meanAcceptLen: 0,
            liveAcceptLen: liveAcceptLen,
            draftAcceptance: 0,
            totalRequests: 0,
            totalRounds: 0,
            promptTokens: 0,
            completionTokens: 0,
            tpsHistory: tpsHistory,
            activeRequests: 0,
            queuedRequests: 0,
            maxBatch: 1,
            activeStreamIds: 0,
            mlxActiveBytes: 0,
            mlxPeakBytes: 0,
            mlxCacheBytes: 0,
            processFootprintBytes: discovered?.footprintBytes ?? 0,
            prefixCachedTokens: 0,
            prefixCacheHits: 0,
            prefixReusedTokens: 0,
            memoryGuardLevel: "normal",
            memoryGuardSheds: 0,
            warnings: [],
            logPath: logPath
        )

        guard let health = await fetchJSON("/health") else {
            stopSSE()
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

        let statusStr = (health["status"] as? String) ?? "unknown"
        if let pidNum = health["pid"] as? NSNumber {
            snap.pid = pidNum.int32Value
        }
        if let m = health["model"] as? String, !m.isEmpty {
            snap.modelName = m
        }
        if let mode = health["mode"] as? String, !mode.isEmpty {
            snap.mode = mode
        }
        if let drafter = health["drafter"] as? String, !drafter.isEmpty {
            snap.drafterName = drafter.components(separatedBy: "/").last ?? drafter
        }
        if let md = health["max_draft"] as? String {
            snap.maxDraft = md
        } else if let mdNum = health["max_draft"] as? NSNumber {
            snap.maxDraft = mdNum.stringValue
        }
        if let ctx = health["context_window"] as? NSNumber {
            snap.contextWindow = max(0, ctx.intValue)
        }
        if let re = health["reasoning_effort"] as? String, !re.isEmpty {
            snap.reasoningEffort = re
        }
        if let turbo = health["turbo"] as? [String: Any],
           (turbo["enabled"] as? Bool) == true {
            if let prec = turbo["precision"] as? String {
                snap.turboPrecision = prec
            }
            snap.megaMoe = (turbo["mega_moe"] as? Bool) ?? false
            snap.qrsg = (turbo["qrsg"] as? Bool) ?? false
            snap.drafterTurbo = (turbo["drafter_turbo"] as? Bool) ?? false
        }
        if let cpuSplit = health["cpu_split"] as? [String: Any],
           let speedups = cpuSplit["speedup"] as? [String: Any] {
            let best = speedups.values.compactMap { ($0 as? NSNumber)?.doubleValue }.max()
            if let best, best > 1.0 {
                snap.cpuSplitSpeedup = best
            }
        }
        if let mb = health["max_batch"] as? NSNumber {
            snap.maxBatch = max(1, mb.intValue)
        }
        if let ar = health["active_requests"] as? NSNumber {
            snap.activeRequests = max(0, ar.intValue)
        }
        if let qr = health["queued_requests"] as? NSNumber {
            snap.queuedRequests = max(0, qr.intValue)
        }
        if let warns = health["warnings"] as? [[String: Any]] {
            snap.warnings = warns.compactMap { $0["message"] as? String }
        }
        if let mg = health["memory_guard"] as? [String: Any] {
            snap.memoryGuardLevel = (mg["level"] as? String) ?? "normal"
            snap.memoryGuardSheds = (mg["sheds"] as? NSNumber)?.intValue ?? 0
        }

        if statusStr == "loading" {
            stopSSE()
            let phase = (health["phase"] as? String) ?? "loading"
            snap.state = phase == "warming_up" ? .warmingUp : .loading
            if let prog = health["progress"] as? [String: Any] {
                let stage = (prog["stage"] as? String) ?? phase
                let pct = (prog["percent"] as? NSNumber)?.doubleValue ?? (phase == "warming_up" ? 0.91 : 0.20)
                let detail = (prog["detail"] as? String) ?? "Loading model…"
                let elapsed = (prog["elapsed_s"] as? NSNumber)?.doubleValue
                snap.loadProgress = LoadProgressInfo(stage: stage, percent: pct, detail: detail, elapsedSec: elapsed)
            } else {
                snap.loadProgress = LoadProgressInfo(
                    stage: phase,
                    percent: phase == "warming_up" ? 0.91 : 0.25,
                    detail: phase == "warming_up" ? "Warming Metal kernels…" : "Loading model weights…",
                    elapsedSec: nil
                )
            }
            if let dl = health["download"] as? [String: Any],
               let total = (dl["bytes_total"] as? NSNumber)?.uint64Value, total > 0 {
                let done = (dl["bytes_done"] as? NSNumber)?.uint64Value ?? 0
                let repo = (dl["repo"] as? String) ?? snap.modelName
                snap.downloadProgress = DownloadProgressInfo(repo: repo, bytesDone: done, bytesTotal: total)
            }
            return snap
        }

        if statusStr == "no_model" {
            stopSSE()
            if let err = health["error"] as? String, !err.isEmpty {
                snap.state = .error(err)
            } else {
                snap.state = .noModel
            }
            return snap
        }

        // Ready! Ensure SSE is running and fetch `/metrics`
        ensureSSE()

        if let metrics = await fetchJSON("/metrics") {
            if let v = (metrics["mean_decode_tokens_per_sec"] as? NSNumber)?.doubleValue {
                snap.meanDecodeTps = v
            }
            if let v = (metrics["mean_accept_len"] as? NSNumber)?.doubleValue {
                snap.meanAcceptLen = v
            }
            if let v = (metrics["requests"] as? NSNumber)?.intValue {
                snap.totalRequests = max(0, v)
            }
            if let v = (metrics["prompt_tokens"] as? NSNumber)?.intValue {
                snap.promptTokens = max(0, v)
            }
            if let v = (metrics["completion_tokens"] as? NSNumber)?.intValue {
                snap.completionTokens = max(0, v)
            }
            if let rounds = metrics["rounds"] as? [String: Any] {
                snap.totalRounds = (rounds["rounds"] as? NSNumber)?.intValue ?? 0
                snap.draftAcceptance = (rounds["draft_acceptance"] as? NSNumber)?.doubleValue ?? 0
            }
            if let ar = (metrics["active_requests"] as? NSNumber)?.intValue {
                snap.activeRequests = max(snap.activeRequests, ar)
            }
            if let qr = (metrics["queued_requests"] as? NSNumber)?.intValue {
                snap.queuedRequests = max(snap.queuedRequests, qr)
            }
            if let mb = (metrics["max_batch"] as? NSNumber)?.intValue {
                snap.maxBatch = max(1, mb)
            }
            if let mem = metrics["memory"] as? [String: Any], (mem["available"] as? Bool) == true {
                snap.mlxActiveBytes = (mem["active_bytes"] as? NSNumber)?.uint64Value ?? 0
                snap.mlxPeakBytes = (mem["peak_bytes"] as? NSNumber)?.uint64Value ?? 0
                snap.mlxCacheBytes = (mem["cache_bytes"] as? NSNumber)?.uint64Value ?? 0
            }
            if let pc = metrics["prefix_cache"] as? [String: Any] {
                snap.prefixCachedTokens = (pc["cached_tokens"] as? NSNumber)?.intValue ?? 0
                snap.prefixCacheHits = (pc["hits"] as? NSNumber)?.intValue ?? 0
                snap.prefixReusedTokens = (pc["reused_tokens"] as? NSNumber)?.intValue ?? 0
            }
            if let mg = metrics["memory_guard"] as? [String: Any] {
                snap.memoryGuardLevel = (mg["level"] as? String) ?? snap.memoryGuardLevel
                snap.memoryGuardSheds = (mg["sheds"] as? NSNumber)?.intValue ?? snap.memoryGuardSheds
            }
        }

        // Compute live TPS from rolling SSE rounds
        let live = computeLiveMetrics()
        snap.liveTps = live.tps
        snap.lastTps = lastNonZeroTps
        snap.liveAcceptLen = live.acceptLen > 0 ? live.acceptLen : snap.meanAcceptLen
        snap.activeStreamIds = live.activeStreams
        snap.prefillProgress = prefillProgress

        if let pf = prefillProgress, pf.totalTokens > 0 {
            snap.state = .prefilling
        } else if live.tps > 0.1 {
            snap.state = .generating
        } else if snap.activeRequests > 0 {
            // Request started (likely prefilling a short prompt before first decode round lands)
            snap.state = .prefilling
        } else {
            snap.state = .ready
        }

        // Append live TPS point to sparkline history
        tpsHistory.append(snap.liveTps)
        if tpsHistory.count > 40 {
            tpsHistory.removeFirst(tpsHistory.count - 40)
        }
        snap.tpsHistory = tpsHistory
        return snap
    }

    // MARK: - Admin Actions

    func unloadModel() async -> Bool {
        guard let resp = await postJSON("/admin/unload", body: [:]) else { return false }
        return (resp["ready"] as? Bool) == false
    }

    func reloadModel(_ modelRepo: String, mode: String? = nil) async -> Bool {
        var body: [String: Any] = ["model": modelRepo]
        if let mode { body["mode"] = mode }
        let resp = await postJSON("/admin/load", body: body, timeout: 90)
        return resp != nil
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
                await self.runSSELoop(port: targetPort)
                if Task.isCancelled { return }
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

    private func runSSELoop(port: Int) async {
        guard let url = URL(string: "http://127.0.0.1:\(port)/events") else { return }
        var req = URLRequest(url: url)
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        req.timeoutInterval = 60

        do {
            let (bytes, response) = try await sseSession.bytes(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { return }

            var currentEvent = "round"
            // Server replays up to 32 historical rounds followed by one `stats` event on connect.
            // Ignore replayed rounds for live TPS until the initial `stats` sentinel arrives.
            var replayDone = false

            for try await line in bytes.lines {
                if Task.isCancelled { return }
                if line.hasPrefix(":") || line.isEmpty { continue }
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
                          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                        continue
                    }
                    if let evType = obj["type"] as? String {
                        handlePublishedEvent(type: evType, obj: obj)
                    } else if currentEvent == "round" {
                        handleRoundEvent(obj: obj, isLive: replayDone)
                    }
                }
            }
        } catch {
            // Reconnect cleanly on next iteration if server is still ready
        }
    }

    private func handlePublishedEvent(type: String, obj: [String: Any]) {
        if type == "prefill" {
            let done = (obj["done"] as? NSNumber)?.intValue
                ?? (obj["processed"] as? NSNumber)?.intValue
                ?? 0
            let total = (obj["total"] as? NSNumber)?.intValue
                ?? (obj["prompt_tokens"] as? NSNumber)?.intValue
                ?? 0
            if total > 0 && done < total {
                prefillProgress = PrefillProgressInfo(doneTokens: done, totalTokens: total)
            } else {
                prefillProgress = nil
            }
            onLiveEvent?()
        }
    }

    private func handleRoundEvent(obj: [String: Any], isLive: Bool) {
        let committed = (obj["committed"] as? NSNumber)?.intValue ?? 0
        let drafted = (obj["drafted"] as? NSNumber)?.intValue ?? 0
        let accepted = (obj["accepted"] as? NSNumber)?.intValue ?? 0
        let ms = (obj["ms"] as? NSNumber)?.doubleValue ?? 0
        let roundIdx = (obj["i"] as? NSNumber)?.intValue ?? 0
        let reqId = (obj["req"] as? String) ?? "default"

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
        onLiveEvent?()
    }

    private func pruneRounds(now: CFAbsoluteTime) {
        let cutoff = now - 2.0
        if recentRounds.count > 128 {
            recentRounds.removeFirst(recentRounds.count - 128)
        }
        recentRounds.removeAll { $0.timestamp < cutoff }
    }

    private func computeLiveMetrics() -> (tps: Double, acceptLen: Double, activeStreams: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        pruneRounds(now: now)
        guard !recentRounds.isEmpty, (now - lastRoundTime) <= 2.2 else {
            return (0, 0, 0)
        }

        // Exclude round 0 (which includes prompt prefill latency) if we have decode rounds available
        let decodeRounds = recentRounds.filter { $0.roundIndex > 0 && $0.ms > 0 }
        let usable = decodeRounds.isEmpty ? recentRounds.filter { $0.ms > 0 } : decodeRounds
        let totalCommitted = usable.reduce(0) { $0 + $1.committed }
        let totalMs = usable.reduce(0.0) { $0 + $1.ms }
        let tps = totalMs > 0 ? (Double(totalCommitted) / (totalMs / 1000.0)) : 0

        let accept = usable.isEmpty ? 0 : (Double(totalCommitted) / Double(usable.count))
        let streams = Set(recentRounds.map { $0.reqId }).count

        if tps > 0.5 {
            lastNonZeroTps = tps
        }
        return (tps, accept, streams)
    }

    // MARK: - HTTP Helpers

    private func fetchJSON(_ path: String) async -> [String: Any]? {
        guard let url = URL(string: "http://127.0.0.1:\(port)\(path)") else { return nil }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.2
        do {
            let (data, response) = try await session.data(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { return nil }
            return try JSONSerialization.jsonObject(with: data) as? [String: Any]
        } catch {
            return nil
        }
    }

    private func postJSON(_ path: String, body: [String: Any], timeout: TimeInterval = 5.0) async -> [String: Any]? {
        guard let url = URL(string: "http://127.0.0.1:\(port)\(path)"),
              let payload = try? JSONSerialization.data(withJSONObject: body) else { return nil }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.httpBody = payload
        req.timeoutInterval = timeout
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        do {
            let (data, response) = try await session.data(for: req)
            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else { return nil }
            return try JSONSerialization.jsonObject(with: data) as? [String: Any]
        } catch {
            return nil
        }
    }
}
