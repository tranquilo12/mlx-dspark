import Foundation

public enum DisplayDensity: String, CaseIterable, Sendable {
    case compact
    case detailed
}

public enum QuerySnippetFormat: String, CaseIterable, Identifiable, Sendable {
    case curl
    case python
    case url
    case claude

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .curl: return "curl"
        case .python: return "Python"
        case .url: return "URL"
        case .claude: return "Claude"
        }
    }

    public func snippet(port: Int, model: String) -> String {
        let safeModel = model.replacingOccurrences(of: "\"", with: "\\\"")
        let portStr = String(port)
        switch self {
        case .curl:
            return """
            curl http://127.0.0.1:\(portStr)/v1/chat/completions \\
              -H 'Content-Type: application/json' \\
              -d '{"model":"\(safeModel)","messages":[{"role":"user","content":"Hi"}],"stream":true}'
            """
        case .python:
            return """
            from openai import OpenAI
            c = OpenAI(base_url="http://127.0.0.1:\(portStr)/v1", api_key="local")
            for ch in c.chat.completions.create(
                model="\(safeModel)",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            ):
                print(ch.choices[0].delta.content or "", end="", flush=True)
            """
        case .url:
            return "http://127.0.0.1:\(portStr)/v1"
        case .claude:
            return "ANTHROPIC_BASE_URL=http://127.0.0.1:\(portStr) claude"
        }
    }
}

public enum InstanceState: Equatable, Sendable {
    case booting
    case loading
    case warmingUp
    case ready
    case prefilling
    case generating
    case noModel
    case error(String)
    case stopped

    public var isLoadingLike: Bool {
        switch self {
        case .booting, .loading, .warmingUp: return true
        default: return false
        }
    }

    public var isReadyLike: Bool {
        switch self {
        case .ready, .prefilling, .generating: return true
        default: return false
        }
    }

    public var isActiveInference: Bool {
        switch self {
        case .prefilling, .generating: return true
        default: return false
        }
    }
}

public struct LoadProgressInfo: Equatable, Sendable {
    public let stage: String
    public let percent: Double   // 0.0 ... 1.0
    public let detail: String
    public let elapsedSec: Double?

    public init(stage: String, percent: Double, detail: String, elapsedSec: Double?) {
        self.stage = stage
        self.percent = percent
        self.detail = detail
        self.elapsedSec = elapsedSec
    }

    public var shortStageLabel: String {
        switch stage {
        case "init", "resolving": return "init"
        case "downloading": return "dl"
        case "weights": return "load"
        case "quantizing": return "qvgo8"
        case "selftest", "turbo", "tap": return "turbo"
        case "drafter": return "draft"
        case "calibrating": return "calib"
        case "warming_up", "finalizing": return "warm"
        default: return "load"
        }
    }
}

public struct DownloadProgressInfo: Equatable, Sendable {
    public let repo: String
    public let bytesDone: UInt64
    public let bytesTotal: UInt64

    public init(repo: String, bytesDone: UInt64, bytesTotal: UInt64) {
        self.repo = repo
        self.bytesDone = bytesDone
        self.bytesTotal = bytesTotal
    }

    public var fraction: Double {
        guard bytesTotal > 0 else { return 0 }
        return min(1.0, max(0.0, Double(bytesDone) / Double(bytesTotal)))
    }
}

public struct PrefillProgressInfo: Equatable, Sendable {
    public let doneTokens: Int
    public let totalTokens: Int

    public init(doneTokens: Int, totalTokens: Int) {
        self.doneTokens = doneTokens
        self.totalTokens = totalTokens
    }

    public var fraction: Double {
        guard totalTokens > 0 else { return 0 }
        return min(1.0, max(0.0, Double(doneTokens) / Double(totalTokens)))
    }
}

public struct ModelInstanceSnapshot: Identifiable, Equatable, Sendable {
    public var id: Int { port }
    public let port: Int
    public var pid: Int32?
    public var isPrimary: Bool
    public var managedByApp: Bool

    public var state: InstanceState
    public var modelName: String
    public var targetRepo: String?
    public var mode: String?
    public var drafterName: String?
    public var turboPrecision: String?
    public var turboFamily: String?
    public var turboKernel: String?
    public var turboWidth: Int?
    public var frspecVocab: Int?
    public var nativeExt: Bool?
    public var nativeQsa: Bool?
    public var fallbackReason: String?
    public var maxDraft: String?
    public var contextWindow: Int
    public var maxOutputTokens: Int
    public var slotGiB: Int
    public var reasoningEffort: String?
    public var megaMoe: Bool
    public var qrsg: Bool
    public var drafterTurbo: Bool
    public var cpuSplitSpeedup: Double?

    public var loadProgress: LoadProgressInfo?
    public var downloadProgress: DownloadProgressInfo?
    public var prefillProgress: PrefillProgressInfo?

    // Live & historical throughput
    public var liveTps: Double
    public var lastTps: Double
    public var meanDecodeTps: Double
    public var meanAcceptLen: Double
    public var liveAcceptLen: Double
    public var liveAcceptedProposals: Double
    public var liveEmittedPerRound: Double
    public var draftAcceptance: Double
    public var totalRequests: Int
    public var totalRounds: Int
    public var promptTokens: Int
    public var completionTokens: Int
    public var tpsHistory: [Double]

    // Concurrency
    public var activeRequests: Int
    public var queuedRequests: Int
    public var maxBatch: Int
    public var activeStreamIds: Int

    // Memory
    public var mlxActiveBytes: UInt64
    public var mlxPeakBytes: UInt64
    public var mlxCacheBytes: UInt64
    public var processFootprintBytes: UInt64

    // Prefix cache & guard
    public var prefixCachedTokens: Int
    public var prefixCacheHits: Int
    public var prefixReusedTokens: Int
    public var memoryGuardLevel: String
    public var memoryGuardSheds: Int
    public var warnings: [String]
    public var logPath: String

    public init(
        port: Int,
        pid: Int32? = nil,
        isPrimary: Bool = false,
        managedByApp: Bool = false,
        state: InstanceState = .stopped,
        modelName: String = "mlx-dspark",
        targetRepo: String? = nil,
        mode: String? = nil,
        drafterName: String? = nil,
        turboPrecision: String? = nil,
        turboFamily: String? = nil,
        turboKernel: String? = nil,
        turboWidth: Int? = nil,
        frspecVocab: Int? = nil,
        nativeExt: Bool? = nil,
        nativeQsa: Bool? = nil,
        fallbackReason: String? = nil,
        maxDraft: String? = nil,
        contextWindow: Int = 0,
        maxOutputTokens: Int = 0,
        slotGiB: Int = 24,
        reasoningEffort: String? = nil,
        megaMoe: Bool = false,
        qrsg: Bool = false,
        drafterTurbo: Bool = false,
        cpuSplitSpeedup: Double? = nil,
        loadProgress: LoadProgressInfo? = nil,
        downloadProgress: DownloadProgressInfo? = nil,
        prefillProgress: PrefillProgressInfo? = nil,
        liveTps: Double = 0,
        lastTps: Double = 0,
        meanDecodeTps: Double = 0,
        meanAcceptLen: Double = 0,
        liveAcceptLen: Double = 0,
        liveAcceptedProposals: Double = 0,
        liveEmittedPerRound: Double = 0,
        draftAcceptance: Double = 0,
        totalRequests: Int = 0,
        totalRounds: Int = 0,
        promptTokens: Int = 0,
        completionTokens: Int = 0,
        tpsHistory: [Double] = [],
        activeRequests: Int = 0,
        queuedRequests: Int = 0,
        maxBatch: Int = 1,
        activeStreamIds: Int = 0,
        mlxActiveBytes: UInt64 = 0,
        mlxPeakBytes: UInt64 = 0,
        mlxCacheBytes: UInt64 = 0,
        processFootprintBytes: UInt64 = 0,
        prefixCachedTokens: Int = 0,
        prefixCacheHits: Int = 0,
        prefixReusedTokens: Int = 0,
        memoryGuardLevel: String = "normal",
        memoryGuardSheds: Int = 0,
        warnings: [String] = [],
        logPath: String = ""
    ) {
        self.port = port
        self.pid = pid
        self.isPrimary = isPrimary
        self.managedByApp = managedByApp
        self.state = state
        self.modelName = modelName
        self.targetRepo = targetRepo
        self.mode = mode
        self.drafterName = drafterName
        self.turboPrecision = turboPrecision
        self.turboFamily = turboFamily
        self.turboKernel = turboKernel
        self.turboWidth = turboWidth
        self.frspecVocab = frspecVocab
        self.nativeExt = nativeExt
        self.nativeQsa = nativeQsa
        self.fallbackReason = fallbackReason
        self.maxDraft = maxDraft
        self.contextWindow = contextWindow
        self.maxOutputTokens = maxOutputTokens
        self.slotGiB = slotGiB
        self.reasoningEffort = reasoningEffort
        self.megaMoe = megaMoe
        self.qrsg = qrsg
        self.drafterTurbo = drafterTurbo
        self.cpuSplitSpeedup = cpuSplitSpeedup
        self.loadProgress = loadProgress
        self.downloadProgress = downloadProgress
        self.prefillProgress = prefillProgress
        self.liveTps = liveTps
        self.lastTps = lastTps
        self.meanDecodeTps = meanDecodeTps
        self.meanAcceptLen = meanAcceptLen
        self.liveAcceptLen = liveAcceptLen
        self.liveAcceptedProposals = liveAcceptedProposals
        self.liveEmittedPerRound = liveEmittedPerRound
        self.draftAcceptance = draftAcceptance
        self.totalRequests = totalRequests
        self.totalRounds = totalRounds
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.tpsHistory = tpsHistory
        self.activeRequests = activeRequests
        self.queuedRequests = queuedRequests
        self.maxBatch = maxBatch
        self.activeStreamIds = activeStreamIds
        self.mlxActiveBytes = mlxActiveBytes
        self.mlxPeakBytes = mlxPeakBytes
        self.mlxCacheBytes = mlxCacheBytes
        self.processFootprintBytes = processFootprintBytes
        self.prefixCachedTokens = prefixCachedTokens
        self.prefixCacheHits = prefixCacheHits
        self.prefixReusedTokens = prefixReusedTokens
        self.memoryGuardLevel = memoryGuardLevel
        self.memoryGuardSheds = memoryGuardSheds
        self.warnings = warnings
        self.logPath = logPath
    }

    public var effectiveMemoryBytes: UInt64 {
        mlxActiveBytes > 0 ? mlxActiveBytes : processFootprintBytes
    }

    public var contextWindowShort: String? {
        guard contextWindow > 0 else { return nil }
        if contextWindow >= 1024 {
            let k = Int((Double(contextWindow) / 1024.0).rounded())
            return "\(k)K ctx"
        }
        return "\(contextWindow) ctx"
    }

    public var effectiveLoadPercent: Double {
        if let dl = downloadProgress, dl.bytesTotal > 0 {
            return dl.fraction
        }
        if let lp = loadProgress {
            return min(1.0, max(0.0, lp.percent))
        }
        switch state {
        case .booting: return 0.04
        case .warmingUp: return 0.92
        case .loading: return 0.25
        default: return 1.0
        }
    }

    public var loadStatusText: String {
        if let dl = downloadProgress, dl.bytesTotal > 0 {
            let doneTenths = (dl.bytesDone &* 10 &+ 536_870_912) / 1_073_741_824
            let totTenths = (dl.bytesTotal &* 10 &+ 536_870_912) / 1_073_741_824
            return "Downloading \(doneTenths / 10).\(doneTenths % 10) / \(totTenths / 10).\(totTenths % 10) GB"
        }
        if let lp = loadProgress {
            return lp.detail
        }
        switch state {
        case .booting: return "Starting mlx-dspark process…"
        case .warmingUp: return "Warming Metal kernels…"
        case .loading: return "Loading model weights…"
        default: return ""
        }
    }
}

public enum MemoryPressureLevel: String, Equatable, Sendable {
    case normal
    case warn
    case critical
    case unknown
}

public enum ThermalLevel: String, Equatable, Sendable {
    case nominal
    case fair
    case serious
    case critical

    public init(_ state: ProcessInfo.ThermalState) {
        switch state {
        case .nominal: self = .nominal
        case .fair: self = .fair
        case .serious: self = .serious
        case .critical: self = .critical
        @unknown default: self = .nominal
        }
    }
}

public struct HardwareSnapshot: Equatable, Sendable {
    public var chipName: String
    public var gpuDevicePct: Double
    public var gpuRendererPct: Double
    public var gpuTilerPct: Double
    public var gpuAllocBytes: UInt64
    public var gpuInUseBytes: UInt64
    public var gpuPowerWatts: Double?
    public var gpuFreqMHz: Double?
    public var gpuHistory: [Double]
    public var gpuPowerHistory: [Double]
    public var thermalState: ThermalLevel

    public var totalMemoryBytes: UInt64
    public var usedMemoryBytes: UInt64
    public var appMemoryBytes: UInt64
    public var wiredMemoryBytes: UInt64
    public var compressedMemoryBytes: UInt64
    public var swapUsedBytes: UInt64
    public var swapTotalBytes: UInt64
    public var memoryPressure: MemoryPressureLevel
    public var memoryFreePercent: Int

    public init(
        chipName: String = "Apple Silicon",
        gpuDevicePct: Double = 0,
        gpuRendererPct: Double = 0,
        gpuTilerPct: Double = 0,
        gpuAllocBytes: UInt64 = 0,
        gpuInUseBytes: UInt64 = 0,
        gpuPowerWatts: Double? = nil,
        gpuFreqMHz: Double? = nil,
        gpuHistory: [Double] = Array(repeating: 0, count: 40),
        gpuPowerHistory: [Double] = Array(repeating: 0, count: 40),
        thermalState: ThermalLevel = .nominal,
        totalMemoryBytes: UInt64 = 0,
        usedMemoryBytes: UInt64 = 0,
        appMemoryBytes: UInt64 = 0,
        wiredMemoryBytes: UInt64 = 0,
        compressedMemoryBytes: UInt64 = 0,
        swapUsedBytes: UInt64 = 0,
        swapTotalBytes: UInt64 = 0,
        memoryPressure: MemoryPressureLevel = .normal,
        memoryFreePercent: Int = 100
    ) {
        self.chipName = chipName
        self.gpuDevicePct = gpuDevicePct
        self.gpuRendererPct = gpuRendererPct
        self.gpuTilerPct = gpuTilerPct
        self.gpuAllocBytes = gpuAllocBytes
        self.gpuInUseBytes = gpuInUseBytes
        self.gpuPowerWatts = gpuPowerWatts
        self.gpuFreqMHz = gpuFreqMHz
        self.gpuHistory = gpuHistory
        self.gpuPowerHistory = gpuPowerHistory
        self.thermalState = thermalState
        self.totalMemoryBytes = totalMemoryBytes
        self.usedMemoryBytes = usedMemoryBytes
        self.appMemoryBytes = appMemoryBytes
        self.wiredMemoryBytes = wiredMemoryBytes
        self.compressedMemoryBytes = compressedMemoryBytes
        self.swapUsedBytes = swapUsedBytes
        self.swapTotalBytes = swapTotalBytes
        self.memoryPressure = memoryPressure
        self.memoryFreePercent = memoryFreePercent
    }

    public var memoryUsedRatio: Double {
        guard totalMemoryBytes > 0 else { return 0 }
        return min(1.0, max(0.0, Double(usedMemoryBytes) / Double(totalMemoryBytes)))
    }
}

public struct DiscoveredProcess: Equatable, Sendable {
    public let pid: Int32
    public let port: Int
    public let modelHint: String?
    public let modeHint: String?
    public let footprintBytes: UInt64
    public let isListening: Bool

    public init(
        pid: Int32,
        port: Int,
        modelHint: String?,
        modeHint: String?,
        footprintBytes: UInt64,
        isListening: Bool
    ) {
        self.pid = pid
        self.port = port
        self.modelHint = modelHint
        self.modeHint = modeHint
        self.footprintBytes = footprintBytes
        self.isListening = isListening
    }
}

public enum ByteFormatter {
    private static let oneGiB: UInt64 = 1_073_741_824
    private static let halfGiB: UInt64 = 536_870_912
    private static let oneMiB: UInt64 = 1_048_576
    private static let halfMiB: UInt64 = 524_288

    private static func pad2(_ v: UInt64) -> String {
        v < 10 ? "0\(v)" : "\(v)"
    }

    public static func gb(_ bytes: UInt64) -> String {
        if bytes >= 100 * oneGiB {
            return "\((bytes + halfGiB) / oneGiB) GB"
        } else if bytes >= 10 * oneGiB {
            let tenths = (bytes * 10 + halfGiB) / oneGiB
            return "\(tenths / 10).\(tenths % 10) GB"
        } else if bytes >= 104_857_600 {
            let hundredths = (bytes * 100 + halfGiB) / oneGiB
            return "\(hundredths / 100).\(pad2(hundredths % 100)) GB"
        } else {
            return "\((bytes + halfMiB) / oneMiB) MB"
        }
    }

    public static func gbCompact(_ bytes: UInt64) -> String {
        if bytes >= 100 * oneGiB {
            return "\((bytes + halfGiB) / oneGiB) GB"
        } else if bytes >= oneGiB {
            let tenths = (bytes * 10 + halfGiB) / oneGiB
            return "\(tenths / 10).\(tenths % 10) GB"
        } else {
            return "\((bytes + halfMiB) / oneMiB) MB"
        }
    }

    public static func gbShort(_ bytes: UInt64) -> String {
        if bytes >= 10 * oneGiB {
            return "\((bytes + halfGiB) / oneGiB)G"
        }
        let tenths = (bytes * 10 + halfGiB) / oneGiB
        return "\(tenths / 10).\(tenths % 10)G"
    }

    public static func gbTenth(_ bytes: UInt64) -> String {
        if bytes >= 100 * oneGiB {
            return "\((bytes + halfGiB) / oneGiB)G"
        } else if bytes >= 107_374_182 {
            let tenths = (bytes * 10 + halfGiB) / oneGiB
            return "\(tenths / 10).\(tenths % 10)G"
        } else {
            return "\((bytes + halfMiB) / oneMiB)M"
        }
    }

    public static func tokensCompact(_ count: Int) -> String {
        if count >= 1_000_000 {
            let tenths = (count + 50_000) / 100_000
            return "\(tenths / 10).\(tenths % 10)M"
        } else if count >= 1_000 {
            let tenths = (count + 50) / 100
            return "\(tenths / 10).\(tenths % 10)K"
        }
        return "\(count)"
    }
}

public struct AdmissionDecision: Equatable, Sendable {
    public let admit: Bool
    public let reason: String?
    public let remainingSlots: Int
    public let requiredFreeBytes: UInt64
    public let requiredTotalBytes: UInt64

    public init(
        admit: Bool,
        reason: String?,
        remainingSlots: Int,
        requiredFreeBytes: UInt64,
        requiredTotalBytes: UInt64
    ) {
        self.admit = admit
        self.reason = reason
        self.remainingSlots = remainingSlots
        self.requiredFreeBytes = requiredFreeBytes
        self.requiredTotalBytes = requiredTotalBytes
    }
}

public enum MemoryAdmission {
    public static let oneGiB: UInt64 = 1_073_741_824
    public static let hostReserveBytes: UInt64 = 8 * oneGiB
    public static let qwen4SlotBytes: UInt64 = 48 * oneGiB
    public static let inklingSlotBytes: UInt64 = 24 * oneGiB

    public static func slotGiB(forRepo repo: String, declaredSlotGiB: Int? = nil) -> Int {
        if let declaredSlotGiB, declaredSlotGiB > 0 {
            return declaredSlotGiB
        }
        let lower = repo.lowercased()
        if lower.contains("qwen4") {
            return 48
        }
        if lower.contains("inkling") {
            return 24
        }
        return 24
    }

    public static func slotBytes(forRepo repo: String, declaredSlotGiB: Int? = nil) -> UInt64 {
        UInt64(slotGiB(forRepo: repo, declaredSlotGiB: declaredSlotGiB)) * oneGiB
    }

    public static func defaultContextWindow(forRepo repo: String, declaredMaxInput: Int? = nil) -> Int {
        if let declaredMaxInput, declaredMaxInput >= 1024 {
            return declaredMaxInput
        }
        if repo.lowercased().contains("qwen4") {
            return 32768
        }
        return 65536
    }

    public static func evaluate(
        physicalBytes: UInt64,
        freeBytes: UInt64,
        pressure: MemoryPressureLevel,
        swapGrowthBytes: Int64,
        activeSlotBytes: UInt64,
        pendingSlotBytes: UInt64,
        nextSlotBytes: UInt64,
        hostReserveBytes: UInt64 = MemoryAdmission.hostReserveBytes,
        isStale: Bool = false
    ) -> AdmissionDecision {
        let reqFree = nextSlotBytes &+ hostReserveBytes
        let reqTotal = activeSlotBytes &+ pendingSlotBytes &+ nextSlotBytes &+ hostReserveBytes
        let reason: String?
        if isStale || physicalBytes == 0 {
            reason = "stale or unknown memory reading"
        } else if pressure != .normal {
            reason = "memory pressure \(pressure.rawValue)"
        } else if swapGrowthBytes > 0 {
            reason = "swap growth detected"
        } else if freeBytes < reqFree {
            reason = "need \(ByteFormatter.gbCompact(reqFree)) free (have \(ByteFormatter.gbCompact(freeBytes)))"
        } else if reqTotal > physicalBytes {
            reason = "exceeds physical RAM (\(ByteFormatter.gbCompact(reqTotal)) > \(ByteFormatter.gbCompact(physicalBytes)))"
        } else {
            reason = nil
        }
        let admit = (reason == nil)
        var remaining = 0
        if admit && nextSlotBytes > 0 {
            let byFree = freeBytes >= hostReserveBytes ? Int((freeBytes - hostReserveBytes) / nextSlotBytes) : 0
            let usedReserved = hostReserveBytes &+ activeSlotBytes &+ pendingSlotBytes
            let byTotal = physicalBytes >= usedReserved ? Int((physicalBytes - usedReserved) / nextSlotBytes) : 0
            remaining = max(0, min(byFree, byTotal))
        }
        return AdmissionDecision(
            admit: admit,
            reason: reason,
            remainingSlots: remaining,
            requiredFreeBytes: reqFree,
            requiredTotalBytes: reqTotal
        )
    }
}

public struct ModelCatalogEntry: Identifiable, Equatable, Sendable {
    public var id: String { repo }
    public let repo: String
    public let displayName: String
    public let ramLabel: String
    public let ramGB: Double?
    public let slotGiB: Int
    public let maxInputTokens: Int
    public let maxOutputTokens: Int
    public let fits: Bool
    public let cached: Bool
    public let mode: String
    public let isLoaded: Bool

    public init(
        repo: String,
        displayName: String,
        ramLabel: String,
        ramGB: Double?,
        slotGiB: Int = 24,
        maxInputTokens: Int = 65536,
        maxOutputTokens: Int = 32768,
        fits: Bool,
        cached: Bool,
        mode: String = "dflash",
        isLoaded: Bool = false
    ) {
        self.repo = repo
        self.displayName = displayName
        self.ramLabel = ramLabel
        self.ramGB = ramGB
        self.slotGiB = slotGiB
        self.maxInputTokens = maxInputTokens
        self.maxOutputTokens = maxOutputTokens
        self.fits = fits
        self.cached = cached
        self.mode = mode
        self.isLoaded = isLoaded
    }
}

public enum ModelCatalogBuilder {
    public struct CuratedPreset: Sendable {
        public let repo: String
        public let displayName: String
        public let ramLabel: String
        public let ramGB: Double
        public let slotGiB: Int?
        public let maxInputTokens: Int
        public let maxOutputTokens: Int
        public let mode: String
    }

    public static let curated: [CuratedPreset] = [
        CuratedPreset(
            repo: "orcarouter/Qwen4-35B-A3B-abliterated-MLX",
            displayName: "Qwen4-35B-A3B (Turbo M3-OFF)",
            ramLabel: "~46 GB",
            ramGB: 46.0,
            slotGiB: 48,
            maxInputTokens: 32768,
            maxOutputTokens: 4096,
            mode: "dflash"
        ),
        CuratedPreset(
            repo: "thinkingmachines/Inkling-2-Mini",
            displayName: "Inkling-2-Mini",
            ramLabel: "~21 GB",
            ramGB: 21.5,
            slotGiB: 24,
            maxInputTokens: 65536,
            maxOutputTokens: 32768,
            mode: "dflash"
        ),
        CuratedPreset(
            repo: "OpenUncensored/Inkling-2-Mini-Uncensored",
            displayName: "Inkling-2-Mini-Uncensored",
            ramLabel: "~21 GB",
            ramGB: 21.5,
            slotGiB: 24,
            maxInputTokens: 65536,
            maxOutputTokens: 32768,
            mode: "dflash"
        ),
        CuratedPreset(
            repo: "mlx-community/Qwen3-14B-8bit",
            displayName: "Qwen3-14B-8bit",
            ramLabel: "~15 GB",
            ramGB: 15.0,
            slotGiB: nil,
            maxInputTokens: 65536,
            maxOutputTokens: 32768,
            mode: "dflash"
        ),
        CuratedPreset(
            repo: "mlx-community/Qwen3-8B-8bit",
            displayName: "Qwen3-8B-8bit",
            ramLabel: "~9 GB",
            ramGB: 9.0,
            slotGiB: nil,
            maxInputTokens: 65536,
            maxOutputTokens: 32768,
            mode: "dflash"
        ),
        CuratedPreset(
            repo: "mlx-community/Qwen3.8-27B-4bit",
            displayName: "Qwen3.8-27B-4bit",
            ramLabel: "~16 GB",
            ramGB: 16.0,
            slotGiB: nil,
            maxInputTokens: 65536,
            maxOutputTokens: 32768,
            mode: "dflash"
        ),
    ]

    public static func build(
        from response: AdminModelsResponse?,
        loadedModelName: String?,
        totalRamGB: Double
    ) -> [ModelCatalogEntry] {
        let installedSet: Set<String> = Set(
            (response?.installed ?? []).compactMap { $0.repo?.lowercased() }
        )
        let registryByRepo: [String: AdminRegistryModel] = Dictionary(
            uniqueKeysWithValues: (response?.models ?? []).compactMap { m in
                guard let target = m.target, !target.isEmpty else { return nil }
                return (target.lowercased(), m)
            }
        )
        let loadedLower = (response?.loaded ?? loadedModelName ?? "").lowercased()

        var entries: [ModelCatalogEntry] = []
        var seen: Set<String> = []

        for preset in curated {
            let key = preset.repo.lowercased()
            seen.insert(key)
            let reg = registryByRepo[key]
            let isCached = (reg?.target_installed == true) || installedSet.contains(key)
            let ramGB = reg?.ram_gb ?? preset.ramGB
            let declaredSlot = reg?.slot_gib ?? preset.slotGiB
            let slotGiB = declaredSlot ?? Int(ceil(ramGB))
            let maxIn = reg?.max_input_tokens ?? preset.maxInputTokens
            let maxOut = reg?.max_output_tokens ?? preset.maxOutputTokens
            let fits: Bool = {
                if let f = reg?.fits { return f }
                if totalRamGB <= 0 { return true }
                if let s = declaredSlot { return totalRamGB >= Double(s + 8) }
                return ramGB <= totalRamGB * 0.8
            }()
            let shortName = preset.repo.components(separatedBy: "/").last?.lowercased() ?? key
            let isLoaded = !loadedLower.isEmpty && (loadedLower == key || loadedLower == shortName)
            entries.append(
                ModelCatalogEntry(
                    repo: preset.repo,
                    displayName: preset.displayName,
                    ramLabel: reg?.ram ?? preset.ramLabel,
                    ramGB: ramGB,
                    slotGiB: slotGiB,
                    maxInputTokens: maxIn,
                    maxOutputTokens: maxOut,
                    fits: fits,
                    cached: isCached,
                    mode: reg?.mode ?? preset.mode,
                    isLoaded: isLoaded
                )
            )
        }

        // Also surface any additional registry models that are already cached locally
        for reg in response?.models ?? [] {
            guard let repo = reg.target, !repo.isEmpty else { continue }
            let key = repo.lowercased()
            guard !seen.contains(key) else { continue }
            let isCached = (reg.target_installed == true) || installedSet.contains(key)
            let shortName = repo.components(separatedBy: "/").last ?? repo
            let isLoaded = !loadedLower.isEmpty && (loadedLower == key || loadedLower == shortName.lowercased())
            guard isCached || isLoaded else { continue }
            seen.insert(key)
            let ramGB = reg.ram_gb
            let slotGiB = MemoryAdmission.slotGiB(forRepo: repo, declaredSlotGiB: reg.slot_gib)
            let maxIn = MemoryAdmission.defaultContextWindow(forRepo: repo, declaredMaxInput: reg.max_input_tokens)
            let maxOut = reg.max_output_tokens ?? 32768
            let fits = reg.fits ?? (totalRamGB <= 0 || totalRamGB >= Double(slotGiB + 8))
            entries.append(
                ModelCatalogEntry(
                    repo: repo,
                    displayName: shortName,
                    ramLabel: reg.ram ?? (ramGB.map { String(format: "~%.0f GB", $0) } ?? "MLX"),
                    ramGB: ramGB,
                    slotGiB: slotGiB,
                    maxInputTokens: maxIn,
                    maxOutputTokens: maxOut,
                    fits: fits,
                    cached: isCached,
                    mode: reg.mode ?? "dflash",
                    isLoaded: isLoaded
                )
            )
        }

        return entries
    }
}
