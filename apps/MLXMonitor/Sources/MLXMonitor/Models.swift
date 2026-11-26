import Foundation

enum DisplayDensity: String, CaseIterable {
    case compact
    case detailed
}

enum InstanceState: Equatable {
    case booting
    case loading
    case warmingUp
    case ready
    case prefilling
    case generating
    case noModel
    case error(String)
    case stopped

    var isLoadingLike: Bool {
        switch self {
        case .booting, .loading, .warmingUp: return true
        default: return false
        }
    }

    var isReadyLike: Bool {
        switch self {
        case .ready, .prefilling, .generating: return true
        default: return false
        }
    }

    var isActiveInference: Bool {
        switch self {
        case .prefilling, .generating: return true
        default: return false
        }
    }
}

struct LoadProgressInfo: Equatable {
    let stage: String
    let percent: Double   // 0.0 ... 1.0
    let detail: String
    let elapsedSec: Double?

    var shortStageLabel: String {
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

struct DownloadProgressInfo: Equatable {
    let repo: String
    let bytesDone: UInt64
    let bytesTotal: UInt64

    var fraction: Double {
        guard bytesTotal > 0 else { return 0 }
        return min(1.0, max(0.0, Double(bytesDone) / Double(bytesTotal)))
    }
}

struct PrefillProgressInfo: Equatable {
    let doneTokens: Int
    let totalTokens: Int

    var fraction: Double {
        guard totalTokens > 0 else { return 0 }
        return min(1.0, max(0.0, Double(doneTokens) / Double(totalTokens)))
    }
}

struct ModelInstanceSnapshot: Identifiable, Equatable {
    var id: Int { port }
    let port: Int
    var pid: Int32?
    var isPrimary: Bool
    var managedByApp: Bool

    var state: InstanceState
    var modelName: String
    var mode: String?
    var drafterName: String?
    var turboPrecision: String?
    var maxDraft: String?
    var contextWindow: Int
    var reasoningEffort: String?
    var megaMoe: Bool
    var qrsg: Bool
    var drafterTurbo: Bool
    var cpuSplitSpeedup: Double?

    var loadProgress: LoadProgressInfo?
    var downloadProgress: DownloadProgressInfo?
    var prefillProgress: PrefillProgressInfo?

    // Live & historical throughput
    var liveTps: Double
    var lastTps: Double
    var meanDecodeTps: Double
    var meanAcceptLen: Double
    var liveAcceptLen: Double
    var draftAcceptance: Double
    var totalRequests: Int
    var totalRounds: Int
    var promptTokens: Int
    var completionTokens: Int
    var tpsHistory: [Double]

    // Concurrency
    var activeRequests: Int
    var queuedRequests: Int
    var maxBatch: Int
    var activeStreamIds: Int

    // Memory
    var mlxActiveBytes: UInt64
    var mlxPeakBytes: UInt64
    var mlxCacheBytes: UInt64
    var processFootprintBytes: UInt64

    // Prefix cache & guard
    var prefixCachedTokens: Int
    var prefixCacheHits: Int
    var prefixReusedTokens: Int
    var memoryGuardLevel: String
    var memoryGuardSheds: Int
    var warnings: [String]
    var logPath: String

    var effectiveMemoryBytes: UInt64 {
        mlxActiveBytes > 0 ? mlxActiveBytes : processFootprintBytes
    }

    var contextWindowShort: String? {
        guard contextWindow > 0 else { return nil }
        if contextWindow >= 1024 {
            let k = Int((Double(contextWindow) / 1024.0).rounded())
            return "\(k)K ctx"
        }
        return "\(contextWindow) ctx"
    }

    var effectiveLoadPercent: Double {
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

    var loadStatusText: String {
        if let dl = downloadProgress, dl.bytesTotal > 0 {
            let doneGB = Double(dl.bytesDone) / 1_073_741_824.0
            let totGB = Double(dl.bytesTotal) / 1_073_741_824.0
            return String(format: "Downloading %.1f / %.1f GB", doneGB, totGB)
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

enum MemoryPressureLevel: String, Equatable {
    case normal
    case warn
    case critical
    case unknown
}

enum ThermalLevel: String, Equatable {
    case nominal
    case fair
    case serious
    case critical

    init(_ state: ProcessInfo.ThermalState) {
        switch state {
        case .nominal: self = .nominal
        case .fair: self = .fair
        case .serious: self = .serious
        case .critical: self = .critical
        @unknown default: self = .nominal
        }
    }
}

struct HardwareSnapshot: Equatable {
    var chipName: String = "Apple Silicon"
    var gpuDevicePct: Double = 0
    var gpuRendererPct: Double = 0
    var gpuTilerPct: Double = 0
    var gpuAllocBytes: UInt64 = 0
    var gpuInUseBytes: UInt64 = 0
    var gpuPowerWatts: Double? = nil
    var gpuFreqMHz: Double? = nil
    var gpuHistory: [Double] = Array(repeating: 0, count: 40)
    var gpuPowerHistory: [Double] = Array(repeating: 0, count: 40)
    var thermalState: ThermalLevel = .nominal

    var totalMemoryBytes: UInt64 = 0
    var usedMemoryBytes: UInt64 = 0
    var appMemoryBytes: UInt64 = 0
    var wiredMemoryBytes: UInt64 = 0
    var compressedMemoryBytes: UInt64 = 0
    var swapUsedBytes: UInt64 = 0
    var swapTotalBytes: UInt64 = 0
    var memoryPressure: MemoryPressureLevel = .normal
    var memoryFreePercent: Int = 100

    var memoryUsedRatio: Double {
        guard totalMemoryBytes > 0 else { return 0 }
        return min(1.0, max(0.0, Double(usedMemoryBytes) / Double(totalMemoryBytes)))
    }
}

struct DiscoveredProcess: Equatable {
    let pid: Int32
    let port: Int
    let modelHint: String?
    let modeHint: String?
    let footprintBytes: UInt64
    let isListening: Bool
}

enum ByteFormatter {
    static func gb(_ bytes: UInt64) -> String {
        let val = Double(bytes) / 1_073_741_824.0
        if val >= 100 {
            return String(format: "%.0f GB", val)
        } else if val >= 10 {
            return String(format: "%.1f GB", val)
        } else if bytes >= 104_857_600 {
            return String(format: "%.2f GB", val)
        } else {
            let mb = Double(bytes) / 1_048_576.0
            return String(format: "%.0f MB", mb)
        }
    }

    static func gbCompact(_ bytes: UInt64) -> String {
        let val = Double(bytes) / 1_073_741_824.0
        if val >= 100 {
            return String(format: "%.0f GB", val)
        } else if val >= 1 {
            return String(format: "%.1f GB", val)
        } else {
            let mb = Double(bytes) / 1_048_576.0
            return String(format: "%.0f MB", mb)
        }
    }

    static func gbShort(_ bytes: UInt64) -> String {
        let val = Double(bytes) / 1_073_741_824.0
        if val >= 10 {
            return String(format: "%.0fG", val)
        }
        return String(format: "%.1fG", val)
    }

    static func gbTenth(_ bytes: UInt64) -> String {
        let val = Double(bytes) / 1_073_741_824.0
        if val >= 100 {
            return String(format: "%.0fG", val)
        } else if val >= 0.1 {
            return String(format: "%.1fG", val)
        } else {
            let mb = Double(bytes) / 1_048_576.0
            return String(format: "%.0fM", mb)
        }
    }

    static func tokensCompact(_ count: Int) -> String {
        if count >= 1_000_000 {
            return String(format: "%.1fM", Double(count) / 1_000_000.0)
        } else if count >= 1_000 {
            return String(format: "%.1fK", Double(count) / 1_000.0)
        }
        return "\(count)"
    }
}
