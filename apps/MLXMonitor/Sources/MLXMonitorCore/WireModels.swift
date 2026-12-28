import Foundation

public struct StringOrNumber: Decodable, Equatable, Sendable {
    public let stringValue: String

    public init(_ stringValue: String) {
        self.stringValue = stringValue
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let str = try? container.decode(String.self) {
            self.stringValue = str
        } else if let intVal = try? container.decode(Int64.self) {
            self.stringValue = String(intVal)
        } else if let dblVal = try? container.decode(Double.self) {
            self.stringValue = String(dblVal)
        } else {
            throw DecodingError.typeMismatch(
                String.self,
                DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "Expected String or Number")
            )
        }
    }
}

public struct WarningItem: Decodable, Sendable {
    public let message: String?
}

public struct TurboInfo: Decodable, Sendable {
    public let enabled: Bool?
    public let family: String?
    public let kernel: String?
    public let precision: String?
    public let width: Int?
    public let mega_moe: Bool?
    public let mega_moe_v3: Bool?
    public let qrsg: Bool?
    public let frspec_v: Int?
    public let native_ext: Bool?
    public let native_qsa: Bool?
    public let drafter_turbo: Bool?
    public let fallback_reason: String?
}

public struct CpuSplitInfo: Decodable, Sendable {
    public let speedup: [String: Double]?
}

public struct MemoryGuardInfo: Decodable, Sendable {
    public let level: String?
    public let sheds: Int?
}

public struct HealthLoadProgress: Decodable, Sendable {
    public let stage: String?
    public let percent: Double?
    public let detail: String?
    public let elapsed_s: Double?
}

public struct HealthDownloadProgress: Decodable, Sendable {
    public let bytes_total: UInt64?
    public let bytes_done: UInt64?
    public let repo: String?
}

public struct HealthResponse: Decodable, Sendable {
    public let status: String?
    public let pid: Int32?
    public let model: String?
    public let target: String?
    public let mode: String?
    public let drafter: String?
    public let max_draft: StringOrNumber?
    public let context_window: Int?
    public let max_input_tokens: Int?
    public let max_output_tokens: Int?
    public let slot_gib: Int?
    public let fallback_reason: String?
    public let reasoning_effort: String?
    public let turbo: TurboInfo?
    public let cpu_split: CpuSplitInfo?
    public let max_batch: Int?
    public let active_requests: Int?
    public let queued_requests: Int?
    public let warnings: [WarningItem]?
    public let memory_guard: MemoryGuardInfo?
    public let phase: String?
    public let progress: HealthLoadProgress?
    public let download: HealthDownloadProgress?
    public let error: String?
}

public struct MetricsRoundsInfo: Decodable, Sendable {
    public let rounds: Int?
    public let draft_acceptance: Double?
}

public struct MetricsMemoryInfo: Decodable, Sendable {
    public let available: Bool?
    public let active_bytes: UInt64?
    public let peak_bytes: UInt64?
    public let cache_bytes: UInt64?
}

public struct MetricsPrefixCacheInfo: Decodable, Sendable {
    public let cached_tokens: Int?
    public let hits: Int?
    public let reused_tokens: Int?
}

public struct MetricsResponse: Decodable, Sendable {
    public let mean_decode_tokens_per_sec: Double?
    public let mean_accept_len: Double?
    public let requests: Int?
    public let prompt_tokens: Int?
    public let completion_tokens: Int?
    public let rounds: MetricsRoundsInfo?
    public let active_requests: Int?
    public let queued_requests: Int?
    public let max_batch: Int?
    public let memory: MetricsMemoryInfo?
    public let prefix_cache: MetricsPrefixCacheInfo?
    public let memory_guard: MemoryGuardInfo?
}

public struct RouterCoolingInfo: Decodable, Sendable {
    public let label: String
    public let rpm: [Int]?
    public let detail: String?
}

public struct RouterBackendInfo: Decodable, Sendable {
    public let port: Int?
    public let pid: Int32?
    public let status: String?
    public let ready: Bool?
}

public struct RouterHealthResponse: Decodable, Sendable {
    public let ready_backends: Int?
    public let fan_control: RouterCoolingInfo
    public let backends: [RouterBackendInfo]?
}

public struct AdminUnloadResponse: Decodable, Sendable {
    public let ready: Bool?
}

public struct AdminRegistryModel: Decodable, Sendable {
    public let id: String?
    public let target: String?
    public let mode: String?
    public let ram: String?
    public let ram_gb: Double?
    public let slot_gib: Int?
    public let max_input_tokens: Int?
    public let max_output_tokens: Int?
    public let blocked: String?
    public let fits: Bool?
    public let target_installed: Bool?
    public let drafter_installed: Bool?
    public let ready: Bool?
}

public struct AdminInstalledModel: Decodable, Sendable {
    public let repo: String?
}

public struct AdminModelsResponse: Decodable, Sendable {
    public let models: [AdminRegistryModel]?
    public let installed: [AdminInstalledModel]?
    public let loaded: String?
}

public struct AdminVerifyResult: Equatable, Sendable {
    public let ok: Bool
    public let summary: String
    public let decodeTps: Double
    public let ttftMs: Double
    public let tokens: Int

    public init(ok: Bool, summary: String, decodeTps: Double = 0, ttftMs: Double = 0, tokens: Int = 0) {
        self.ok = ok
        self.summary = summary
        self.decodeTps = decodeTps
        self.ttftMs = ttftMs
        self.tokens = tokens
    }
}

public struct SseEventData: Decodable, Sendable {
    public let type: String?
    public let done: Int?
    public let processed: Int?
    public let total: Int?
    public let prompt_tokens: Int?
    public let committed: Int?
    public let drafted: Int?
    public let accepted: Int?
    public let ms: Double?
    public let i: Int?
    public let req: String?
}
