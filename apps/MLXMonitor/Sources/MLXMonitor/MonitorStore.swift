import Foundation
import AppKit
import Combine

@MainActor
final class MonitorStore: ObservableObject {
    nonisolated static let primaryPort = 18129
    nonisolated static let primaryLabel = "local.inkling-mlx"
    nonisolated static let defaultModelRepo = "thinkingmachines/Inkling-2-Mini"
    nonisolated static let mlxDsparkBinary = "\(NSHomeDirectory())/.local/share/inkling-mlx/venv/bin/mlx-dspark"
    nonisolated static let baseDataDir = "\(NSHomeDirectory())/.local/share/inkling-mlx"

    @Published var instances: [ModelInstanceSnapshot] = []
    @Published var hardware: HardwareSnapshot = HardwareSnapshot()
    @Published var displayDensity: DisplayDensity {
        didSet {
            UserDefaults.standard.set(displayDensity.rawValue, forKey: "mlxMonitor.displayDensity")
            onStatusBarNeedsResize?()
        }
    }
    @Published var statusBanner: String?
    @Published var copiedPort: Int?
    @Published var isPinned: Bool = false {
        didSet {
            onPinnedChanged?(isPinned)
        }
    }
    @Published var isPopoverOpen: Bool = false {
        didSet {
            if isPopoverOpen {
                Task { await self.refreshNow() }
            }
        }
    }

    var onStatusBarNeedsResize: (() -> Void)?
    var onPinnedChanged: ((Bool) -> Void)?

    private let hardwareSampler = HardwareSampler()
    private let discovery = InstanceDiscovery()
    private var clients: [Int: ServerClient] = [:]
    private var managedPorts: Set<Int> = []
    private var loopTask: Task<Void, Never>?
    private var lastLiveTrigger: CFAbsoluteTime = 0
    private var lastBarLayoutSignature: String = ""

    init() {
        let saved = UserDefaults.standard.string(forKey: "mlxMonitor.displayDensity")
        self.displayDensity = saved.flatMap(DisplayDensity.init(rawValue:)) ?? .compact
    }

    func start() {
        guard loopTask == nil else { return }
        loopTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.refreshNow()
                let intervalMs = self.nextPollIntervalMs()
                try? await Task.sleep(nanoseconds: UInt64(intervalMs) * 1_000_000)
            }
        }
    }

    func stop() {
        loopTask?.cancel()
        loopTask = nil
        for c in clients.values { c.stop() }
        clients.removeAll()
    }

    // MARK: - Derived Aggregates

    var readyInstances: [ModelInstanceSnapshot] {
        instances.filter { $0.state.isReadyLike }
    }

    var loadingInstances: [ModelInstanceSnapshot] {
        instances.filter { $0.state.isLoadingLike }
    }

    var activeInstances: [ModelInstanceSnapshot] {
        instances.filter { $0.state.isActiveInference }
    }

    var aggregateLiveTps: Double {
        instances.reduce(0.0) { $0 + $1.liveTps }
    }

    var totalActiveStreams: Int {
        instances.reduce(0) { acc, inst in
            acc + max(inst.activeRequests, inst.activeStreamIds)
        }
    }

    var totalMlxMemoryBytes: UInt64 {
        instances.reduce(0) { $0 + $1.effectiveMemoryBytes }
    }

    var freeMemoryBytes: UInt64 {
        hardware.totalMemoryBytes > hardware.usedMemoryBytes
            ? (hardware.totalMemoryBytes - hardware.usedMemoryBytes)
            : 0
    }

    var estimatedParallelSlotsRemaining: Int {
        guard hardware.memoryPressure == .normal else { return 0 }
        let bytesPerSlot: UInt64 = 24 * 1_073_741_824
        guard freeMemoryBytes >= 26 * 1_073_741_824 else { return 0 }
        return max(1, Int((freeMemoryBytes - 2 * 1_073_741_824) / bytesPerSlot))
    }

    var canSafelySpawnParallel: Bool {
        // Require at least ~26 GB headroom for another Inkling-2-Mini (~22.4 GB active)
        return freeMemoryBytes >= 26 * 1_073_741_824 && hardware.memoryPressure == .normal
    }

    // MARK: - Polling Cycle

    private func nextPollIntervalMs() -> Int {
        if !loadingInstances.isEmpty { return 500 }
        if !activeInstances.isEmpty { return 750 }
        if isPopoverOpen { return 1000 }
        return 2500
    }

    func refreshNow() async {
        // 1. Sample hardware & processes off the main thread
        let hwSnap = await Task.detached(priority: .utility) { [hardwareSampler] in
            hardwareSampler.sample()
        }.value
        let discovered = await Task.detached(priority: .utility) { [discovery] in
            discovery.discover()
        }.value

        var discoveredByPort: [Int: DiscoveredProcess] = [:]
        for p in discovered {
            discoveredByPort[p.port] = p
        }

        // Always keep primary port tracked so user can restart it if stopped
        var allPorts = Set(discoveredByPort.keys)
        allPorts.insert(Self.primaryPort)
        let sortedPorts = allPorts.sorted()

        // Clean up clients for vanished non-primary ports
        for existingPort in Array(clients.keys) where !allPorts.contains(existingPort) {
            clients[existingPort]?.stop()
            clients.removeValue(forKey: existingPort)
            managedPorts.remove(existingPort)
        }

        // Ensure client per port
        for port in sortedPorts {
            if clients[port] == nil {
                let client = ServerClient(port: port)
                client.onLiveEvent = { [weak self] in
                    guard let self else { return }
                    let now = CFAbsoluteTimeGetCurrent()
                    // Throttle live SSE-driven UI refreshes to ~4 Hz
                    if now - self.lastLiveTrigger >= 0.25 {
                        self.lastLiveTrigger = now
                        Task { @MainActor in
                            await self.refreshNow()
                        }
                    }
                }
                clients[port] = client
            }
        }

        // Poll all ports concurrently
        var polled: [ModelInstanceSnapshot] = []
        await withTaskGroup(of: ModelInstanceSnapshot?.self) { group in
            for port in sortedPorts {
                guard let client = clients[port] else { continue }
                let proc = discoveredByPort[port]
                let isPrimary = (port == Self.primaryPort)
                let managed = managedPorts.contains(port)
                group.addTask {
                    await client.poll(discovered: proc, isPrimary: isPrimary, managedByApp: managed)
                }
            }
            for await snap in group {
                if let snap { polled.append(snap) }
            }
        }

        polled.sort { $0.port < $1.port }

        self.hardware = hwSnap
        self.instances = polled

        let sig = computeStatusBarSignature()
        if sig != lastBarLayoutSignature {
            lastBarLayoutSignature = sig
            onStatusBarNeedsResize?()
        }
    }

    private func computeStatusBarSignature() -> String {
        let loadTag = loadingInstances.first.map { "\(Int(($0.effectiveLoadPercent * 100).rounded()))" } ?? ""
        let tpsTag = aggregateLiveTps > 0.5 ? String(format: "%.1f", aggregateLiveTps) : "0"
        let memTag = ByteFormatter.gbShort(totalMlxMemoryBytes)
        let detailTag = displayDensity == .detailed
            ? "|g\(Int(hardware.gpuDevicePct.rounded()))"
            : ""
        return "\(displayDensity.rawValue)|r\(readyInstances.count)|l\(loadingInstances.count)|m\(memTag)|\(loadTag)|t\(tpsTag)\(detailTag)"
    }

    // MARK: - Quick Controls

    func restartPrimary() {
        showBanner("Restarting local.inkling-mlx (:18129)…")
        let uid = getuid()
        runDetachedProcess(
            executable: "/bin/launchctl",
            arguments: ["kickstart", "-k", "gui/\(uid)/\(Self.primaryLabel)"]
        )
        Task {
            try? await Task.sleep(nanoseconds: 350_000_000)
            await self.refreshNow()
        }
    }

    func startPrimary() {
        showBanner("Starting local.inkling-mlx (:18129)…")
        let uid = getuid()
        runDetachedProcess(
            executable: "/bin/launchctl",
            arguments: ["kickstart", "gui/\(uid)/\(Self.primaryLabel)"]
        )
        Task {
            try? await Task.sleep(nanoseconds: 500_000_000)
            await self.refreshNow()
        }
    }

    func unloadInstance(port: Int) {
        guard let client = clients[port] else { return }
        showBanner("Unloading model on :\(port)…")
        Task {
            let ok = await client.unloadModel()
            await self.refreshNow()
            self.showBanner(ok ? "Unloaded :\(port) (RAM freed)" : "Unload failed on :\(port)")
        }
    }

    func reloadInstance(port: Int, modelRepo: String = MonitorStore.defaultModelRepo) {
        guard let client = clients[port] else { return }
        showBanner("Loading \(modelRepo.components(separatedBy: "/").last ?? modelRepo) on :\(port)…")
        Task {
            let ok = await client.reloadModel(modelRepo, mode: "dflash")
            await self.refreshNow()
            if !ok {
                self.showBanner("Reload failed on :\(port)")
            }
        }
    }

    func spawnParallelInstance() {
        guard FileManager.default.isExecutableFile(atPath: Self.mlxDsparkBinary) else {
            showBanner("mlx-dspark binary not found")
            return
        }
        guard canSafelySpawnParallel else {
            showBanner("Low RAM headroom — need ≥26 GB free to spawn Inkling-2-Mini")
            return
        }

        let usedPorts = Set(instances.map { $0.port })
        var nextPort = 18130
        while usedPorts.contains(nextPort) && nextPort < 18160 {
            nextPort += 1
        }

        let logPath = "\(Self.baseDataDir)/server-\(nextPort).log"
        FileManager.default.createFile(atPath: logPath, contents: nil)
        let logHandle = FileHandle(forWritingAtPath: logPath)
        logHandle?.seekToEndOfFile()

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: Self.mlxDsparkBinary)
        proc.arguments = [
            "serve",
            "--model", Self.defaultModelRepo,
            "--mode", "dflash",
            "--host", "127.0.0.1",
            "--port", String(nextPort),
            "--context-window", "65536",
            "--prefix-cache-rungs", "2048",
            "--max-batch", "1",
            "--reasoning-effort", "high"
        ]
        var env = ProcessInfo.processInfo.environment
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        proc.environment = env
        proc.currentDirectoryURL = URL(fileURLWithPath: Self.baseDataDir)
        if let logHandle {
            proc.standardOutput = logHandle
            proc.standardError = logHandle
        }

        do {
            try proc.run()
            managedPorts.insert(nextPort)
            showBanner("Spawning parallel Inkling-2-Mini on :\(nextPort)…")
            Task {
                try? await Task.sleep(nanoseconds: 400_000_000)
                await self.refreshNow()
            }
        } catch {
            showBanner("Failed to spawn :\(nextPort): \(error.localizedDescription)")
        }
    }

    func stopParallelInstance(port: Int, pid: Int32?) {
        guard port != Self.primaryPort, let pid, pid > 0 else { return }
        kill(pid, SIGTERM)
        managedPorts.remove(port)
        showBanner("Stopping instance on :\(port) (PID \(pid))…")
        Task {
            try? await Task.sleep(nanoseconds: 600_000_000)
            await self.refreshNow()
        }
    }

    func openLog(path: String) {
        let url = URL(fileURLWithPath: path)
        if FileManager.default.fileExists(atPath: path) {
            if let consoleURL = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.apple.Console") {
                NSWorkspace.shared.open([url], withApplicationAt: consoleURL, configuration: NSWorkspace.OpenConfiguration())
            } else {
                NSWorkspace.shared.open(url)
            }
        } else {
            showBanner("Log file not found yet")
        }
    }

    func copyBaseURL(port: Int) {
        let urlString = "http://127.0.0.1:\(port)/v1"
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(urlString, forType: .string)
        copiedPort = port
        Task {
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            if self.copiedPort == port {
                self.copiedPort = nil
            }
        }
    }

    private func showBanner(_ message: String) {
        statusBanner = message
        Task {
            try? await Task.sleep(nanoseconds: 3_500_000_000)
            if self.statusBanner == message {
                self.statusBanner = nil
            }
        }
    }

    private func runDetachedProcess(executable: String, arguments: [String]) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: executable)
        p.arguments = arguments
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        try? p.run()
    }
}
