import AppKit
import Darwin
import Foundation
import MLXMonitorCore
import Observation

@MainActor
@Observable
final class MonitorStore {
    nonisolated static let primaryPort = 18129
    nonisolated static let primaryLabel = "local.inkling-mlx"
    nonisolated static let defaultModelRepo = "thinkingmachines/Inkling-2-Mini"
    nonisolated static let mlxDsparkBinary = "\(NSHomeDirectory())/.local/share/inkling-mlx/venv/bin/mlx-dspark"
    nonisolated static let baseDataDir = "\(NSHomeDirectory())/.local/share/inkling-mlx"

    private enum LoopMode: Equatable {
        case openHUD
        case loading
        case detailedActive
        case detailedIdle
        case compactHeartbeat
        case stopped
    }

    // MARK: - Observable HUD State (Updated only while HUD is open, or on open)

    private(set) var instances: [ModelInstanceSnapshot] = []
    private(set) var hardware: HardwareSnapshot = HardwareSnapshot()
    private(set) var fanStatus: String = "Checking fan control"
    private(set) var fanDetail: String = ""

    var displayDensity: DisplayDensity {
        didSet {
            if oldValue != displayDensity {
                UserDefaults.standard.set(displayDensity.rawValue, forKey: "mlxMonitor.displayDensity")
                emitMenuBarIfChanged()
                rescheduleLoopIfNeeded()
            }
        }
    }

    var snippetFormat: QuerySnippetFormat {
        didSet {
            if oldValue != snippetFormat {
                UserDefaults.standard.set(snippetFormat.rawValue, forKey: "mlxMonitor.snippetFormat")
            }
        }
    }

    var statusBanner: String?
    var copiedPort: Int?
    var verifyingPort: Int?
    var verifiedPort: Int?
    var modelCatalog: [ModelCatalogEntry] = []
    var isLoadingCatalog: Bool = false

    var isPinned: Bool = false {
        didSet {
            if oldValue != isPinned {
                onPinnedChanged?(isPinned)
            }
        }
    }

    var isPopoverOpen: Bool = false {
        didSet {
            if isPopoverOpen {
                refreshLogin()
                syncHudPropertiesFromLatest()
                rescheduleLoopIfNeeded(forceRestart: true)
                Task { @MainActor [weak self] in
                    await self?.refreshNow(fullDiscovery: true)
                }
            } else {
                rescheduleLoopIfNeeded()
            }
        }
    }

    // MARK: - Background Live State (Ignored by SwiftUI while HUD is closed)

    @ObservationIgnored private var latestInstances: [ModelInstanceSnapshot] = []
    @ObservationIgnored private var latestHardware: HardwareSnapshot = HardwareSnapshot()
    @ObservationIgnored private var latestFanStatus: String = "Checking fan control"
    @ObservationIgnored private var latestFanDetail: String = ""
    @ObservationIgnored private var lastEmittedMenuBar: MenuBarPresentation?

    @ObservationIgnored var onMenuBarChanged: ((MenuBarPresentation) -> Void)?
    @ObservationIgnored var onPinnedChanged: ((Bool) -> Void)?

    @ObservationIgnored private let hardwareSampler = HardwareSampler()
    @ObservationIgnored private let discovery = InstanceDiscovery()
    @ObservationIgnored private var clients: [Int: ServerClient] = [:]
    @ObservationIgnored private var managedPorts: Set<Int> = []
    @ObservationIgnored private var knownProcessesByPort: [Int: DiscoveredProcess] = [:]

    @ObservationIgnored private var processWatchers: [Int32: DispatchSourceProcess] = [:]
    @ObservationIgnored private var memoryPressureSource: DispatchSourceMemoryPressure?
    @ObservationIgnored private var sseDecayWorkItem: DispatchWorkItem?
    @ObservationIgnored private var loopTask: Task<Void, Never>?
    @ObservationIgnored private var currentLoopMode: LoopMode?
    @ObservationIgnored private var started: Bool = false

    private struct PendingLaunch {
        let repo: String
        let slotBytes: UInt64
        let contextWindow: Int
        let startedAt: CFAbsoluteTime
    }

    @ObservationIgnored private var pendingLaunches: [Int: PendingLaunch] = [:]
    @ObservationIgnored private var lastHardwareSampleAt: CFAbsoluteTime = 0
    @ObservationIgnored private var previousSwapUsedBytes: UInt64? = nil
    @ObservationIgnored private var lastSwapGrowthBytes: Int64 = 0
    @ObservationIgnored private var selectedSpawnModelRepo: String = MonitorStore.defaultModelRepo
    @ObservationIgnored private var isRefreshing: Bool = false
    @ObservationIgnored private var pendingRefresh: Bool = false
    @ObservationIgnored private var pendingFullDiscovery: Bool = false
    @ObservationIgnored private var openTickCount: Int = 0
    @ObservationIgnored private var lastFanCheck: CFAbsoluteTime = 0

    init() {
        let saved = UserDefaults.standard.string(forKey: "mlxMonitor.displayDensity")
        self.displayDensity = saved.flatMap(DisplayDensity.init(rawValue:)) ?? .compact
        let savedFmt = UserDefaults.standard.string(forKey: "mlxMonitor.snippetFormat")
        self.snippetFormat = savedFmt.flatMap(QuerySnippetFormat.init(rawValue:)) ?? .curl
    }

    func start() {
        guard !started else { return }
        started = true

        installMemoryPressureWatcher()
        latestHardware = hardwareSampler.sampleMemoryBasic()
        emitMenuBarIfChanged()

        Task { @MainActor [weak self] in
            guard let self else { return }
            await self.refreshNow(fullDiscovery: true)
            self.rescheduleLoopIfNeeded()
        }
    }

    func stop() {
        started = false
        loopTask?.cancel()
        loopTask = nil
        currentLoopMode = nil
        sseDecayWorkItem?.cancel()
        sseDecayWorkItem = nil
        memoryPressureSource?.cancel()
        memoryPressureSource = nil
        for src in processWatchers.values {
            src.cancel()
        }
        processWatchers.removeAll()
        for c in clients.values {
            c.stop()
        }
        clients.removeAll()
    }

    // MARK: - HUD Derived Aggregates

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

    var activeSpawnModelRepo: String {
        if let primary = latestInstances.first(where: { $0.isPrimary }),
           let repo = primary.targetRepo, !repo.isEmpty {
            return repo
        }
        return selectedSpawnModelRepo
    }

    private func admissionDecision(
        for instancesList: [ModelInstanceSnapshot],
        hw: HardwareSnapshot,
        repo: String
    ) -> AdmissionDecision {
        let now = CFAbsoluteTimeGetCurrent()
        let isStale = hw.totalMemoryBytes == 0 || lastHardwareSampleAt == 0 || (now - lastHardwareSampleAt) > 10.0
        let freeBytes = hw.totalMemoryBytes > hw.usedMemoryBytes
            ? (hw.totalMemoryBytes - hw.usedMemoryBytes)
            : 0
        let activeSlots: UInt64 = instancesList.reduce(0) { acc, inst in
            guard inst.state.isReadyLike || inst.state.isLoadingLike else { return acc }
            let sBytes = MemoryAdmission.slotBytes(
                forRepo: inst.targetRepo ?? inst.modelName,
                declaredSlotGiB: inst.slotGiB > 0 ? inst.slotGiB : nil
            )
            return acc &+ sBytes
        }
        let activePorts = Set(instancesList.filter { $0.state.isReadyLike || $0.state.isLoadingLike }.map(\.port))
        let pendingBytes: UInt64 = pendingLaunches.reduce(0) { acc, item in
            guard !activePorts.contains(item.key) else { return acc }
            return acc &+ item.value.slotBytes
        }
        let nextBytes = MemoryAdmission.slotBytes(forRepo: repo)
        return MemoryAdmission.evaluate(
            physicalBytes: hw.totalMemoryBytes,
            freeBytes: freeBytes,
            pressure: hw.memoryPressure,
            swapGrowthBytes: lastSwapGrowthBytes,
            activeSlotBytes: activeSlots,
            pendingSlotBytes: pendingBytes,
            nextSlotBytes: nextBytes,
            isStale: isStale
        )
    }

    var parallelAdmissionDecision: AdmissionDecision {
        admissionDecision(for: instances, hw: hardware, repo: activeSpawnModelRepo)
    }

    var estimatedParallelSlotsRemaining: Int {
        parallelAdmissionDecision.remainingSlots
    }

    var canSafelySpawnParallel: Bool {
        parallelAdmissionDecision.admit
    }

    // MARK: - Non-Observed AppKit Accessors

    var currentMenuBar: MenuBarPresentation {
        MenuBarPresenter.derive(
            instances: latestInstances,
            hardware: latestHardware,
            displayDensity: displayDensity
        )
    }

    var canSafelySpawnParallelLive: Bool {
        admissionDecision(for: latestInstances, hw: latestHardware, repo: activeSpawnModelRepo).admit
    }

    // MARK: - Kernel Event Watchers

    private func installMemoryPressureWatcher() {
        guard memoryPressureSource == nil else { return }
        let src = DispatchSource.makeMemoryPressureSource(
            eventMask: [.normal, .warning, .critical],
            queue: .main
        )
        src.setEventHandler { [weak self] in
            guard let self else { return }
            let basic = self.hardwareSampler.sampleMemoryBasic()
            var updated = self.latestHardware
            updated.totalMemoryBytes = basic.totalMemoryBytes
            updated.usedMemoryBytes = basic.usedMemoryBytes
            updated.appMemoryBytes = basic.appMemoryBytes
            updated.wiredMemoryBytes = basic.wiredMemoryBytes
            updated.compressedMemoryBytes = basic.compressedMemoryBytes
            updated.swapUsedBytes = basic.swapUsedBytes
            updated.swapTotalBytes = basic.swapTotalBytes
            updated.memoryPressure = basic.memoryPressure
            updated.memoryFreePercent = basic.memoryFreePercent
            self.latestHardware = updated
            if self.isPopoverOpen && self.hardware != updated {
                self.hardware = updated
            }
            self.emitMenuBarIfChanged()
        }
        memoryPressureSource = src
        src.resume()
    }

    private func syncProcessWatchers(for instances: [ModelInstanceSnapshot]) {
        let desiredPids = Set(instances.compactMap { ($0.pid ?? 0) > 0 ? $0.pid : nil })
        for pid in Array(processWatchers.keys) where !desiredPids.contains(pid) {
            processWatchers.removeValue(forKey: pid)?.cancel()
        }
        for pid in desiredPids where processWatchers[pid] == nil {
            let src = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .main)
            src.setEventHandler { [weak self] in
                guard let self else { return }
                self.processWatchers.removeValue(forKey: pid)?.cancel()
                Task { @MainActor [weak self] in
                    await self?.refreshNow(fullDiscovery: true)
                }
            }
            processWatchers[pid] = src
            src.resume()
        }
    }

    // MARK: - Event-Driven & Adaptive Scheduling Loop

    private func desiredLoopMode() -> LoopMode {
        if isPopoverOpen {
            return .openHUD
        }
        if latestInstances.contains(where: { $0.state.isLoadingLike }) {
            return .loading
        }
        if !latestInstances.contains(where: { $0.state.isReadyLike }) {
            return .stopped
        }
        if displayDensity == .detailed {
            if latestInstances.contains(where: { $0.state.isActiveInference }) {
                return .detailedActive
            }
            return .detailedIdle
        }
        return .compactHeartbeat
    }

    private func rescheduleLoopIfNeeded(forceRestart: Bool = false) {
        let target = desiredLoopMode()
        if !forceRestart && currentLoopMode == target && loopTask != nil {
            return
        }
        loopTask?.cancel()
        currentLoopMode = target
        openTickCount = 0

        loopTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let mode = self.currentLoopMode ?? .compactHeartbeat
                let delayMs: UInt64
                switch mode {
                case .openHUD: delayMs = 1_000
                case .loading: delayMs = 500
                case .detailedActive: delayMs = 1_500
                case .detailedIdle: delayMs = 4_000
                case .compactHeartbeat: delayMs = 60_000
                case .stopped: delayMs = 10_000
                }
                try? await Task.sleep(nanoseconds: delayMs * 1_000_000)
                if Task.isCancelled { return }

                switch mode {
                case .openHUD:
                    self.openTickCount += 1
                    let runFull = (self.openTickCount % 5 == 0)
                    await self.refreshNow(fullDiscovery: runFull)
                case .loading:
                    await self.refreshNow(fullDiscovery: false)
                case .detailedActive, .detailedIdle:
                    await self.refreshDetailedGpuPctOnly()
                case .compactHeartbeat, .stopped:
                    await self.refreshNow(fullDiscovery: true)
                }
            }
        }
    }

    private func refreshDetailedGpuPctOnly() async {
        let gpuPct = await Task.detached(priority: .utility) { [hardwareSampler] in
            hardwareSampler.sampleGpuPctOnly()
        }.value
        latestHardware.gpuDevicePct = gpuPct
        emitMenuBarIfChanged()
    }

    // MARK: - Single-Flight Refresh Engine

    func refreshNow(fullDiscovery: Bool = false) async {
        if isRefreshing {
            pendingRefresh = true
            if fullDiscovery {
                pendingFullDiscovery = true
            }
            return
        }
        isRefreshing = true
        defer {
            isRefreshing = false
        }

        var nextFull = fullDiscovery
        repeat {
            pendingRefresh = false
            let runFull = nextFull || pendingFullDiscovery
            pendingFullDiscovery = false
            nextFull = false

            await performRefreshPass(fullDiscovery: runFull)
        } while pendingRefresh
    }

    private func performRefreshPass(fullDiscovery: Bool) async {
        let needFullHw = isPopoverOpen
        let needGpuPct = !needFullHw && (displayDensity == .detailed)
        let needBasicMem = !needFullHw && (latestHardware.totalMemoryBytes == 0 || fullDiscovery)

        let hwTask: Task<HardwareSnapshot, Never>?
        if needFullHw {
            hwTask = Task.detached(priority: .utility) { [hardwareSampler] in
                hardwareSampler.sampleFull()
            }
        } else if needGpuPct || needBasicMem {
            hwTask = Task.detached(priority: .utility) { [hardwareSampler, needGpuPct] in
                var s = hardwareSampler.sampleMemoryBasic()
                if needGpuPct {
                    s.gpuDevicePct = hardwareSampler.sampleGpuPctOnly()
                }
                return s
            }
        } else {
            hwTask = nil
        }

        // Process discovery: full proc_listallpids scan ONLY when requested; O(1) proc_pid_rusage otherwise.
        if fullDiscovery || knownProcessesByPort.isEmpty {
            let discovered = await Task.detached(priority: .utility) { [discovery] in
                discovery.discover()
            }.value
            var nextMap: [Int: DiscoveredProcess] = [:]
            for p in discovered {
                nextMap[p.port] = p
            }
            knownProcessesByPort = nextMap
        } else {
            let currentPids = Array(knownProcessesByPort.values)
            let updatedMap = await Task.detached(priority: .utility) { () -> [Int: DiscoveredProcess] in
                var next: [Int: DiscoveredProcess] = [:]
                for proc in currentPids where InstanceDiscovery.isProcessAlive(pid: proc.pid) {
                    next[proc.port] = DiscoveredProcess(
                        pid: proc.pid,
                        port: proc.port,
                        modelHint: proc.modelHint,
                        modeHint: proc.modeHint,
                        footprintBytes: InstanceDiscovery.readPhysicalFootprint(pid: proc.pid),
                        isListening: proc.isListening
                    )
                }
                return next
            }.value
            knownProcessesByPort = updatedMap
        }

        // Always keep primary port tracked so user can restart it if stopped
        var allPorts = Set(knownProcessesByPort.keys)
        allPorts.insert(Self.primaryPort)
        let sortedPorts = allPorts.sorted()

        for existingPort in Array(clients.keys) where !allPorts.contains(existingPort) {
            clients[existingPort]?.stop()
            clients.removeValue(forKey: existingPort)
            managedPorts.remove(existingPort)
        }

        for port in sortedPorts where clients[port] == nil {
            let client = ServerClient(port: port)
            client.onLiveMetricsTick = { [weak self] livePort in
                self?.handleFastLiveUpdate(port: livePort)
            }
            client.onStreamDisconnected = { [weak self] _ in
                Task { @MainActor [weak self] in
                    await self?.refreshNow(fullDiscovery: true)
                }
            }
            clients[port] = client
        }

        let prevByPort = Dictionary(uniqueKeysWithValues: latestInstances.map { ($0.port, $0) })
        let includeMetricsDefault = isPopoverOpen || fullDiscovery

        var polled: [ModelInstanceSnapshot] = []
        await withTaskGroup(of: ModelInstanceSnapshot?.self) { group in
            for port in sortedPorts {
                guard let client = clients[port] else { continue }
                let proc = knownProcessesByPort[port]
                let isPrimary = (port == Self.primaryPort)
                let managed = managedPorts.contains(port)
                let prev = prevByPort[port]
                let fetchMetrics = includeMetricsDefault || !(prev?.state.isReadyLike ?? false)
                group.addTask {
                    await client.poll(
                        discovered: proc,
                        isPrimary: isPrimary,
                        managedByApp: managed,
                        includeMetrics: fetchMetrics
                    )
                }
            }
            for await snap in group {
                if let snap { polled.append(snap) }
            }
        }
        polled.sort { $0.port < $1.port }

        if let hwTask {
            let newHw = await hwTask.value
            if let prevSwap = previousSwapUsedBytes {
                lastSwapGrowthBytes = newHw.swapUsedBytes >= prevSwap
                    ? Int64(newHw.swapUsedBytes - prevSwap)
                    : -Int64(prevSwap - newHw.swapUsedBytes)
            } else {
                lastSwapGrowthBytes = 0
            }
            previousSwapUsedBytes = newHw.swapUsedBytes
            lastHardwareSampleAt = CFAbsoluteTimeGetCurrent()
            latestHardware = newHw
        }
        latestInstances = polled
        let nowTs = CFAbsoluteTimeGetCurrent()
        for port in Array(pendingLaunches.keys) {
            let settled = polled.first(where: { $0.port == port }).map { snap -> Bool in
                if snap.state.isReadyLike { return true }
                if case .error = snap.state { return true }
                return false
            } ?? false
            let expired = pendingLaunches[port].map { (nowTs - $0.startedAt) > 180.0 } ?? true
            if settled || expired {
                pendingLaunches.removeValue(forKey: port)
            }
        }
        if let primary = polled.first(where: { $0.isPrimary }),
           let repo = primary.targetRepo, !repo.isEmpty {
            selectedSpawnModelRepo = repo
        }
        syncProcessWatchers(for: polled)

        if isPopoverOpen {
            let now = CFAbsoluteTimeGetCurrent()
            if (now - lastFanCheck) >= 2.0 {
                lastFanCheck = now
                let fan = await ServerClient.fetchRouterFanStatus()
                readySlots = fan.readySlots
                latestFanStatus = fan.status
                latestFanDetail = fan.detail
            }
            syncHudPropertiesFromLatest()
        }

        emitMenuBarIfChanged()
        rescheduleLoopIfNeeded()
    }

    // MARK: - Fast Zero-Syscall SSE Path

    private func handleFastLiveUpdate(port: Int) {
        guard let client = clients[port],
              let idx = latestInstances.firstIndex(where: { $0.port == port }) else {
            return
        }
        client.applyLiveState(to: &latestInstances[idx], recordHistory: true)
        if isPopoverOpen && instances != latestInstances {
            instances = latestInstances
        }
        emitMenuBarIfChanged()
        rescheduleLoopIfNeeded()
        scheduleSseDecayReset()
    }

    private func scheduleSseDecayReset() {
        sseDecayWorkItem?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            var changed = false
            for idx in self.latestInstances.indices {
                if let client = self.clients[self.latestInstances[idx].port],
                   self.latestInstances[idx].state.isReadyLike
                {
                    let before = self.latestInstances[idx]
                    client.applyLiveState(to: &self.latestInstances[idx], recordHistory: false)
                    if self.latestInstances[idx] != before {
                        changed = true
                    }
                }
            }
            if changed && self.isPopoverOpen && self.instances != self.latestInstances {
                self.instances = self.latestInstances
            }
            self.emitMenuBarIfChanged()
            Task { @MainActor [weak self] in
                await self?.refreshNow(fullDiscovery: false)
                self?.rescheduleLoopIfNeeded()
            }
        }
        sseDecayWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.4, execute: work)
    }

    private func syncHudPropertiesFromLatest() {
        if hardware != latestHardware {
            hardware = latestHardware
        }
        if instances != latestInstances {
            instances = latestInstances
        }
        if fanStatus != latestFanStatus {
            fanStatus = latestFanStatus
        }
        if fanDetail != latestFanDetail {
            fanDetail = latestFanDetail
        }
    }

    private func emitMenuBarIfChanged() {
        let next = currentMenuBar
        if next != lastEmittedMenuBar {
            lastEmittedMenuBar = next
            onMenuBarChanged?(next)
        }
    }

    // MARK: - Quick Controls

    private(set) var changingService = false
    private(set) var loginEnabled = false
    private(set) var readySlots: Int?
    private(set) var runningDoctor = false

    func connectServices() {
        Task {
            let manager = LocalProcess.services
            let failed = await Task.detached(priority: .utility) {
                LocalService.allCases.filter { service in
                    guard manager.installed(service) else { return false }
                    do { try manager.perform(.start, on: service); return false }
                    catch { return true }
                }
            }.value
            if !failed.isEmpty { showBanner("Check the service logs in Settings.") }
            await refreshNow(fullDiscovery: true)
        }
    }

    func refreshLogin() {
        Task {
            if let enabled = await Task.detached(operation: {
                try? LocalProcess.services.loginEnabled()
            }).value { loginEnabled = enabled }
        }
    }

    func setLogin(_ enabled: Bool) {
        Task {
            do {
                try await Task.detached { try LocalProcess.services.setLogin(enabled) }.value
                loginEnabled = enabled
            } catch { showBanner("Could not change Launch at Login.") }
        }
    }

    func control(_ action: ServiceAction, _ service: LocalService) {
        guard !changingService else { return }
        changingService = true
        Task {
            defer { changingService = false }
            do {
                try await Task.detached { try LocalProcess.services.perform(action, on: service) }.value
                showBanner("\(service.rawValue) · \(action.rawValue) request accepted")
            } catch { showBanner("\(service.rawValue) · \(action.rawValue) failed. Check the log.") }
            lastFanCheck = 0
            await refreshNow(fullDiscovery: true)
        }
    }

    func runDoctor() {
        guard !runningDoctor else { return }
        runningDoctor = true
        let base = Self.baseDataDir
        let url = URL(fileURLWithPath: base + "/doctor.txt")
        Task {
            defer { runningDoctor = false }
            do {
                _ = try await Task.detached(priority: .utility) {
                    try LocalProcess.output(base + "/bin/mlx-dspark-doctor", [], report: url)
                }.value
                NSWorkspace.shared.open(url)
            } catch { showBanner("Could not run mlx-dspark-doctor.") }
        }
    }

    func restartPrimary() { control(.restart, .worker) }
    func startPrimary() { control(.start, .worker) }

    func unloadInstance(port: Int) {
        guard let client = clients[port] else { return }
        showBanner("Unloading model on :\(port)…")
        Task {
            let ok = await client.unloadModel()
            await self.refreshNow(fullDiscovery: false)
            self.showBanner(ok ? "Unloaded :\(port) (RAM freed)" : "Unload failed on :\(port)")
        }
    }

    func reloadInstance(port: Int, modelRepo: String = MonitorStore.defaultModelRepo, mode: String = "dflash") {
        guard let client = clients[port] else { return }
        let short = modelRepo.components(separatedBy: "/").last ?? modelRepo
        showBanner("Loading \(short) on :\(port)…")
        Task {
            // Trigger rapid /health polling while /admin/load runs in background so download progress bar animates
            let pollKick = Task {
                for _ in 0..<4 {
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    await self.refreshNow(fullDiscovery: false)
                }
            }
            let res = await client.reloadModel(modelRepo, mode: mode)
            pollKick.cancel()
            await self.refreshNow(fullDiscovery: true)
            if res.ok {
                self.showBanner("Loaded \(short) on :\(port)")
            } else {
                self.showBanner("Load failed: \(res.error ?? "check server.log")")
            }
        }
    }

    func cancelLoad(port: Int) {
        guard let client = clients[port] else { return }
        showBanner("Cancelling load on :\(port)…")
        Task {
            let ok = await client.cancelModelLoad()
            await self.refreshNow(fullDiscovery: false)
            self.showBanner(ok ? "Load cancelled on :\(port)" : "Cancel request failed")
        }
    }

    func refreshModelCatalog(port: Int) {
        let totalGB = Double(latestHardware.totalMemoryBytes) / 1_073_741_824.0
        let loadedName = latestInstances.first(where: { $0.port == port })?.modelName
        if modelCatalog.isEmpty {
            modelCatalog = ModelCatalogBuilder.build(from: nil, loadedModelName: loadedName, totalRamGB: totalGB)
        }
        guard let client = clients[port] else { return }
        isLoadingCatalog = true
        Task {
            let resp = await client.fetchModelCatalog()
            self.modelCatalog = ModelCatalogBuilder.build(
                from: resp,
                loadedModelName: loadedName,
                totalRamGB: totalGB
            )
            self.isLoadingCatalog = false
        }
    }

    func verifyInstance(port: Int) {
        guard verifyingPort == nil,
              let client = clients[port],
              let inst = latestInstances.first(where: { $0.port == port }) else { return }
        verifyingPort = port
        showBanner("Verifying \(inst.modelName) on :\(port)…")
        let turboLabel: String? = inst.turboPrecision.map { prec in
            inst.megaMoe ? "Turbo v3 \(prec)" : prec
        }
        Task {
            let res = await client.runLiveVerification(modelName: inst.modelName, turboLabel: turboLabel)
            self.verifyingPort = nil
            await self.refreshNow(fullDiscovery: false)
            if res.ok {
                self.verifiedPort = port
                self.showBanner(res.summary)
                Task {
                    try? await Task.sleep(nanoseconds: 2_500_000_000)
                    if self.verifiedPort == port {
                        self.verifiedPort = nil
                    }
                }
            } else {
                self.showBanner(res.summary)
            }
        }
    }

    func spawnParallelInstance(modelRepo: String? = nil, contextWindow: Int? = nil) {
        guard FileManager.default.isExecutableFile(atPath: Self.mlxDsparkBinary) else {
            showBanner("mlx-dspark binary not found")
            return
        }
        let repo = (modelRepo?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap {
            $0.isEmpty ? nil : $0
        } ?? activeSpawnModelRepo
        let decision = admissionDecision(for: latestInstances, hw: latestHardware, repo: repo)
        guard decision.admit else {
            showBanner("Blocked parallel launch: \(decision.reason ?? "insufficient memory headroom")")
            return
        }
        let ctxWindow = MemoryAdmission.defaultContextWindow(forRepo: repo, declaredMaxInput: contextWindow)
        let prefixRungs = repo.lowercased().contains("qwen4") ? "4096" : "2048"
        let slotBytes = MemoryAdmission.slotBytes(forRepo: repo)

        let usedPorts = Set(latestInstances.map(\.port)).union(pendingLaunches.keys)
        var nextPort = 18130
        while usedPorts.contains(nextPort) && nextPort < 18160 {
            nextPort += 1
        }
        guard nextPort < 18160 else {
            showBanner("No free parallel port available")
            return
        }
        pendingLaunches[nextPort] = PendingLaunch(
            repo: repo,
            slotBytes: slotBytes,
            contextWindow: ctxWindow,
            startedAt: CFAbsoluteTimeGetCurrent()
        )

        let logPath = "\(Self.baseDataDir)/server-\(nextPort).log"
        FileManager.default.createFile(atPath: logPath, contents: nil)
        let logHandle = FileHandle(forWritingAtPath: logPath)
        logHandle?.seekToEndOfFile()

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: Self.mlxDsparkBinary)
        proc.arguments = [
            "serve",
            "--model", repo,
            "--mode", "dflash",
            "--host", "127.0.0.1",
            "--port", String(nextPort),
            "--context-window", String(ctxWindow),
            "--prefix-cache-rungs", prefixRungs,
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

        let shortName = repo.components(separatedBy: "/").last ?? repo
        do {
            try proc.run()
            managedPorts.insert(nextPort)
            selectedSpawnModelRepo = repo
            showBanner("Spawning parallel \(shortName) on :\(nextPort) (\(ctxWindow / 1024)K ctx)…")
            Task {
                try? await Task.sleep(nanoseconds: 400_000_000)
                await self.refreshNow(fullDiscovery: true)
            }
        } catch {
            pendingLaunches.removeValue(forKey: nextPort)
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
            await self.refreshNow(fullDiscovery: true)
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

    func copyQuerySnippet(port: Int, model: String, format: QuerySnippetFormat? = nil) {
        let fmt = format ?? snippetFormat
        if let format {
            snippetFormat = format
        }
        let text = fmt.snippet(port: port, model: model)
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        copiedPort = port
        Task {
            try? await Task.sleep(nanoseconds: 1_800_000_000)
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

}
