import Foundation
import IOKit
import Darwin

/// Zero-sudo Apple Silicon GPU + Unified Memory sampler using:
/// - Public IOKit `IOAccelerator` `PerformanceStatistics` (Device / Renderer / Tiler %, GPU alloc)
/// - Mach `host_statistics64` + `sysctl` (`hw.memsize`, `vm.swapusage`, memory pressure)
/// - Optional rootless `libIOReport.dylib` (`Energy Model` -> GPU Watts, `GPU Stats/GPUPH` + `pmgr` DVFS -> MHz)
final class HardwareSampler {
    private let chipName: String
    private let totalMemoryBytes: UInt64
    private var gpuHistory: [Double] = Array(repeating: 0, count: 40)
    private var gpuPowerHistory: [Double] = Array(repeating: 0, count: 40)
    private let ioReport: IOReportGPUReader?

    init() {
        self.chipName = HardwareSampler.sysctlString("machdep.cpu.brand_string") ?? "Apple Silicon"
        self.totalMemoryBytes = HardwareSampler.sysctlUInt64("hw.memsize") ?? 0
        self.ioReport = IOReportGPUReader()
    }

    func sample() -> HardwareSnapshot {
        var snap = HardwareSnapshot()
        snap.chipName = chipName
        snap.totalMemoryBytes = totalMemoryBytes
        snap.thermalState = ThermalLevel(ProcessInfo.processInfo.thermalState)

        // 1. IOKit IOAccelerator PerformanceStatistics (public, zero-sudo)
        let accel = readIOAccelerator()
        snap.gpuDevicePct = accel.devicePct
        snap.gpuRendererPct = accel.rendererPct
        snap.gpuTilerPct = accel.tilerPct
        snap.gpuAllocBytes = accel.allocBytes
        snap.gpuInUseBytes = accel.inUseBytes

        // 2. Optional rootless IOReport (GPU Watts + active MHz)
        if let rep = ioReport?.sample() {
            snap.gpuPowerWatts = rep.watts
            snap.gpuFreqMHz = rep.freqMHz
            // When IOAccelerator lags slightly behind bursty Metal compute, blend max if active
            if let activePct = rep.activePct, activePct > snap.gpuDevicePct, snap.gpuDevicePct < 5 {
                snap.gpuDevicePct = activePct
            }
        }

        gpuHistory.append(snap.gpuDevicePct)
        if gpuHistory.count > 40 {
            gpuHistory.removeFirst(gpuHistory.count - 40)
        }
        snap.gpuHistory = gpuHistory

        gpuPowerHistory.append(snap.gpuPowerWatts ?? 0)
        if gpuPowerHistory.count > 40 {
            gpuPowerHistory.removeFirst(gpuPowerHistory.count - 40)
        }
        snap.gpuPowerHistory = gpuPowerHistory

        // 3. Mach VM unified memory statistics
        let vm = readVMStats()
        snap.appMemoryBytes = vm.appBytes
        snap.wiredMemoryBytes = vm.wiredBytes
        snap.compressedMemoryBytes = vm.compressedBytes
        snap.usedMemoryBytes = vm.usedBytes

        // 4. Swap & macOS memory pressure
        let swap = readSwapUsage()
        snap.swapUsedBytes = swap.used
        snap.swapTotalBytes = swap.total
        snap.memoryFreePercent = Int(HardwareSampler.sysctlInt32("kern.memorystatus_level") ?? 100)
        switch HardwareSampler.sysctlInt32("kern.memorystatus_vm_pressure_level") {
        case 1: snap.memoryPressure = .normal
        case 2: snap.memoryPressure = .warn
        case 4: snap.memoryPressure = .critical
        default: snap.memoryPressure = .unknown
        }

        return snap
    }

    // MARK: - IOAccelerator

    private struct AccelStats {
        var devicePct: Double = 0
        var rendererPct: Double = 0
        var tilerPct: Double = 0
        var allocBytes: UInt64 = 0
        var inUseBytes: UInt64 = 0
    }

    private func readIOAccelerator() -> AccelStats {
        var out = AccelStats()
        guard let matching = IOServiceMatching("IOAccelerator") else { return out }
        var iter: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter) == KERN_SUCCESS else {
            return out
        }
        defer { IOObjectRelease(iter) }

        var service = IOIteratorNext(iter)
        while service != 0 {
            defer {
                IOObjectRelease(service)
                service = IOIteratorNext(iter)
            }
            var propsRef: Unmanaged<CFMutableDictionary>?
            if IORegistryEntryCreateCFProperties(service, &propsRef, kCFAllocatorDefault, 0) == KERN_SUCCESS,
               let dict = propsRef?.takeRetainedValue() as? [String: Any],
               let perf = dict["PerformanceStatistics"] as? [String: Any] {
                if let v = (perf["Device Utilization %"] as? NSNumber)?.doubleValue {
                    out.devicePct = max(out.devicePct, min(100, max(0, v)))
                }
                if let v = (perf["Renderer Utilization %"] as? NSNumber)?.doubleValue {
                    out.rendererPct = max(out.rendererPct, min(100, max(0, v)))
                }
                if let v = (perf["Tiler Utilization %"] as? NSNumber)?.doubleValue {
                    out.tilerPct = max(out.tilerPct, min(100, max(0, v)))
                }
                if let v = (perf["Alloc system memory"] as? NSNumber)?.uint64Value {
                    out.allocBytes = max(out.allocBytes, v)
                }
                if let v = (perf["In use system memory"] as? NSNumber)?.uint64Value {
                    out.inUseBytes = max(out.inUseBytes, v)
                }
            }
        }
        return out
    }

    // MARK: - Mach VM & Sysctl

    private struct VMStats {
        var appBytes: UInt64 = 0
        var wiredBytes: UInt64 = 0
        var compressedBytes: UInt64 = 0
        var usedBytes: UInt64 = 0
    }

    private func readVMStats() -> VMStats {
        var stats = vm_statistics64()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride
        )
        let host = mach_host_self()
        let kr = withUnsafeMutablePointer(to: &stats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                host_statistics64(host, HOST_VM_INFO64, intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return VMStats() }
        let pageSize = UInt64(vm_kernel_page_size)
        let internalPages = UInt64(stats.internal_page_count)
        let purgeablePages = UInt64(stats.purgeable_count)
        let appPages = internalPages > purgeablePages ? (internalPages - purgeablePages) : 0
        let wiredPages = UInt64(stats.wire_count)
        let compressedPages = UInt64(stats.compressor_page_count)

        let appBytes = appPages * pageSize
        let wiredBytes = wiredPages * pageSize
        let compressedBytes = compressedPages * pageSize
        return VMStats(
            appBytes: appBytes,
            wiredBytes: wiredBytes,
            compressedBytes: compressedBytes,
            usedBytes: appBytes + wiredBytes + compressedBytes
        )
    }

    private func readSwapUsage() -> (used: UInt64, total: UInt64) {
        var xsw = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        let res = sysctlbyname("vm.swapusage", &xsw, &size, nil, 0)
        guard res == 0 else { return (0, 0) }
        return (xsw.xsu_used, xsw.xsu_total)
    }

    static func sysctlString(_ name: String) -> String? {
        var size: size_t = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return nil }
        return String(cString: buf)
    }

    static func sysctlUInt64(_ name: String) -> UInt64? {
        var val: UInt64 = 0
        var size = MemoryLayout<UInt64>.size
        guard sysctlbyname(name, &val, &size, nil, 0) == 0 else { return nil }
        return val
    }

    static func sysctlInt32(_ name: String) -> Int32? {
        var val: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &val, &size, nil, 0) == 0 else { return nil }
        return val
    }
}

// MARK: - Rootless IOReport GPU Power & Frequency Reader

private final class IOReportGPUReader {
    struct Sample {
        var watts: Double?
        var freqMHz: Double?
        var activePct: Double?
    }

    private typealias CopyChannelsInGroupFn = @convention(c) (CFString?, CFString?, UInt64, UInt64, UInt64) -> Unmanaged<CFMutableDictionary>?
    private typealias MergeChannelsFn = @convention(c) (CFMutableDictionary, CFMutableDictionary, CFTypeRef?) -> Void
    private typealias CreateSubscriptionFn = @convention(c) (UnsafeMutableRawPointer?, CFMutableDictionary, UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>, UInt64, CFTypeRef?) -> UnsafeMutableRawPointer?
    private typealias CreateSamplesFn = @convention(c) (UnsafeMutableRawPointer, CFMutableDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias CreateSamplesDeltaFn = @convention(c) (CFDictionary, CFDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias GetStringFn = @convention(c) (CFDictionary) -> Unmanaged<CFString>?
    private typealias SimpleIntFn = @convention(c) (CFDictionary, Int32) -> Int64
    private typealias StateCountFn = @convention(c) (CFDictionary) -> Int32
    private typealias StateNameFn = @convention(c) (CFDictionary, Int32) -> Unmanaged<CFString>?
    private typealias StateResFn = @convention(c) (CFDictionary, Int32) -> Int64

    private var handle: UnsafeMutableRawPointer?
    private var subscription: UnsafeMutableRawPointer?
    private var subscribedChannels: CFMutableDictionary?
    private var prevSample: CFDictionary?
    private var prevTime: CFAbsoluteTime = 0

    private var fnCreateSamples: CreateSamplesFn?
    private var fnCreateDelta: CreateSamplesDeltaFn?
    private var fnGetGroup: GetStringFn?
    private var fnGetName: GetStringFn?
    private var fnGetUnit: GetStringFn?
    private var fnSimpleInt: SimpleIntFn?
    private var fnStateCount: StateCountFn?
    private var fnStateName: StateNameFn?
    private var fnStateRes: StateResFn?

    /// P-state frequencies in MHz indexed by P-state number (P1 -> index 0, P2 -> index 1, ...).
    private let gpuPStateMHz: [Double]

    init?() {
        guard let h = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY) else { return nil }
        self.handle = h

        func sym<T>(_ name: String, as type: T.Type) -> T? {
            guard let ptr = dlsym(h, name) else { return nil }
            return unsafeBitCast(ptr, to: type)
        }

        guard let copyInGroup = sym("IOReportCopyChannelsInGroup", as: CopyChannelsInGroupFn.self),
              let mergeChannels = sym("IOReportMergeChannels", as: MergeChannelsFn.self),
              let createSub = sym("IOReportCreateSubscription", as: CreateSubscriptionFn.self),
              let createSamples = sym("IOReportCreateSamples", as: CreateSamplesFn.self),
              let createDelta = sym("IOReportCreateSamplesDelta", as: CreateSamplesDeltaFn.self),
              let getGroup = sym("IOReportChannelGetGroup", as: GetStringFn.self),
              let getName = sym("IOReportChannelGetChannelName", as: GetStringFn.self),
              let getUnit = sym("IOReportChannelGetUnitLabel", as: GetStringFn.self),
              let simpleInt = sym("IOReportSimpleGetIntegerValue", as: SimpleIntFn.self),
              let stateCount = sym("IOReportStateGetCount", as: StateCountFn.self),
              let stateName = sym("IOReportStateGetNameForIndex", as: StateNameFn.self),
              let stateRes = sym("IOReportStateGetResidency", as: StateResFn.self) else {
            dlclose(h)
            return nil
        }

        self.fnCreateSamples = createSamples
        self.fnCreateDelta = createDelta
        self.fnGetGroup = getGroup
        self.fnGetName = getName
        self.fnGetUnit = getUnit
        self.fnSimpleInt = simpleInt
        self.fnStateCount = stateCount
        self.fnStateName = stateName
        self.fnStateRes = stateRes
        self.gpuPStateMHz = IOReportGPUReader.readPMGRGPUFreqsMHz()

        guard let energyCh = copyInGroup("Energy Model" as CFString, nil, 0, 0, 0)?.takeRetainedValue() else {
            dlclose(h)
            return nil
        }
        if let gpuStatsCh = copyInGroup("GPU Stats" as CFString, "GPU Performance States" as CFString, 0, 0, 0)?.takeRetainedValue() {
            mergeChannels(energyCh, gpuStatsCh, nil)
        }

        var subChRef: Unmanaged<CFMutableDictionary>?
        guard let sub = createSub(nil, energyCh, &subChRef, 0, nil),
              let subCh = subChRef?.takeRetainedValue() else {
            dlclose(h)
            return nil
        }
        self.subscription = sub
        self.subscribedChannels = subCh

        if let initial = createSamples(sub, subCh, nil)?.takeRetainedValue() {
            self.prevSample = initial
            self.prevTime = CFAbsoluteTimeGetCurrent()
        }
    }

    deinit {
        if let sub = subscription {
            Unmanaged<AnyObject>.fromOpaque(sub).release()
        }
        if let h = handle {
            dlclose(h)
        }
    }

    func sample() -> Sample? {
        guard let sub = subscription,
              let subCh = subscribedChannels,
              let createSamples = fnCreateSamples,
              let createDelta = fnCreateDelta,
              let getGroup = fnGetGroup,
              let getName = fnGetName,
              let getUnit = fnGetUnit,
              let simpleInt = fnSimpleInt,
              let stateCount = fnStateCount,
              let stateName = fnStateName,
              let stateRes = fnStateRes else {
            return nil
        }

        let now = CFAbsoluteTimeGetCurrent()
        guard let cur = createSamples(sub, subCh, nil)?.takeRetainedValue() else { return nil }
        defer {
            self.prevSample = cur
            self.prevTime = now
        }
        guard let prev = prevSample else { return nil }
        let dt = now - prevTime
        guard dt > 0.05 else { return nil }

        guard let delta = createDelta(prev, cur, nil)?.takeRetainedValue() else { return nil }
        let dict = delta as NSDictionary
        guard let channels = dict["IOReportChannels"] as? [CFDictionary] else { return nil }

        var result = Sample()
        for ch in channels {
            let group = (getGroup(ch)?.takeUnretainedValue() as String?) ?? ""
            let name = (getName(ch)?.takeUnretainedValue() as String?) ?? ""
            let unit = (getUnit(ch)?.takeUnretainedValue() as String?)?.trimmingCharacters(in: .whitespaces) ?? ""

            if group == "Energy Model" && name == "GPU Energy" {
                let raw = Double(simpleInt(ch, 0))
                if raw >= 0 {
                    let joules: Double
                    switch unit {
                    case "nJ": joules = raw / 1e9
                    case "uJ": joules = raw / 1e6
                    case "mJ": joules = raw / 1e3
                    default: joules = raw / 1e9
                    }
                    result.watts = max(0, joules / dt)
                }
            } else if group == "GPU Stats" && name == "GPUPH" {
                let cnt = stateCount(ch)
                if cnt > 0 {
                    var totalTicks: Double = 0
                    var activeTicks: Double = 0
                    var weightedMHz: Double = 0
                    for idx in 0..<cnt {
                        let sName = (stateName(ch, idx)?.takeUnretainedValue() as String?) ?? ""
                        let res = Double(max(0, stateRes(ch, idx)))
                        totalTicks += res
                        if sName != "OFF" && sName != "IDLE" && sName != "DOWN" {
                            activeTicks += res
                            if sName.hasPrefix("P"), let pNum = Int(sName.dropFirst()), pNum >= 1 {
                                let pIdx = pNum - 1
                                if pIdx < gpuPStateMHz.count {
                                    weightedMHz += res * gpuPStateMHz[pIdx]
                                }
                            }
                        }
                    }
                    if totalTicks > 0 {
                        result.activePct = min(100, max(0, (activeTicks / totalTicks) * 100.0))
                        if activeTicks > 0 && weightedMHz > 0 {
                            result.freqMHz = weightedMHz / activeTicks
                        } else {
                            result.freqMHz = 0
                        }
                    }
                }
            }
        }
        return result
    }

    private static func readPMGRGPUFreqsMHz() -> [Double] {
        guard let matching = IOServiceNameMatching("pmgr") else { return [] }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, matching)
        guard service != 0 else { return [] }
        defer { IOObjectRelease(service) }

        guard let prop = IORegistryEntryCreateCFProperty(service, "voltage-states9" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue(),
              let data = prop as? Data else {
            return []
        }

        // Pairs of little-endian (UInt32 freqHz, UInt32 voltageMV); entry 0 is often 0 Hz (OFF).
        var freqs: [Double] = []
        let stride = 8
        var offset = 0
        while offset + stride <= data.count {
            let hz: UInt32 = data.withUnsafeBytes { raw in
                raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
            }
            if hz > 0 {
                freqs.append(Double(hz) / 1_000_000.0)
            }
            offset += stride
        }
        return freqs
    }
}
