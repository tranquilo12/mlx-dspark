import SwiftUI
import AppKit

/// Option C — Two-Tile Native macOS Liquid Glass HUD.
/// Single-pass GlassEffectContainer with zero nested glass-on-glass, zero blur glows,
/// and zero idle animations.
struct PopoverView: View {
    @ObservedObject var store: MonitorStore
    var onContentSizeChange: ((CGSize) -> Void)? = nil

    @State private var expandedPorts: Set<Int> = []
    @State private var gpuChartMode: GPUChartMode = .utilization
    @Namespace private var glassNamespace

    enum GPUChartMode {
        case utilization
        case power
    }

    var body: some View {
        GlassEffectContainer(spacing: 8) {
            VStack(spacing: 8) {
                if let banner = store.statusBanner {
                    statusBannerPill(banner)
                        .glassEffectID("status-banner", in: glassNamespace)
                        .glassEffectTransition(.materialize)
                }

                inferenceTile
                siliconTile
            }
            .frame(width: 344)
        }
        // Clear outer gutter so macOS 27 Liquid Glass rims and native shadows never clip
        .padding(16)
        .background(Color.clear)
        .animation(.spring(response: 0.28, dampingFraction: 0.86), value: store.statusBanner)
        .animation(.spring(response: 0.28, dampingFraction: 0.86), value: store.instances.count)
        .animation(.spring(response: 0.26, dampingFraction: 0.86), value: store.displayDensity)
        .animation(.spring(response: 0.26, dampingFraction: 0.86), value: expandedPorts)
        .onGeometryChange(for: CGSize.self) { proxy in
            proxy.size
        } action: { newSize in
            onContentSizeChange?(newSize)
        }
    }

    // MARK: - Transient Banner

    private func statusBannerPill(_ text: String) -> some View {
        HStack(spacing: 6) {
            Text(text)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.primary)
                .lineLimit(1)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .glassEffect(.regular, in: Capsule())
    }

    // MARK: - Tile 1: Inference Instances

    private var inferenceTile: some View {
        let isMulti = store.instances.count > 1

        return VStack(spacing: 0) {
            if isMulti {
                multiInstanceHeader
                hairline
            }

            if store.instances.isEmpty {
                HStack {
                    Text("No MLX servers detected")
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                    Spacer()
                    QuietCapsuleButton(
                        title: "Start",
                        systemName: "play.fill",
                        help: "Start local.inkling-mlx (:18129)"
                    ) {
                        store.startPrimary()
                    }
                }
                .padding(.horizontal, 13)
                .padding(.vertical, 11)
            } else {
                ForEach(Array(store.instances.enumerated()), id: \.element.id) { idx, inst in
                    if idx > 0 {
                        hairline
                    }
                    if isMulti {
                        multiInstanceRow(inst)
                    } else {
                        singleInstanceSection(inst)
                    }
                }
            }
        }
        .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private var multiInstanceHeader: some View {
        let ready = store.readyInstances.count
        let loading = store.loadingInstances.count
        let liveTps = store.aggregateLiveTps
        let freeSlots = store.estimatedParallelSlotsRemaining

        return HStack(spacing: 6) {
            Text("MLX Spark")
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(.primary)

            if liveTps > 0.5 {
                Text(String(format: "%.1f t/s", liveTps))
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced).monospacedDigit())
                    .foregroundStyle(.primary.opacity(0.88))
                    .contentTransition(.numericText())
                if freeSlots > 0 {
                    Text("· +\(freeSlots) free")
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundStyle(.tertiary)
                }
            } else if loading > 0 {
                Text("\(ready) ready · \(loading) loading")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            } else {
                Text("\(ready) ready" + (freeSlots > 0 ? " · +\(freeSlots) free" : ""))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }

            Spacer(minLength: 4)

            QuietCapsuleButton(
                title: "Parallel",
                systemName: "plus",
                isDisabled: !store.canSafelySpawnParallel,
                help: store.canSafelySpawnParallel
                    ? "Spawn a parallel Inkling-2-Mini server on the next free port (:18130+)"
                    : "Needs at least 26 GB free RAM and normal memory pressure"
            ) {
                store.spawnParallelInstance()
            }
        }
        .padding(.horizontal, 13)
        .padding(.vertical, 9)
        .background(Color.primary.opacity(0.02))
    }

    // MARK: - Single Instance Layout (Cleanest Possible Daily View)

    private func singleInstanceSection(_ inst: ModelInstanceSnapshot) -> some View {
        let showGrid = (store.displayDensity == .detailed || expandedPorts.contains(inst.port)) && inst.state != .stopped

        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                // Row 1: Dot + Model Name + Right Metric
                HStack(spacing: 7) {
                    QuietStatusDot(
                        color: dotColor(inst.state),
                        size: 6,
                        outlined: inst.state == .stopped || inst.state == .noModel
                    )

                    Text(inst.modelName)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(.primary)
                        .lineLimit(1)

                    Spacer(minLength: 6)

                    rightMetric(inst, preferAvgInDetailed: store.displayDensity == .detailed)
                }
                .contentShape(Rectangle())
                .onTapGesture {
                    guard inst.state != .stopped, store.displayDensity == .compact else { return }
                    toggleExpanded(inst.port)
                }

                // Row 2: Quiet Monospace Spec Line + Headroom
                HStack(spacing: 6) {
                    Text(singleMetaLine(inst))
                        .font(.system(size: 10, design: .monospaced).monospacedDigit())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    if inst.state == .generating {
                        if inst.effectiveMemoryBytes > 0 {
                            Text(ByteFormatter.gbCompact(inst.effectiveMemoryBytes))
                                .font(.system(size: 10, design: .monospaced).monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    } else if store.estimatedParallelSlotsRemaining > 0 {
                        Text("+\(store.estimatedParallelSlotsRemaining) free")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.tertiary)
                    }
                }
                .padding(.top, 3)

                // Active-only or Loading-only Visual (Zero Dead Box at Idle)
                instanceTransientVisual(inst, traceHeight: 26, showDraftPips: true)

                // Row 3: + Parallel on Left, Quiet Borderless Actions on Right
                HStack(spacing: 6) {
                    QuietCapsuleButton(
                        title: "Parallel",
                        systemName: "plus",
                        isDisabled: !store.canSafelySpawnParallel,
                        help: store.canSafelySpawnParallel
                            ? "Spawn a parallel Inkling-2-Mini server on the next free port (:18130+)"
                            : "Needs at least 26 GB free RAM and normal memory pressure"
                    ) {
                        store.spawnParallelInstance()
                    }

                    Spacer(minLength: 4)

                    instanceActionIcons(inst)
                }
                .padding(.top, 9)
            }
            .padding(.horizontal, 13)
            .padding(.vertical, 11)

            // Detailed 2×2 Spec Grid (Hairline Separated, Zero Nested Boxes)
            if showGrid {
                hairline
                instanceSpecGrid(inst)
            }
        }
    }

    // MARK: - Multi-Instance Row

    private func multiInstanceRow(_ inst: ModelInstanceSnapshot) -> some View {
        let isExpanded = expandedPorts.contains(inst.port)

        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 6) {
                    QuietStatusDot(
                        color: dotColor(inst.state),
                        size: 6,
                        outlined: inst.state == .stopped || inst.state == .noModel
                    )

                    Text(inst.modelName)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.primary)
                        .lineLimit(1)

                    Text(":\(String(inst.port))")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.tertiary)

                    Spacer(minLength: 4)

                    rightMetric(inst, preferAvgInDetailed: false)
                }
                .contentShape(Rectangle())
                .onTapGesture {
                    guard inst.state != .stopped else { return }
                    toggleExpanded(inst.port)
                }

                if inst.state.isLoadingLike {
                    instanceTransientVisual(inst, traceHeight: 18, showDraftPips: false)
                } else {
                    HStack(spacing: 6) {
                        Text(multiMetaLine(inst))
                            .font(.system(size: 9.5, design: .monospaced).monospacedDigit())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)

                        Spacer(minLength: 4)

                        instanceActionIcons(inst)
                    }
                    .padding(.top, 2)

                    instanceTransientVisual(
                        inst,
                        traceHeight: 18,
                        showDraftPips: store.displayDensity == .compact
                    )

                    if store.displayDensity == .detailed && !isExpanded && inst.state.isReadyLike {
                        HStack(spacing: 6) {
                            Text(compactEngineSummary(inst))
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(.tertiary)
                                .lineLimit(1)
                            Spacer(minLength: 4)
                            Text(compactPeakCacheSummary(inst))
                                .font(.system(size: 9, design: .monospaced).monospacedDigit())
                                .foregroundStyle(.tertiary)
                                .lineLimit(1)
                        }
                        .padding(.top, 4)
                    }
                }
            }
            .padding(.horizontal, 13)
            .padding(.vertical, 9)

            if isExpanded && inst.state != .stopped {
                hairline
                instanceSpecGrid(inst)
            }
        }
    }

    // MARK: - Conditional Live Trace / Progress Bar (Never Shown at Idle)

    @ViewBuilder
    private func instanceTransientVisual(
        _ inst: ModelInstanceSnapshot,
        traceHeight: CGFloat,
        showDraftPips: Bool
    ) -> some View {
        if inst.state.isLoadingLike {
            VStack(alignment: .leading, spacing: 4) {
                QuietProgressBar(
                    fraction: inst.effectiveLoadPercent,
                    tint: .orange,
                    height: 3.5
                )
                HStack(spacing: 6) {
                    Text(loadingCaption(inst))
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    if !inst.isPrimary {
                        instanceActionIcons(inst)
                    }
                }
            }
            .padding(.top, 6)
        } else if case .error(let msg) = inst.state {
            Text(msg)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.red)
                .lineLimit(2)
                .padding(.top, 5)
        } else if inst.state == .prefilling, let pf = inst.prefillProgress {
            VStack(alignment: .leading, spacing: 3) {
                QuietProgressBar(
                    fraction: pf.fraction,
                    tint: Color.primary.opacity(0.85),
                    height: 3.5
                )
                HStack {
                    Text("Prefilling \(pf.doneTokens) / \(pf.totalTokens) tok")
                        .font(.system(size: 9.5, design: .monospaced).monospacedDigit())
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text("\(Int((pf.fraction * 100).rounded()))%")
                        .font(.system(size: 9.5, weight: .medium, design: .monospaced).monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.top, 6)
        } else if inst.state == .generating {
            VStack(spacing: 5) {
                TraceView(
                    values: inst.tpsHistory,
                    minMaxFloor: 100,
                    unitSuffix: " t/s",
                    showMidline: traceHeight >= 22,
                    interactiveScrub: true
                )
                .frame(height: traceHeight)

                if showDraftPips, let maxD = inst.maxDraft.flatMap(Int.init), maxD > 1, inst.liveAcceptLen > 0.1 {
                    HStack(spacing: 7) {
                        Text("DRAFT")
                            .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(.tertiary)
                        SpecDraftPips(maxSlots: maxD, acceptedAvg: inst.liveAcceptLen)
                        Text(String(format: "%.1f / %d", inst.liveAcceptLen, maxD))
                            .font(.system(size: 9.5, weight: .medium, design: .monospaced).monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .padding(.top, 7)
        }
    }

    // MARK: - Clean 2×2 Engine Spec Grid (Detailed / Click-to-Inspect)

    private func instanceSpecGrid(_ inst: ModelInstanceSnapshot) -> some View {
        let drafterText: String = {
            let short = (inst.drafterName ?? "None")
                .replacingOccurrences(of: "Inkling-2-Mini-", with: "")
            if let d = inst.maxDraft, !d.isEmpty {
                return "\(short) · ×\(d)"
            }
            return short
        }()

        let contextText: String = {
            var parts: [String] = []
            if let ctx = inst.contextWindowShort { parts.append(ctx) }
            if let re = inst.reasoningEffort { parts.append("reason \(re)") }
            return parts.isEmpty ? "—" : parts.joined(separator: " · ")
        }()

        let kernelText: String = {
            var tags: [String] = []
            if inst.megaMoe { tags.append("Mega-MoE") }
            if inst.qrsg { tags.append("QRSG") }
            if let spd = inst.cpuSplitSpeedup, spd > 1.01, tags.count < 2 {
                tags.append(String(format: "CPU +%.1f%%", (spd - 1.0) * 100))
            }
            if tags.isEmpty, let prec = inst.turboPrecision { tags.append(prec) }
            return tags.isEmpty ? "Standard" : tags.joined(separator: " · ")
        }()

        let peakCacheText: String = {
            let pk = inst.mlxPeakBytes > 0
                ? ByteFormatter.gbCompact(inst.mlxPeakBytes)
                : ByteFormatter.gbCompact(inst.effectiveMemoryBytes)
            let cacheStr = inst.prefixCachedTokens > 0
                ? "\(ByteFormatter.tokensCompact(inst.prefixCachedTokens))t · \(inst.prefixCacheHits)h"
                : "\(inst.prefixCacheHits) hits"
            return "\(pk) · \(cacheStr)"
        }()

        return LazyVGrid(
            columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)],
            alignment: .leading,
            spacing: 7
        ) {
            kvItem("DRAFTER", drafterText)
            kvItem("CONTEXT", contextText)
            kvItem("KERNELS", kernelText)
            kvItem("PEAK / CACHE", peakCacheText)
        }
        .padding(.horizontal, 13)
        .padding(.vertical, 9)
    }

    private func kvItem(_ key: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1.5) {
            Text(key)
                .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                .tracking(0.5)
                .foregroundStyle(.tertiary)
            Text(value)
                .font(.system(size: 10, design: .monospaced).monospacedDigit())
                .foregroundStyle(.primary.opacity(0.86))
                .lineLimit(1)
        }
    }

    // MARK: - Tile 2: Apple Silicon Telemetry & Footer

    private var siliconTile: some View {
        let hw = store.hardware
        let totalBytes = max(1.0, Double(hw.totalMemoryBytes))
        let mlxBytes = min(hw.usedMemoryBytes, store.totalMlxMemoryBytes)
        let macOSBytes = hw.usedMemoryBytes > mlxBytes ? (hw.usedMemoryBytes - mlxBytes) : 0
        let freeBytes = hw.totalMemoryBytes > hw.usedMemoryBytes ? (hw.totalMemoryBytes - hw.usedMemoryBytes) : 0

        let mlxFrac = min(1.0, Double(mlxBytes) / totalBytes)
        let macFrac = min(max(0, 1.0 - mlxFrac), Double(macOSBytes) / totalBytes)
        let isDetailed = (store.displayDensity == .detailed)

        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 10) {
                // GPU Section
                VStack(alignment: .leading, spacing: 5) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("\(shortChipName) GPU")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(.primary)

                        Spacer(minLength: 4)

                        Text(gpuHeadlineStat)
                            .font(.system(size: 10, weight: hw.gpuDevicePct >= 80 ? .semibold : .regular, design: .monospaced).monospacedDigit())
                            .foregroundStyle(hw.gpuDevicePct >= 92 ? .orange : (hw.gpuDevicePct >= 80 ? .primary : .secondary))
                    }

                    if isDetailed {
                        HStack(spacing: 6) {
                            Text(gpuDetailedSubline)
                                .font(.system(size: 9, design: .monospaced).monospacedDigit())
                                .foregroundStyle(.tertiary)
                                .lineLimit(1)

                            Spacer(minLength: 4)

                            if hw.gpuPowerWatts != nil {
                                Button {
                                    gpuChartMode = (gpuChartMode == .utilization) ? .power : .utilization
                                } label: {
                                    HStack(spacing: 2) {
                                        Text("%")
                                            .foregroundStyle(gpuChartMode == .utilization ? .primary : .tertiary)
                                        Text("/")
                                            .foregroundStyle(.tertiary)
                                        Text("W")
                                            .foregroundStyle(gpuChartMode == .power ? .primary : .tertiary)
                                    }
                                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                                }
                                .buttonStyle(.plain)
                                .help("Switch GPU trace between Utilization (%) and Power (Watts)")
                            }
                        }

                        TraceView(
                            values: gpuChartMode == .power ? hw.gpuPowerHistory : hw.gpuHistory,
                            minMaxFloor: gpuChartMode == .power ? 35 : 100,
                            unitSuffix: gpuChartMode == .power ? "W" : "%",
                            showMidline: true,
                            interactiveScrub: true
                        )
                        .frame(height: 26)
                        .padding(.top, 1)
                    } else {
                        QuietProgressBar(
                            fraction: hw.gpuDevicePct / 100.0,
                            tint: hw.gpuDevicePct >= 92 ? .orange : Color.primary.opacity(0.84),
                            height: 4
                        )
                    }
                }

                // Unified Memory Section
                VStack(alignment: .leading, spacing: 5) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("Unified Memory")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(.primary)

                        Spacer(minLength: 4)

                        HStack(spacing: 4) {
                            Text("\(ByteFormatter.gbCompact(hw.usedMemoryBytes)) / \(ByteFormatter.gbCompact(hw.totalMemoryBytes))")
                                .font(.system(size: 10, design: .monospaced).monospacedDigit())
                                .foregroundStyle(.secondary)

                            if isDetailed || hw.memoryPressure != .normal {
                                Text("· \(hw.memoryPressure.rawValue.capitalized)")
                                    .font(.system(size: 10, weight: hw.memoryPressure == .normal ? .regular : .semibold, design: .monospaced))
                                    .foregroundStyle(pressureColor(hw.memoryPressure))
                            }
                        }
                    }

                    // Quiet two-tone monochrome bar (MLX bright primary, OS subtle secondary)
                    GeometryReader { geo in
                        let w = geo.size.width
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(Color.primary.opacity(0.11))

                            HStack(spacing: 1) {
                                if mlxFrac > 0.003 {
                                    Rectangle()
                                        .fill(Color.primary.opacity(0.86))
                                        .frame(width: max(2, w * CGFloat(mlxFrac)))
                                }
                                if macFrac > 0.003 {
                                    Rectangle()
                                        .fill(Color.primary.opacity(0.32))
                                        .frame(width: max(2, w * CGFloat(macFrac)))
                                }
                                Spacer(minLength: 0)
                            }
                            .clipShape(Capsule())
                        }
                    }
                    .frame(height: 4)
                    .animation(.easeOut(duration: 0.25), value: mlxFrac)
                    .animation(.easeOut(duration: 0.25), value: macFrac)

                    // Zero-truncation memory breakdown
                    if isDetailed {
                        HStack(spacing: 0) {
                            Text("MLX \(ByteFormatter.gbTenth(mlxBytes)) · OS \(ByteFormatter.gbTenth(macOSBytes)) · Free \(ByteFormatter.gbTenth(freeBytes))")
                                .font(.system(size: 9.5, design: .monospaced).monospacedDigit())
                                .foregroundStyle(.secondary)
                            Spacer(minLength: 0)
                        }

                        HStack(spacing: 6) {
                            Text("App \(ByteFormatter.gbShort(hw.appMemoryBytes)) · Wir \(ByteFormatter.gbShort(hw.wiredMemoryBytes)) · Cmp \(ByteFormatter.gbShort(hw.compressedMemoryBytes))")
                                .font(.system(size: 9, design: .monospaced).monospacedDigit())
                                .foregroundStyle(.tertiary)
                            Spacer(minLength: 4)
                            if hw.swapUsedBytes > 64 * 1_048_576 {
                                Text("Swp \(ByteFormatter.gbTenth(hw.swapUsedBytes))")
                                    .font(.system(size: 9, weight: .medium, design: .monospaced).monospacedDigit())
                                    .foregroundStyle(.orange.opacity(0.85))
                            }
                        }
                    } else {
                        HStack(spacing: 6) {
                            Text("MLX \(ByteFormatter.gbTenth(mlxBytes)) · OS \(ByteFormatter.gbTenth(macOSBytes)) · Free \(ByteFormatter.gbTenth(freeBytes))")
                                .font(.system(size: 9.5, design: .monospaced).monospacedDigit())
                                .foregroundStyle(.tertiary)
                            Spacer(minLength: 4)
                            if hw.swapUsedBytes > 64 * 1_048_576 {
                                Text("Swp \(ByteFormatter.gbTenth(hw.swapUsedBytes))")
                                    .font(.system(size: 9.5, weight: .medium, design: .monospaced).monospacedDigit())
                                    .foregroundStyle(.orange.opacity(0.82))
                            }
                        }
                    }
                }
            }
            .padding(.horizontal, 13)
            .padding(.vertical, 11)

            hairline

            // Footer Bar inside Tile 2
            footerBar
        }
        .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private var footerBar: some View {
        let totalSheds = store.instances.reduce(0) { $0 + $1.memoryGuardSheds }
        return HStack(spacing: 6) {
            CompactSegmentedSwitch(selection: $store.displayDensity)

            if totalSheds > 0 {
                Text("\(totalSheds)s")
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(.orange)
                    .help("\(totalSheds) memory guard cache shed(s)")
            }

            Spacer(minLength: 4)

            FooterTextButton(
                title: "Pin",
                isActive: store.isPinned,
                help: store.isPinned ? "Unpin HUD (return to menu bar)" : "Pin HUD floating on screen (draggable)"
            ) {
                store.isPinned.toggle()
            }

            FooterTextButton(
                title: "Restart",
                help: "Restart primary local.inkling-mlx LaunchAgent (:18129)"
            ) {
                store.restartPrimary()
            }

            FooterTextButton(
                title: "Quit",
                help: "Quit MLX Spark"
            ) {
                NSApp.terminate(nil)
            }
        }
        .padding(.horizontal, 11)
        .padding(.vertical, 7.5)
        .background(Color.black.opacity(0.08))
    }

    // MARK: - Formatting & Helpers

    private var hairline: some View {
        Rectangle()
            .fill(Color.primary.opacity(0.09))
            .frame(height: 0.5)
    }

    private func toggleExpanded(_ port: Int) {
        if expandedPorts.contains(port) {
            expandedPorts.remove(port)
        } else {
            expandedPorts.insert(port)
        }
    }

    private var shortChipName: String {
        store.hardware.chipName.replacingOccurrences(of: "Apple ", with: "")
    }

    private var gpuHeadlineStat: String {
        var parts = ["\(Int(store.hardware.gpuDevicePct.rounded()))%"]
        if let w = store.hardware.gpuPowerWatts {
            parts.append(String(format: w >= 10 ? "%.0fW" : "%.1fW", w))
        }
        if let mhz = store.hardware.gpuFreqMHz, mhz > 10 {
            if mhz >= 1000 {
                parts.append(String(format: "%.2fG", mhz / 1000.0))
            } else {
                parts.append(String(format: "%.0fM", mhz))
            }
        }
        return parts.joined(separator: " · ")
    }

    private var gpuDetailedSubline: String {
        let hw = store.hardware
        var parts = [
            "Rnd \(Int(hw.gpuRendererPct.rounded()))%",
            "Til \(Int(hw.gpuTilerPct.rounded()))%"
        ]
        if hw.gpuAllocBytes > 0 {
            parts.append("Alloc \(ByteFormatter.gbShort(hw.gpuAllocBytes))")
        }
        return parts.joined(separator: " · ")
    }

    private func singleMetaLine(_ inst: ModelInstanceSnapshot) -> String {
        if inst.state == .stopped { return ":\(String(inst.port)) · offline" }
        var parts = [":\(String(inst.port))"]
        if inst.state == .generating {
            let streams = max(1, max(inst.activeRequests, inst.activeStreamIds))
            parts.append("\(streams) stream\(streams == 1 ? "" : "s")")
            if inst.liveAcceptLen > 0.1 {
                parts.append(String(format: "%.1f tok/rd", inst.liveAcceptLen))
            }
            return parts.joined(separator: " · ")
        }
        if let m = inst.mode { parts.append(m) }
        if let p = inst.turboPrecision { parts.append(p) }
        if inst.effectiveMemoryBytes > 0 {
            parts.append(ByteFormatter.gbCompact(inst.effectiveMemoryBytes))
        }
        return parts.joined(separator: " · ")
    }

    private func multiMetaLine(_ inst: ModelInstanceSnapshot) -> String {
        if inst.state == .stopped { return "offline" }
        var parts: [String] = []
        if inst.isPrimary { parts.append("main") }
        if inst.state == .generating && inst.liveAcceptLen > 0.1 {
            parts.append(String(format: "%.1f tok/rd", inst.liveAcceptLen))
        } else {
            if let m = inst.mode { parts.append(m) }
            if let p = inst.turboPrecision { parts.append(p) }
        }
        if inst.effectiveMemoryBytes > 0 {
            parts.append(ByteFormatter.gbShort(inst.effectiveMemoryBytes))
        }
        return parts.joined(separator: " · ")
    }

    private func loadingCaption(_ inst: ModelInstanceSnapshot) -> String {
        var text = inst.loadStatusText
        if let el = inst.loadProgress?.elapsedSec {
            text += String(format: " · %.1fs", el)
        }
        return text
    }

    private func compactEngineSummary(_ inst: ModelInstanceSnapshot) -> String {
        var parts: [String] = []
        if let dr = inst.drafterName {
            let short = dr.replacingOccurrences(of: "Inkling-2-Mini-", with: "")
            if let d = inst.maxDraft { parts.append("\(short) ×\(d)") }
            else { parts.append(short) }
        }
        if let ctx = inst.contextWindowShort {
            parts.append(ctx.replacingOccurrences(of: " ctx", with: ""))
        }
        if inst.megaMoe { parts.append("Mega-MoE") }
        return parts.isEmpty ? "mlx-dspark" : parts.joined(separator: " · ")
    }

    private func compactPeakCacheSummary(_ inst: ModelInstanceSnapshot) -> String {
        var parts: [String] = []
        if inst.mlxPeakBytes > 0 {
            parts.append("pk \(ByteFormatter.gbShort(inst.mlxPeakBytes))")
        }
        if inst.prefixCachedTokens > 0 {
            parts.append("\(ByteFormatter.tokensCompact(inst.prefixCachedTokens)) cache")
        }
        return parts.joined(separator: " · ")
    }

    @ViewBuilder
    private func rightMetric(_ inst: ModelInstanceSnapshot, preferAvgInDetailed: Bool) -> some View {
        switch inst.state {
        case .booting, .loading, .warmingUp:
            Text("\(Int((inst.effectiveLoadPercent * 100).rounded()))%")
                .font(.system(size: 11, weight: .semibold, design: .monospaced).monospacedDigit())
                .foregroundStyle(.orange)
                .contentTransition(.numericText())
        case .generating:
            Text(String(format: "%.1f t/s", inst.liveTps))
                .font(.system(size: 12, weight: .semibold, design: .monospaced).monospacedDigit())
                .foregroundStyle(.primary)
                .contentTransition(.numericText())
        case .prefilling:
            if let pf = inst.prefillProgress {
                Text("pf \(Int((pf.fraction * 100).rounded()))%")
                    .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(.primary)
            } else {
                Text("Prefill")
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(.primary)
            }
        case .ready:
            if preferAvgInDetailed && inst.meanDecodeTps > 0 {
                Text(String(format: "avg %.1f t/s", inst.meanDecodeTps))
                    .font(.system(size: 10.5, design: .monospaced).monospacedDigit())
                    .foregroundStyle(.secondary)
            } else if store.instances.count == 1 {
                Text("0.0 t/s")
                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                    .foregroundStyle(.secondary)
            } else {
                Text("Idle")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        case .noModel:
            Text("Unloaded")
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundStyle(.tertiary)
        case .error:
            Text("Error")
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(.red)
        case .stopped:
            Text("Stopped")
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundStyle(.tertiary)
        }
    }

    @ViewBuilder
    private func instanceActionIcons(_ inst: ModelInstanceSnapshot) -> some View {
        HStack(spacing: 2) {
            if inst.state == .stopped && inst.isPrimary {
                BorderlessIconButton(systemName: "play.fill", help: "Start local.inkling-mlx") {
                    store.startPrimary()
                }
            } else {
                if !inst.state.isLoadingLike {
                    BorderlessIconButton(
                        systemName: store.copiedPort == inst.port ? "checkmark" : "doc.on.doc",
                        tint: store.copiedPort == inst.port ? .green : nil,
                        help: "Copy base URL (http://127.0.0.1:\(String(inst.port))/v1)"
                    ) {
                        store.copyBaseURL(port: inst.port)
                    }
                }

                BorderlessIconButton(systemName: "doc.text", help: "Open server log in Console") {
                    store.openLog(path: inst.logPath)
                }

                if inst.state == .noModel {
                    BorderlessIconButton(systemName: "arrow.down.circle", help: "Load Inkling-2-Mini") {
                        store.reloadInstance(port: inst.port)
                    }
                } else if inst.state.isReadyLike {
                    BorderlessIconButton(systemName: "eject", help: "Unload model (free RAM, keep port)") {
                        store.unloadInstance(port: inst.port)
                    }
                }

                if inst.isPrimary {
                    BorderlessIconButton(systemName: "arrow.clockwise", help: "Restart primary LaunchAgent (:18129)") {
                        store.restartPrimary()
                    }
                } else {
                    BorderlessIconButton(systemName: "xmark", help: "Stop parallel instance :\(String(inst.port))") {
                        store.stopParallelInstance(port: inst.port, pid: inst.pid)
                    }
                }
            }
        }
    }

    private func dotColor(_ state: InstanceState) -> Color {
        switch state {
        case .booting, .loading, .warmingUp: return .orange
        case .generating, .prefilling: return Color(red: 0.36, green: 0.65, blue: 1.0)
        case .ready: return Color(red: 0.22, green: 0.82, blue: 0.54)
        case .noModel, .stopped: return .secondary
        case .error: return .red
        }
    }

    private func pressureColor(_ level: MemoryPressureLevel) -> Color {
        switch level {
        case .normal: return .secondary
        case .warn: return .orange
        case .critical: return .red
        case .unknown: return .secondary
        }
    }
}
