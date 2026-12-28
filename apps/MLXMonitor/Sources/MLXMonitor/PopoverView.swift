import AppKit
import MLXMonitorCore
import SwiftUI

/// Two-Tile High-Contrast Frosted HUD (`376 pt` content width + `16 pt` outer gutter).
/// Zero scrollbars, 3-size typographic hierarchy (`13 / 12 / 11 pt`), tabular numbers.
struct PopoverView: View {
    @Bindable var store: MonitorStore
    var onContentSizeChange: ((CGSize) -> Void)? = nil

    @State private var expandedPorts: Set<Int> = []
    @State private var snippetPort: Int? = nil
    @State private var switcherPort: Int? = nil
    @State private var customModelRepo: String = ""
    @State private var gpuChartMode: GPUChartMode = .utilization
    @Environment(\.colorScheme) private var colorScheme

    enum GPUChartMode {
        case utilization
        case power
    }

    var body: some View {
        VStack(spacing: 8) {
            if let banner = store.statusBanner {
                statusBannerPill(banner)
                    .transition(.opacity.combined(with: .move(edge: .top)))
            }

            inferenceTile
            siliconTile
        }
        .animation(HudMotion.tabSwitch, value: store.statusBanner != nil)
        .frame(width: 376)
        // Clear outer gutter so tile shadows and crisp rims never clip
        .padding(16)
        .fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGSize.self) { proxy in
            proxy.size
        } action: { newSize in
            onContentSizeChange?(newSize)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .background(Color.clear)
        .onChange(of: store.isPopoverOpen) { _, open in
            if !open {
                snippetPort = nil
                switcherPort = nil
            }
        }
    }

    // MARK: - Transient Banner

    private func statusBannerPill(_ text: String) -> some View {
        HStack(spacing: 6) {
            Text(text)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(HudInk.primary(colorScheme))
                .lineLimit(1)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .hudTileSurface(in: Capsule())
    }

    // MARK: - Tile 1: Inference Instances

    private var inferenceTile: some View {
        let isMulti = store.instances.count > 1

        return VStack(spacing: 0) {
            if isMulti {
                multiInstanceHeader
                HairlineDivider()
            }

            if store.instances.isEmpty {
                HStack {
                    Text("No MLX servers detected")
                        .font(.system(size: 12))
                        .foregroundStyle(HudInk.secondary(colorScheme))
                    Spacer()
                    QuietCapsuleButton(
                        title: "Start",
                        systemName: "play.fill",
                        help: "Start local.inkling-mlx (:18129)"
                    ) {
                        store.startPrimary()
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 11)
            } else {
                ForEach(Array(store.instances.enumerated()), id: \.element.id) { idx, inst in
                    if idx > 0 {
                        HairlineDivider()
                    }
                    if isMulti {
                        multiInstanceRow(inst)
                    } else {
                        singleInstanceSection(inst)
                    }
                }
            }
        }
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .animation(HudMotion.tabSwitch, value: store.displayDensity)
        .animation(HudMotion.expand, value: store.instances.count)
    }

    private var multiInstanceHeader: some View {
        let ready = store.readyInstances.count
        let loading = store.loadingInstances.count
        let liveTps = store.aggregateLiveTps
        let freeSlots = store.estimatedParallelSlotsRemaining

        return HStack(spacing: 6) {
            Text("MLXMonitor")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(HudInk.primary(colorScheme))

            if liveTps > 0.5 {
                Text(String(format: "%.1f t/s", liveTps))
                    .font(.system(size: 12, weight: .semibold, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.primary(colorScheme))
                    .contentTransition(.numericText())
                if freeSlots > 0 {
                    Text("· +\(freeSlots) free")
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.muted(colorScheme))
                }
            } else if loading > 0 {
                Text("\(ready) ready · \(loading) loading")
                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.secondary(colorScheme))
            } else {
                Text("\(ready) ready" + (freeSlots > 0 ? " · +\(freeSlots) free" : ""))
                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.secondary(colorScheme))
            }

            Spacer(minLength: 4)

            QuietCapsuleButton(
                title: "Parallel",
                systemName: "plus",
                isDisabled: !store.canSafelySpawnParallel,
                help: store.canSafelySpawnParallel
                    ? "Spawn a parallel \(store.activeSpawnModelRepo.components(separatedBy: "/").last ?? store.activeSpawnModelRepo) server on the next free port (:18130+)"
                    : "Blocked: \(store.parallelAdmissionDecision.reason ?? "insufficient memory headroom")"
            ) {
                store.spawnParallelInstance()
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color.primary.opacity(colorScheme == .dark ? 0.05 : 0.03))
    }

    // MARK: - Single Instance Layout (Cleanest Possible Daily View)

    private func singleInstanceSection(_ inst: ModelInstanceSnapshot) -> some View {
        let showGrid = (store.displayDensity == .detailed || expandedPorts.contains(inst.port)) && inst.state != .stopped

        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                // Row 1: Dot + Model Name + Port + Right Metric
                HStack(spacing: 6) {
                    QuietStatusDot(
                        color: dotColor(inst.state),
                        size: 7,
                        outlined: inst.state == .stopped || inst.state == .noModel
                    )

                    Text(inst.modelName == "Qwen4-35B-A3B-abliterated-MLX" ? "Qwen4-35B-A3B" : inst.modelName)
                        .help(inst.modelName)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(HudInk.primary(colorScheme))
                        .lineLimit(1)

                    Text(":\(String(inst.port))")
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.muted(colorScheme))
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
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.secondary(colorScheme))
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    if inst.state == .generating {
                        if inst.effectiveMemoryBytes > 0 {
                            Text(ByteFormatter.gbTenth(inst.effectiveMemoryBytes))
                                .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                .foregroundStyle(HudInk.secondary(colorScheme))
                        }
                    } else if store.estimatedParallelSlotsRemaining > 0 {
                        Text("+\(store.estimatedParallelSlotsRemaining) free")
                            .font(.system(size: 11, design: .monospaced).monospacedDigit())
                            .foregroundStyle(HudInk.muted(colorScheme))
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
                            ? "Spawn a parallel \(store.activeSpawnModelRepo.components(separatedBy: "/").last ?? store.activeSpawnModelRepo) server on the next free port (:18130+)"
                            : "Blocked: \(store.parallelAdmissionDecision.reason ?? "insufficient memory headroom")"
                    ) {
                        store.spawnParallelInstance()
                    }

                    Spacer(minLength: 4)

                    instanceActionIcons(inst)
                }
                .padding(.top, 9)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 11)

            // Inline Query Example Drawer (opens when Copy is clicked)
            AccordionReveal(isExpanded: snippetPort == inst.port && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    querySnippetDrawer(inst)
                }
            }

            // Inline Model Switcher Drawer (opens when Switch is clicked)
            AccordionReveal(isExpanded: switcherPort == inst.port && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    modelSwitcherDrawer(inst)
                }
            }

            // Detailed 2×2 Spec Grid (Hairline Separated, Zero Nested Boxes)
            AccordionReveal(isExpanded: showGrid) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    instanceSpecGrid(inst)
                }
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
                        size: 6.5,
                        outlined: inst.state == .stopped || inst.state == .noModel
                    )

                    Text(inst.modelName == "Qwen4-35B-A3B-abliterated-MLX" ? "Qwen4-35B-A3B" : inst.modelName)
                        .help(inst.modelName)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(HudInk.primary(colorScheme))
                        .lineLimit(1)

                    Text(":\(String(inst.port)) · \(inst.isPrimary ? "main" : "parallel")")
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.muted(colorScheme))
                        .lineLimit(1)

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
                            .font(.system(size: 11, design: .monospaced).monospacedDigit())
                            .foregroundStyle(HudInk.secondary(colorScheme))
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

                    AccordionReveal(isExpanded: store.displayDensity == .detailed && !isExpanded && inst.state.isReadyLike) {
                        HStack(spacing: 6) {
                            Text(compactEngineSummary(inst))
                                .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                .foregroundStyle(HudInk.muted(colorScheme))
                                .lineLimit(1)
                            Spacer(minLength: 4)
                            Text(compactPeakCacheSummary(inst))
                                .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                .foregroundStyle(HudInk.muted(colorScheme))
                                .lineLimit(1)
                        }
                        .padding(.top, 4)
                    }
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)

            AccordionReveal(isExpanded: snippetPort == inst.port && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    querySnippetDrawer(inst)
                }
            }

            AccordionReveal(isExpanded: switcherPort == inst.port && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    modelSwitcherDrawer(inst)
                }
            }

            AccordionReveal(isExpanded: isExpanded && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    instanceSpecGrid(inst)
                }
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
                    tint: HudInk.warning(colorScheme),
                    height: 5.5
                )
                HStack(spacing: 6) {
                    Text(loadingCaption(inst))
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.secondary(colorScheme))
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    BorderlessIconButton(
                        systemName: "xmark.circle",
                        help: "Cancel in-flight download or model load"
                    ) {
                        store.cancelLoad(port: inst.port)
                    }
                    if !inst.isPrimary {
                        instanceActionIcons(inst)
                    }
                }
            }
            .padding(.top, 6)
        } else if case .error(let msg) = inst.state {
            Text(msg)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.critical(colorScheme))
                .lineLimit(2)
                .padding(.top, 5)
        } else if inst.state == .prefilling, let pf = inst.prefillProgress {
            VStack(alignment: .leading, spacing: 3) {
                QuietProgressBar(
                    fraction: pf.fraction,
                    tint: HudInk.accent(colorScheme),
                    height: 5.5
                )
                HStack {
                    Text("Prefilling \(pf.doneTokens) / \(pf.totalTokens) tok")
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.secondary(colorScheme))
                    Spacer()
                    Text("\(Int((pf.fraction * 100).rounded()))%")
                        .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.secondary(colorScheme))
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

                if showDraftPips, let maxD = inst.maxDraft.flatMap(Int.init), maxD > 1,
                   (inst.liveAcceptedProposals > 0.05 || inst.liveEmittedPerRound > 0.1) {
                    HStack(spacing: 7) {
                        Text("DRAFT")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundStyle(HudInk.muted(colorScheme))
                        SpecDraftPips(maxSlots: maxD, acceptedAvg: inst.liveAcceptedProposals)
                        Text(String(format: "%.1f/%d · %.2f tok/rd", inst.liveAcceptedProposals, maxD, inst.liveEmittedPerRound))
                            .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                            .foregroundStyle(HudInk.secondary(colorScheme))
                    }
                }
            }
            .padding(.top, 7)
        }
    }

    // MARK: - Inline Query Snippet Drawer

    private func querySnippetDrawer(_ inst: ModelInstanceSnapshot) -> some View {
        let snippet = store.snippetFormat.snippet(port: inst.port, model: inst.modelName)
        let isCopied = (store.copiedPort == inst.port)

        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 4) {
                ForEach(QuerySnippetFormat.allCases) { fmt in
                    let active = (store.snippetFormat == fmt)
                    Button {
                        withAnimation(HudMotion.tabSwitch) {
                            store.copyQuerySnippet(port: inst.port, model: inst.modelName, format: fmt)
                        }
                    } label: {
                        Text(fmt.label)
                            .font(.system(size: 11, weight: active ? .semibold : .medium, design: .monospaced))
                            .foregroundStyle(active ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2.5)
                            .background(
                                active ? Color.primary.opacity(colorScheme == .dark ? 0.18 : 0.12) : Color.clear,
                                in: Capsule()
                            )
                            .contentShape(Capsule())
                    }
                    .buttonStyle(QuietPressButtonStyle(pressedScale: 0.96))
                }

                Spacer(minLength: 4)

                if isCopied {
                    Text("Copied")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(HudInk.ready(colorScheme))
                }

                BorderlessIconButton(systemName: "xmark", help: "Close snippet") {
                    withAnimation(HudMotion.expand) {
                        snippetPort = nil
                    }
                }
            }

            Text(snippet)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.primary(colorScheme))
                .lineSpacing(2.5)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
                .onTapGesture {
                    store.copyQuerySnippet(port: inst.port, model: inst.modelName)
                }
                .help("Click to copy snippet again")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color.primary.opacity(colorScheme == .dark ? 0.08 : 0.05))
    }

    // MARK: - Inline Model Switcher Drawer

    private func modelSwitcherDrawer(_ inst: ModelInstanceSnapshot) -> some View {
        let entries = Array(store.modelCatalog.prefix(6))

        return VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 6) {
                Text("Switch Model")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(HudInk.primary(colorScheme))

                if store.isLoadingCatalog {
                    Text("scanning…")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(HudInk.muted(colorScheme))
                }

                Spacer(minLength: 4)

                BorderlessIconButton(systemName: "xmark", help: "Close model switcher") {
                    withAnimation(HudMotion.expand) {
                        switcherPort = nil
                    }
                }
            }

            VStack(spacing: 3) {
                ForEach(entries) { entry in
                    Button {
                        withAnimation(HudMotion.expand) {
                            switcherPort = nil
                        }
                        store.reloadInstance(port: inst.port, modelRepo: entry.repo, mode: entry.mode)
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: entry.isLoaded ? "checkmark" : "circle")
                                .font(.system(size: entry.isLoaded ? 10 : 6, weight: .semibold))
                                .foregroundStyle(
                                    entry.isLoaded
                                        ? HudInk.ready(colorScheme)
                                        : HudInk.muted(colorScheme).opacity(0.6)
                                )
                                .frame(width: 11)

                            Text(entry.displayName)
                                .font(.system(size: 11.5, weight: entry.isLoaded ? .semibold : .medium))
                                .foregroundStyle(
                                    entry.fits
                                        ? HudInk.primary(colorScheme)
                                        : HudInk.muted(colorScheme)
                                )
                                .lineLimit(1)

                            Spacer(minLength: 4)

                            if entry.cached {
                                Text("cached")
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundStyle(HudInk.ready(colorScheme))
                            }

                            Text(entry.ramLabel)
                                .font(.system(size: 10.5, design: .monospaced).monospacedDigit())
                                .foregroundStyle(
                                    entry.fits ? HudInk.secondary(colorScheme) : HudInk.warning(colorScheme)
                                )
                        }
                        .padding(.horizontal, 7)
                        .padding(.vertical, 4.5)
                        .background(
                            entry.isLoaded
                                ? Color.primary.opacity(colorScheme == .dark ? 0.14 : 0.09)
                                : Color.primary.opacity(colorScheme == .dark ? 0.04 : 0.03),
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(QuietPressButtonStyle(pressedScale: 0.985))
                    .help(
                        entry.fits
                            ? "Hot-swap :\(String(inst.port)) to \(entry.repo)"
                            : "\(entry.repo) (\(entry.ramLabel)) may exceed free RAM on this Mac"
                    )
                }
            }

            HStack(spacing: 6) {
                TextField("org/hf-model-repo", text: $customModelRepo)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(HudInk.primary(colorScheme))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4.5)
                    .background(
                        Color.primary.opacity(colorScheme == .dark ? 0.09 : 0.06),
                        in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                    )
                    .onSubmit {
                        submitCustomModel(port: inst.port)
                    }

                QuietCapsuleButton(
                    title: "Load",
                    systemName: "arrow.down.circle",
                    isDisabled: customModelRepo.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    help: "Load custom Hugging Face MLX repo on :\(String(inst.port))"
                ) {
                    submitCustomModel(port: inst.port)
                }
            }
            .padding(.top, 2)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color.primary.opacity(colorScheme == .dark ? 0.08 : 0.05))
    }

    private func submitCustomModel(port: Int) {
        let trimmed = customModelRepo.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        customModelRepo = ""
        withAnimation(HudMotion.expand) {
            switcherPort = nil
        }
        store.reloadInstance(port: port, modelRepo: trimmed, mode: "dflash")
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
            if let ctx = inst.contextWindowShort {
                parts.append(inst.maxOutputTokens > 0
                    ? "\(ctx.replacingOccurrences(of: " ctx", with: "")) in · \(ByteFormatter.tokensCompact(inst.maxOutputTokens)) out"
                    : ctx)
            }

            return parts.isEmpty ? "—" : parts.joined(separator: " · ")
        }()

        let kernelText: String = {
            if let fbr = inst.fallbackReason, !fbr.isEmpty {
                return "Fallback: \(fbr)"
            }
            var tags: [String] = []
            if inst.turboFamily == "qwen4_moe" {
                tags.append(inst.nativeQsa == true ? "QSA ON" : "M3-OFF Turbo")
                if let w = inst.turboWidth { tags.append("w=\(w)") }
                if let fr = inst.frspecVocab, fr > 0 {
                    tags.append("FR \(ByteFormatter.tokensCompact(fr))")
                }
            } else {
                if inst.megaMoe { tags.append("Mega-MoE") }
                if inst.qrsg { tags.append("QRSG") }
                if let spd = inst.cpuSplitSpeedup, spd > 1.01, tags.count < 2 {
                    tags.append(String(format: "CPU +%.1f%%", (spd - 1.0) * 100))
                }
                if tags.isEmpty, let prec = inst.turboPrecision { tags.append(prec) }
            }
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
            spacing: 8
        ) {
            kvItem("DRAFTER", drafterText)
            kvItem("CONTEXT", contextText).help("Reasoning effort: \(inst.reasoningEffort ?? "default")")
            kvItem("KERNELS", kernelText)
            kvItem("PEAK / KV PREFIX", peakCacheText)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    private func kvItem(_ key: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(key)
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(HudInk.muted(colorScheme))
            Text(value)
                .font(.system(size: 12, design: .monospaced).monospacedDigit())
                .foregroundStyle(HudInk.primary(colorScheme))
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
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
            VStack(alignment: .leading, spacing: 11) {
                // GPU Section
                VStack(alignment: .leading, spacing: 5.5) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("\(shortChipName) GPU")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(HudInk.primary(colorScheme))

                        Spacer(minLength: 4)

                        Text(gpuHeadlineStat)
                            .font(.system(size: 12, weight: hw.gpuDevicePct >= 80 ? .semibold : .medium, design: .monospaced).monospacedDigit())
                            .foregroundStyle(
                                hw.gpuDevicePct >= 92
                                    ? HudInk.warning(colorScheme)
                                    : (hw.gpuDevicePct >= 80 ? HudInk.primary(colorScheme) : HudInk.secondary(colorScheme))
                            )
                    }

                    SmoothMorphLayout(activeTag: isDetailed ? "detailed" : "compact") {
                        if isDetailed {
                            VStack(alignment: .leading, spacing: 5.5) {
                                HStack(spacing: 6) {
                                    Text(gpuDetailedSubline)
                                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                        .foregroundStyle(HudInk.muted(colorScheme))
                                        .lineLimit(1)

                                    Spacer(minLength: 4)

                                    if hw.gpuPowerWatts != nil {
                                        Button {
                                            withAnimation(HudMotion.hover) {
                                                gpuChartMode = (gpuChartMode == .utilization) ? .power : .utilization
                                            }
                                        } label: {
                                            HStack(spacing: 2) {
                                                Text("%")
                                                    .foregroundStyle(gpuChartMode == .utilization ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                                                Text("/")
                                                    .foregroundStyle(HudInk.muted(colorScheme))
                                                Text("W")
                                                    .foregroundStyle(gpuChartMode == .power ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                                            }
                                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                                            .contentShape(Rectangle())
                                        }
                                        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.94))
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
                                .frame(height: 28)
                                .padding(.top, 1)
                            }
                            .morphBranchTag("detailed")
                            .transition(.opacity)
                        } else {
                            QuietProgressBar(
                                fraction: hw.gpuDevicePct / 100.0,
                                tint: hw.gpuDevicePct >= 92 ? HudInk.warning(colorScheme) : nil,
                                height: 5.5
                            )
                            .morphBranchTag("compact")
                            .transition(.opacity)
                        }
                    }
                    .clipped()
                }

                VStack(alignment: .leading, spacing: 3.5) {
                    HStack {
                        Label("Fans", systemImage: "fanblades")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(HudInk.primary(colorScheme))
                        Spacer()
                        Text(store.fanStatus)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(HudInk.secondary(colorScheme))
                    }
                    if !store.fanDetail.isEmpty {
                        Text(store.fanDetail)
                            .font(.system(size: 11).monospacedDigit())
                            .foregroundStyle(HudInk.muted(colorScheme))
                    }
                }
                .help("MLXMonitor requests 60% fan speed when two or more model instances are ready.")

                // Unified Memory Section
                VStack(alignment: .leading, spacing: 5.5) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("Unified Memory")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(HudInk.primary(colorScheme))

                        Spacer(minLength: 4)

                        HStack(spacing: 4) {
                            Text("\(ByteFormatter.gbCompact(hw.usedMemoryBytes)) / \(ByteFormatter.gbCompact(hw.totalMemoryBytes))")
                                .font(.system(size: 12, weight: .medium, design: .monospaced).monospacedDigit())
                                .foregroundStyle(HudInk.primary(colorScheme))

                            if isDetailed || hw.memoryPressure != .normal {
                                Text("· \(hw.memoryPressure.rawValue.capitalized)")
                                    .font(.system(size: 11, weight: hw.memoryPressure == .normal ? .regular : .semibold, design: .monospaced))
                                    .foregroundStyle(pressureColor(hw.memoryPressure))
                            }
                        }
                    }

                    // High-contrast two-tone monochrome bar (MLX primary, OS secondary)
                    GeometryReader { geo in
                        let w = geo.size.width
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(HudInk.barTrack(colorScheme))

                            HStack(spacing: 1.5) {
                                if mlxFrac > 0.003 {
                                    Rectangle()
                                        .fill(HudInk.primary(colorScheme).opacity(0.92))
                                        .frame(width: max(2, w * CGFloat(mlxFrac)))
                                }
                                if macFrac > 0.003 {
                                    Rectangle()
                                        .fill(Color.primary.opacity(colorScheme == .dark ? 0.48 : 0.42))
                                        .frame(width: max(2, w * CGFloat(macFrac)))
                                }
                                Spacer(minLength: 0)
                            }
                            .clipShape(Capsule())
                        }
                    }
                    .frame(height: 5.5)
                    .animation(HudMotion.bar, value: mlxFrac)
                    .animation(HudMotion.bar, value: macFrac)

                    // Zero-truncation memory breakdown
                    SmoothMorphLayout(activeTag: isDetailed ? "detailed" : "compact") {
                        if isDetailed {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack(spacing: 0) {
                                    Text("MLX \(ByteFormatter.gbTenth(mlxBytes)) · OS \(ByteFormatter.gbTenth(macOSBytes)) · Free \(ByteFormatter.gbTenth(freeBytes))")
                                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                        .foregroundStyle(HudInk.secondary(colorScheme))
                                    Spacer(minLength: 0)
                                }

                                HStack(spacing: 6) {
                                    Text("App \(ByteFormatter.gbShort(hw.appMemoryBytes)) · Wir \(ByteFormatter.gbShort(hw.wiredMemoryBytes)) · Cmp \(ByteFormatter.gbShort(hw.compressedMemoryBytes))")
                                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                        .foregroundStyle(HudInk.muted(colorScheme))
                                    Spacer(minLength: 4)
                                    if hw.swapUsedBytes > 64 * 1_048_576 {
                                        Text("Swp \(ByteFormatter.gbTenth(hw.swapUsedBytes))")
                                            .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                                            .foregroundStyle(HudInk.warning(colorScheme))
                                    }
                                }
                            }
                            .morphBranchTag("detailed")
                            .transition(.opacity)
                        } else {
                            HStack(spacing: 6) {
                                Text("MLX \(ByteFormatter.gbTenth(mlxBytes)) · OS \(ByteFormatter.gbTenth(macOSBytes)) · Free \(ByteFormatter.gbTenth(freeBytes))")
                                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                    .foregroundStyle(HudInk.secondary(colorScheme))
                                Spacer(minLength: 4)
                                if hw.swapUsedBytes > 64 * 1_048_576 {
                                    Text("Swp \(ByteFormatter.gbTenth(hw.swapUsedBytes))")
                                        .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                                        .foregroundStyle(HudInk.warning(colorScheme))
                                }
                            }
                            .morphBranchTag("compact")
                            .transition(.opacity)
                        }
                    }
                    .clipped()
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)

            HairlineDivider()

            // Footer Bar inside Tile 2
            serviceBar
            HairlineDivider()
            footerBar
        }
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .animation(HudMotion.tabSwitch, value: store.displayDensity)
    }

    private var serviceBar: some View {
        VStack(spacing: 6) {
            ForEach(LocalService.allCases, id: \.self) { service in
                HStack(spacing: 10) {
                    Text(service.rawValue).fontWeight(.medium)
                    if service == .router {
                        Text(store.readySlots.map { "\($0) ready" } ?? "Offline")
                            .foregroundStyle(HudInk.secondary(colorScheme))
                            .monospacedDigit()
                    }
                    Spacer(minLength: 2)
                    ForEach(ServiceAction.allCases, id: \.self) { action in
                        Button(action.rawValue) { store.control(action, service) }
                            .buttonStyle(.plain)
                            .foregroundStyle(HudInk.primary(colorScheme))
                            .accessibilityLabel("\(action.rawValue) \(service.rawValue)")
                            .disabled(store.changingService)
                    }
                }
            }
        }
        .font(.system(size: 12))
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
    }

    private var footerBar: some View {
        let totalSheds = store.instances.reduce(0) { $0 + $1.memoryGuardSheds }
        return HStack(spacing: 6) {
            CompactSegmentedSwitch(selection: $store.displayDensity)

            if totalSheds > 0 {
                Text("\(totalSheds)s")
                    .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.warning(colorScheme))
                    .help("\(totalSheds) memory guard cache shed(s)")
            }

            Spacer(minLength: 4)

            FooterTextButton(
                title: "Pin",
                isActive: store.isPinned,
                help: store.isPinned ? "Unpin HUD (return to menu bar)" : "Pin HUD floating on screen (draggable)"
            ) {
                withAnimation(HudMotion.hover) {
                    store.isPinned.toggle()
                }
            }

            Menu {
                Toggle("Launch at Login", isOn: Binding(get: { store.loginEnabled }, set: store.setLogin))
                Divider()
                Button("Open Server Log") { store.openLog(path: MonitorStore.baseDataDir + "/server.log") }
                Button("Open Router Log") { store.openLog(path: MonitorStore.baseDataDir + "/router.log") }
                Button("Open Monitor Log") { store.openLog(path: MonitorStore.baseDataDir + "/monitor.log") }
                Button("Router Status") {
                    if let url = URL(string: "http://127.0.0.1:18128/health") { NSWorkspace.shared.open(url) }
                }
                Button(store.runningDoctor ? "Doctor in progress…" : "Run Doctor") { store.runDoctor() }
                    .disabled(store.runningDoctor)
            } label: {
                Label("Settings", systemImage: "gearshape")
            }
            .menuStyle(.borderlessButton)
            .fixedSize()

            FooterTextButton(
                title: "Quit",
                help: "Quit MLXMonitor"
            ) {
                NSApp.terminate(nil)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8.5)
        .background(Color.primary.opacity(colorScheme == .dark ? 0.06 : 0.04))
    }

    // MARK: - Formatting & Helpers

    private func toggleExpanded(_ port: Int) {
        withAnimation(HudMotion.expand) {
            if expandedPorts.contains(port) {
                expandedPorts.remove(port)
            } else {
                expandedPorts.insert(port)
            }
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
        if inst.state == .stopped { return "offline" }
        if inst.state == .generating {
            let streams = max(1, max(inst.activeRequests, inst.activeStreamIds))
            var parts = ["\(streams) stream\(streams == 1 ? "" : "s")"]
            if let m = inst.mode { parts.insert(m, at: 0) }
            if inst.liveEmittedPerRound > 0.1 {
                parts.append(String(format: "%.2f tok/rd", inst.liveEmittedPerRound))
            }
            if let fbr = inst.fallbackReason, !fbr.isEmpty {
                parts.append("fallback")
            }
            return parts.joined(separator: " · ")
        }
        var parts: [String] = []
        if let m = inst.mode { parts.append(m) }
        if inst.turboFamily == "qwen4_moe" {
            parts.append(inst.nativeQsa == true ? "QSA" : "M3-OFF")
        } else if let p = inst.turboPrecision {
            parts.append(p)
        }
        if let fbr = inst.fallbackReason, !fbr.isEmpty {
            parts.append("fallback")
        }
        if inst.effectiveMemoryBytes > 0 {
            parts.append(ByteFormatter.gbTenth(inst.effectiveMemoryBytes))
        }
        return parts.isEmpty ? "mlx-dspark" : parts.joined(separator: " · ")
    }

    private func multiMetaLine(_ inst: ModelInstanceSnapshot) -> String {
        if inst.state == .stopped { return "offline" }
        var parts: [String] = []
        if let m = inst.mode { parts.append(m) }
        if inst.state == .generating && inst.liveAcceptLen > 0.1 {
            parts.append(String(format: "%.1f tok/rd", inst.liveAcceptLen))
        } else if let p = inst.turboPrecision {
            parts.append(p)
        }
        if inst.effectiveMemoryBytes > 0 {
            parts.append(ByteFormatter.gbTenth(inst.effectiveMemoryBytes))
        }
        return parts.isEmpty ? "mlx-dspark" : parts.joined(separator: " · ")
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
                .font(.system(size: 12, weight: .semibold, design: .monospaced).monospacedDigit())
                .foregroundStyle(HudInk.warning(colorScheme))
                .contentTransition(.numericText())
        case .generating:
            Text(String(format: "%.1f t/s", inst.liveTps))
                .font(.system(size: 12, weight: .semibold, design: .monospaced).monospacedDigit())
                .foregroundStyle(HudInk.primary(colorScheme))
                .contentTransition(.numericText())
        case .prefilling:
            if let pf = inst.prefillProgress {
                Text("pf \(Int((pf.fraction * 100).rounded()))%")
                    .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.accent(colorScheme))
            } else {
                Text("Prefill")
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(HudInk.accent(colorScheme))
            }
        case .ready:
            let readyLabel: String = {
                if preferAvgInDetailed && inst.meanDecodeTps > 0 {
                    return String(format: "avg %.1f t/s", inst.meanDecodeTps)
                } else if store.instances.count == 1 {
                    return "0.0 t/s"
                } else {
                    return "Idle"
                }
            }()
            Text(readyLabel)
                .font(.system(size: 11, design: .monospaced).monospacedDigit())
                .foregroundStyle(HudInk.secondary(colorScheme))
        case .noModel:
            Text("Unloaded")
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.muted(colorScheme))
        case .error:
            Text("Error")
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundStyle(HudInk.critical(colorScheme))
        case .stopped:
            Text("Stopped")
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.muted(colorScheme))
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
                if inst.state.isReadyLike {
                    let isVerifying = (store.verifyingPort == inst.port)
                    let isVerified = (store.verifiedPort == inst.port)
                    BorderlessIconButton(
                        systemName: isVerified ? "checkmark.seal.fill" : "checkmark.shield",
                        tint: isVerified
                            ? HudInk.ready(colorScheme)
                            : (isVerifying ? HudInk.accent(colorScheme) : nil),
                        help: isVerifying
                            ? "Running live verification prompt…"
                            : "Verify model health & live tok/s on :\(String(inst.port))"
                    ) {
                        store.verifyInstance(port: inst.port)
                    }
                }

                if !inst.state.isLoadingLike {
                    BorderlessIconButton(
                        systemName: "arrow.left.arrow.right",
                        tint: switcherPort == inst.port ? HudInk.primary(colorScheme) : nil,
                        help: "Switch or download a model on :\(String(inst.port))"
                    ) {
                        let opening = (switcherPort != inst.port)
                        if opening {
                            store.refreshModelCatalog(port: inst.port)
                        }
                        withAnimation(HudMotion.expand) {
                            snippetPort = nil
                            switcherPort = opening ? inst.port : nil
                        }
                    }

                    BorderlessIconButton(
                        systemName: store.copiedPort == inst.port ? "checkmark" : "doc.on.doc",
                        tint: store.copiedPort == inst.port
                            ? HudInk.ready(colorScheme)
                            : (snippetPort == inst.port ? HudInk.primary(colorScheme) : nil),
                        help: "Copy runnable \(store.snippetFormat.label) query for :\(String(inst.port)) and show examples"
                    ) {
                        store.copyQuerySnippet(port: inst.port, model: inst.modelName)
                        withAnimation(HudMotion.expand) {
                            switcherPort = nil
                            snippetPort = inst.port
                        }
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
        case .booting, .loading, .warmingUp: return HudInk.warning(colorScheme)
        case .generating, .prefilling: return HudInk.accent(colorScheme)
        case .ready: return HudInk.ready(colorScheme)
        case .noModel, .stopped: return HudInk.muted(colorScheme)
        case .error: return HudInk.critical(colorScheme)
        }
    }

    private func pressureColor(_ level: MemoryPressureLevel) -> Color {
        switch level {
        case .normal: return HudInk.secondary(colorScheme)
        case .warn: return HudInk.warning(colorScheme)
        case .critical: return HudInk.critical(colorScheme)
        case .unknown: return HudInk.muted(colorScheme)
        }
    }
}
