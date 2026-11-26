import SwiftUI

/// M3 — Pure Monochrome Typographic macOS menu bar indicator.
/// Blends natively beside macOS system icons with zero dark pill box, zero halos,
/// and zero candy-colored micro-bars.
struct StatusBarView: View {
    @ObservedObject var store: MonitorStore

    var body: some View {
        HStack(spacing: 5.5) {
            if let loader = store.loadingInstances.first {
                loadingState(loader)
            } else if !store.activeInstances.isEmpty {
                activeState
            } else if !store.readyInstances.isEmpty {
                idleState
            } else {
                stoppedState
            }
        }
        .padding(.horizontal, 5)
        .frame(height: 22)
        .fixedSize()
    }

    // MARK: - States

    @ViewBuilder
    private func loadingState(_ loader: ModelInstanceSnapshot) -> some View {
        let pct = Int((loader.effectiveLoadPercent * 100).rounded())
        let readyCount = store.readyInstances.count
        let loadingCount = store.loadingInstances.count

        QuietStatusDot(color: .orange, size: 5.5)

        if readyCount > 0 && store.aggregateLiveTps > 0.5 {
            Text("\(readyCount)× \(formatTps(store.aggregateLiveTps))")
                .font(.system(size: 11.5, weight: .semibold, design: .monospaced).monospacedDigit())
                .foregroundStyle(.primary)
                .contentTransition(.numericText())
        } else if readyCount > 0 {
            Text("\(readyCount)+\(loadingCount) · \(pct)%")
                .font(.system(size: 11.5, weight: .medium, design: .monospaced).monospacedDigit())
                .foregroundStyle(.primary)
                .contentTransition(.numericText())
        } else {
            Text("MLX \(pct)%")
                .font(.system(size: 11.5, weight: .medium, design: .monospaced).monospacedDigit())
                .foregroundStyle(.primary)
                .contentTransition(.numericText())
        }
    }

    @ViewBuilder
    private var activeState: some View {
        let readyCount = store.readyInstances.count
        let tps = store.aggregateLiveTps
        let isPrefillingOnly = tps <= 0.5

        QuietStatusDot(color: Color(red: 0.36, green: 0.65, blue: 1.0), size: 5.5)

        if isPrefillingOnly {
            if let pf = store.instances.compactMap({ $0.prefillProgress }).first {
                Text("pf \(Int((pf.fraction * 100).rounded()))%")
                    .font(.system(size: 11.5, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(.primary)
                    .contentTransition(.numericText())
            } else {
                Text("prefill")
                    .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(.primary)
            }
        } else if readyCount > 1 {
            Text("\(readyCount)× \(formatTps(tps))")
                .font(.system(size: 11.5, weight: .semibold, design: .monospaced).monospacedDigit())
                .foregroundStyle(.primary)
                .contentTransition(.numericText())
        } else {
            Text(formatTps(tps))
                .font(.system(size: 11.5, weight: .semibold, design: .monospaced).monospacedDigit())
                .foregroundStyle(.primary)
                .contentTransition(.numericText())
        }
    }

    @ViewBuilder
    private var idleState: some View {
        let readyCount = store.readyInstances.count
        let memStr = ByteFormatter.gbShort(store.totalMlxMemoryBytes)
        let warnPressure = (store.hardware.memoryPressure == .warn || store.hardware.memoryPressure == .critical)

        QuietStatusDot(
            color: warnPressure
                ? (store.hardware.memoryPressure == .critical ? .red : .orange)
                : .primary.opacity(0.86),
            size: 5
        )

        if readyCount > 1 {
            Text("\(readyCount)× \(memStr)")
                .font(.system(size: 11.5, weight: .medium, design: .monospaced).monospacedDigit())
                .foregroundStyle(.primary)
        } else {
            Text("MLX \(memStr)")
                .font(.system(size: 11.5, weight: .medium, design: .monospaced).monospacedDigit())
                .foregroundStyle(.primary)
        }

        if store.displayDensity == .detailed {
            Text("\(Int(store.hardware.gpuDevicePct.rounded()))%")
                .font(.system(size: 11, weight: .regular, design: .monospaced).monospacedDigit())
                .foregroundStyle(.secondary)
                .contentTransition(.numericText())
        }
    }

    @ViewBuilder
    private var stoppedState: some View {
        let hasErr = store.instances.contains {
            if case .error = $0.state { return true }
            return false
        }
        if hasErr {
            QuietStatusDot(color: .red, size: 5.5)
            Text("MLX ERR")
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(.primary)
        } else {
            QuietStatusDot(color: .secondary.opacity(0.65), size: 5, outlined: true)
            Text("MLX")
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private func formatTps(_ tps: Double) -> String {
        if tps >= 100 {
            return String(format: "%.0f t/s", tps)
        }
        return String(format: "%.1f t/s", tps)
    }
}
