import SwiftUI

// MARK: - Quiet Semantic Status Dot (Zero Halo, Zero Idle Animation)

struct QuietStatusDot: View {
    let color: Color
    var size: CGFloat = 6
    var outlined: Bool = false

    var body: some View {
        if outlined {
            Circle()
                .strokeBorder(color, lineWidth: 1.1)
                .frame(width: size, height: size)
        } else {
            Circle()
                .fill(color)
                .frame(width: size, height: size)
        }
    }
}

// MARK: - Crisp 1pt Monochrome Vector Trace (Zero Blur, Zero Box)

struct TraceView: View {
    let values: [Double]
    let minMaxFloor: Double
    let unitSuffix: String
    var showMidline: Bool = true
    var interactiveScrub: Bool = true

    @State private var hoverX: CGFloat? = nil

    private var peakValue: Double {
        values.max() ?? 0
    }

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let maxVal = max(minMaxFloor, peakValue * 1.12)
            let count = values.count
            let hoverIndex: Int? = {
                guard interactiveScrub, let hx = hoverX, count > 1, w > 1 else { return nil }
                let frac = min(1.0, max(0.0, hx / w))
                return Int((frac * CGFloat(count - 1)).rounded())
            }()

            ZStack(alignment: .topTrailing) {
                if count > 1 && w > 4 && h > 4 {
                    Canvas { ctx, size in
                        let cw = size.width
                        let ch = size.height
                        let padTop: CGFloat = 3
                        let padBottom: CGFloat = 2
                        let usableH = max(1, ch - padTop - padBottom)

                        if showMidline {
                            let midY = padTop + usableH * 0.5
                            var mid = Path()
                            mid.move(to: CGPoint(x: 0, y: midY))
                            mid.addLine(to: CGPoint(x: cw, y: midY))
                            ctx.stroke(
                                mid,
                                with: .color(.primary.opacity(0.08)),
                                style: StrokeStyle(lineWidth: 0.5, dash: [2, 3])
                            )
                        }

                        let pts: [CGPoint] = values.enumerated().map { idx, val in
                            let x = cw * CGFloat(idx) / CGFloat(count - 1)
                            let norm = min(1.0, max(0.0, val / maxVal))
                            let y = padTop + usableH * (1.0 - CGFloat(norm))
                            return CGPoint(x: x, y: y)
                        }

                        let curve = smoothCurvePath(points: pts)
                        ctx.stroke(
                            curve,
                            with: .color(.primary.opacity(0.80)),
                            style: StrokeStyle(lineWidth: 1.25, lineCap: .round, lineJoin: .round)
                        )

                        if let idx = hoverIndex, idx >= 0 && idx < pts.count {
                            let pt = pts[idx]
                            var vLine = Path()
                            vLine.move(to: CGPoint(x: pt.x, y: 0))
                            vLine.addLine(to: CGPoint(x: pt.x, y: ch))
                            ctx.stroke(
                                vLine,
                                with: .color(.primary.opacity(0.28)),
                                style: StrokeStyle(lineWidth: 0.75, dash: [2, 2])
                            )
                            let dotRect = CGRect(x: pt.x - 2.2, y: pt.y - 2.2, width: 4.4, height: 4.4)
                            ctx.fill(Path(ellipseIn: dotRect), with: .color(.primary))
                        }
                    }

                    if let idx = hoverIndex, idx >= 0 && idx < values.count {
                        Text(formatSample(values[idx]))
                            .font(.system(size: 9, weight: .semibold, design: .monospaced).monospacedDigit())
                            .foregroundStyle(.primary)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(.ultraThinMaterial, in: Capsule())
                    }
                }
            }
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                guard interactiveScrub else { return }
                switch phase {
                case .active(let loc):
                    hoverX = loc.x
                case .ended:
                    hoverX = nil
                }
            }
        }
    }

    private func formatSample(_ value: Double) -> String {
        if unitSuffix == "%" {
            return "\(Int(value.rounded()))%"
        }
        if value >= 100 {
            return String(format: "%.0f%@", value, unitSuffix)
        }
        return String(format: "%.1f%@", value, unitSuffix)
    }

    private func smoothCurvePath(points: [CGPoint]) -> Path {
        var path = Path()
        guard points.count >= 2 else { return path }
        path.move(to: points[0])
        if points.count == 2 {
            path.addLine(to: points[1])
            return path
        }
        for i in 0..<(points.count - 1) {
            let p0 = points[max(0, i - 1)]
            let p1 = points[i]
            let p2 = points[i + 1]
            let p3 = points[min(points.count - 1, i + 2)]

            let cp1x = p1.x + (p2.x - p0.x) / 6.0
            let cp1y = clampY(p1.y + (p2.y - p0.y) / 6.0, a: p1.y, b: p2.y)
            let cp2x = p2.x - (p3.x - p1.x) / 6.0
            let cp2y = clampY(p2.y - (p3.y - p1.y) / 6.0, a: p1.y, b: p2.y)

            path.addCurve(to: p2, control1: CGPoint(x: cp1x, y: cp1y), control2: CGPoint(x: cp2x, y: cp2y))
        }
        return path
    }

    private func clampY(_ y: CGFloat, a: CGFloat, b: CGFloat) -> CGFloat {
        min(max(a, b), max(min(a, b), y))
    }
}

// MARK: - Speculative Draft Acceptance Pips (Monochrome)

struct SpecDraftPips: View {
    let maxSlots: Int
    let acceptedAvg: Double

    var body: some View {
        let slots = max(1, min(12, maxSlots))
        let fillLevel = min(Double(slots), max(0, acceptedAvg))
        HStack(spacing: 3) {
            ForEach(0..<slots, id: \.self) { idx in
                let pipFill = min(1.0, max(0.0, fillLevel - Double(idx)))
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.primary.opacity(0.13))
                    if pipFill > 0.05 {
                        Capsule()
                            .fill(Color.primary.opacity(0.84))
                            .scaleEffect(x: CGFloat(pipFill), y: 1.0, anchor: .leading)
                    }
                }
                .frame(height: 3)
            }
        }
    }
}

// MARK: - Quiet Linear Bar (Monochrome or Semantic Tint, Zero Shimmer)

struct QuietProgressBar: View {
    let fraction: Double
    var tint: Color = .primary.opacity(0.84)
    var height: CGFloat = 4

    private var clamped: CGFloat {
        CGFloat(min(1.0, max(0.0, fraction)))
    }

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(Color.primary.opacity(0.11))
                if clamped > 0.005 {
                    Capsule()
                        .fill(tint)
                        .frame(width: max(height, geo.size.width * clamped))
                }
            }
        }
        .frame(height: height)
        .animation(.easeOut(duration: 0.25), value: clamped)
    }
}

// MARK: - Compact Quiet Segmented Switch

struct CompactSegmentedSwitch: View {
    @Binding var selection: DisplayDensity
    @Namespace private var ns

    var body: some View {
        HStack(spacing: 1) {
            segment(.compact, label: "Compact")
            segment(.detailed, label: "Detailed")
        }
        .padding(2)
        .background(Color.primary.opacity(0.075), in: RoundedRectangle(cornerRadius: 7, style: .continuous))
    }

    private func segment(_ value: DisplayDensity, label: String) -> some View {
        let selected = (selection == value)
        return Button {
            withAnimation(.spring(response: 0.24, dampingFraction: 0.84)) {
                selection = value
            }
        } label: {
            Text(label)
                .font(.system(size: 10.5, weight: selected ? .semibold : .regular))
                .foregroundStyle(selected ? .primary : .secondary)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background {
                    if selected {
                        RoundedRectangle(cornerRadius: 5.5, style: .continuous)
                            .fill(Color.primary.opacity(0.15))
                            .matchedGeometryEffect(id: "densitySwitch", in: ns)
                    }
                }
        }
        .buttonStyle(.plain)
    }
}

// MARK: - Quiet Controls (Borderless Icons, Subtle Capsule, Footer Text Actions)

struct BorderlessIconButton: View {
    let systemName: String
    var tint: Color? = nil
    let help: String
    let action: () -> Void

    @State private var hovered = false

    var body: some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(foreground)
                .frame(width: 21, height: 21)
                .background(
                    hovered ? Color.primary.opacity(0.11) : Color.clear,
                    in: RoundedRectangle(cornerRadius: 5, style: .continuous)
                )
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .help(help)
    }

    private var foreground: Color {
        if let tint { return hovered ? tint : tint.opacity(0.85) }
        return hovered ? .primary : .secondary
    }
}

struct QuietCapsuleButton: View {
    let title: String
    var systemName: String? = nil
    var isDisabled: Bool = false
    let help: String
    let action: () -> Void

    @State private var hovered = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 3.5) {
                if let systemName {
                    Image(systemName: systemName)
                        .font(.system(size: 9.5, weight: .semibold))
                }
                Text(title)
                    .font(.system(size: 10.5, weight: .medium))
            }
            .foregroundStyle(isDisabled ? .tertiary : .primary)
            .padding(.horizontal, 9)
            .padding(.vertical, 3.5)
            .background(
                Color.primary.opacity(hovered && !isDisabled ? 0.15 : 0.085),
                in: Capsule()
            )
            .overlay(
                Capsule()
                    .strokeBorder(Color.primary.opacity(hovered && !isDisabled ? 0.22 : 0.13), lineWidth: 0.6)
            )
        }
        .buttonStyle(.plain)
        .disabled(isDisabled)
        .onHover { hovered = $0 }
        .help(help)
    }
}

struct FooterTextButton: View {
    let title: String
    var isActive: Bool = false
    let help: String
    let action: () -> Void

    @State private var hovered = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 3.5) {
                if isActive {
                    Circle()
                        .fill(Color.primary)
                        .frame(width: 4, height: 4)
                }
                Text(title)
                    .font(.system(size: 10.5, weight: isActive ? .semibold : .medium))
                    .foregroundStyle(isActive || hovered ? .primary : .secondary)
            }
            .padding(.horizontal, 5)
            .padding(.vertical, 3)
            .background(
                hovered ? Color.primary.opacity(0.09) : Color.clear,
                in: RoundedRectangle(cornerRadius: 5, style: .continuous)
            )
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .help(help)
    }
}
