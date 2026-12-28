import AppKit
import SwiftUI
import XCTest
import MLXMonitorCore
@testable import MLXMonitor

/// Optional documentation capture. Only the native panel enters the image.
@MainActor
final class LivePanelTests: XCTestCase {
    func testLivePanel() async throws {
        guard let path = ProcessInfo.processInfo.environment["MLX_CAPTURE_DIR"] else { return }
        _ = NSApplication.shared
        let directory = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let store = MonitorStore()
        let previous = store.displayDensity
        store.displayDensity = .detailed
        store.start()
        defer { store.stop(); store.displayDensity = previous }
        store.isPopoverOpen = true
        try await Task.sleep(for: .seconds(2))
        try XCTSkipIf(store.readyInstances.isEmpty, "A local server must be ready.")
        let window = NSWindow(contentRect: NSRect(x: -30_000, y: -30_000, width: 408, height: 760),
                              styleMask: .borderless, backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        defer { window.close() }
        var height = CGFloat.zero
        let view = VStack(spacing: 0) {
            MenuReadout(store: store).frame(height: 26)
            Divider()
            PopoverView(store: store) { height = $0.height }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        let host = NSHostingView(rootView: view)
        host.sizingOptions = []
        window.contentView = host
        window.orderFrontRegardless()
        for theme in ["light", "dark"] {
            window.appearance = NSAppearance(named: theme == "dark" ? .darkAqua : .aqua)
            try await Task.sleep(for: .milliseconds(650))
            XCTAssertGreaterThan(height, 200)
            XCTAssertLessThanOrEqual(height, 760)
            let size = NSSize(width: 408, height: 645)
            window.setContentSize(size)
            for index in 0..<24 {
                try await Task.sleep(for: .milliseconds(250))
                host.layoutSubtreeIfNeeded()
                XCTAssertLessThanOrEqual(height, size.height - 27)
                let bitmap = try XCTUnwrap(NSBitmapImageRep(
                    bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2), pixelsHigh: Int(size.height * 2),
                    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
                bitmap.size = size
                host.cacheDisplay(in: host.bounds, to: bitmap)
                let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                try data.write(to: directory.appendingPathComponent(String(format: "%@-%02d.png", theme, index)))
            }
        }
    }
}


private struct MenuReadout: View {
    let store: MonitorStore

    var body: some View {
        let button = NSStatusBarButton(frame: .zero)
        let presentation = MenuBarPresenter.derive(
            instances: store.instances, hardware: store.hardware, displayDensity: store.displayDensity)
        StatusBarRenderer().apply(presentation, to: button)
        return HStack(spacing: 4) {
            if let dot = button.image { Image(nsImage: dot) }
            Text(AttributedString(button.attributedTitle))
        }
    }
}
