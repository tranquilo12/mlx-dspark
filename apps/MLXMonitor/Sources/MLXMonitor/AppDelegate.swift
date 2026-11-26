import AppKit
import SwiftUI

/// Pass-through hosting view so clicking anywhere on the custom menu bar widget
/// activates `NSStatusBarButton` reliably with native macOS highlight behavior.
final class ClickThroughHostingView<Content: View>: NSHostingView<Content> {
    override func hitTest(_ point: NSPoint) -> NSView? {
        return nil
    }
}

/// Floating, borderless, transparent HUD panel that hosts macOS 27 Liquid Glass slabs
/// just like native Control Center — no dated triangular popover beak, real desktop refraction,
/// smooth spring presentation, and optional draggable Pin-to-Desktop mode.
final class GlassHUDPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 376, height: 340),
            styleMask: [.borderless, .nonactivatingPanel, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        level = .statusBar
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        isReleasedWhenClosed = false
        hidesOnDeactivate = false
        isMovableByWindowBackground = false
        animationBehavior = .none
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var statusItem: NSStatusItem?
    private var statusHostingView: ClickThroughHostingView<StatusBarView>?
    private var hudPanel: GlassHUDPanel?
    private var hudHostingView: NSHostingView<PopoverView>?
    private let store = MonitorStore()

    private var globalClickMonitor: Any?
    private var localKeyMonitor: Any?
    private var lastCloseTime: CFAbsoluteTime = 0
    private let outerGutter: CGFloat = 16

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        self.statusItem = item

        if let button = item.button {
            let host = ClickThroughHostingView(rootView: StatusBarView(store: store))
            host.translatesAutoresizingMaskIntoConstraints = true
            host.frame = NSRect(x: 0, y: 0, width: 76, height: 22)
            button.addSubview(host)
            button.target = self
            button.action = #selector(statusItemClicked(_:))
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
            self.statusHostingView = host
        }

        let panel = GlassHUDPanel()
        panel.delegate = self

        let rootView = PopoverView(store: store) { [weak self] newSize in
            DispatchQueue.main.async {
                self?.resizePanelIfNeeded(to: newSize)
            }
        }
        let host = NSHostingView(rootView: rootView)
        host.wantsLayer = true
        host.layer?.backgroundColor = NSColor.clear.cgColor
        panel.contentView = host

        self.hudPanel = panel
        self.hudHostingView = host

        store.onStatusBarNeedsResize = { [weak self] in
            DispatchQueue.main.async {
                self?.updateStatusItemWidth()
            }
        }

        store.onPinnedChanged = { [weak self] pinned in
            DispatchQueue.main.async {
                self?.applyPinnedState(pinned)
            }
        }

        store.start()
        updateStatusItemWidth()
    }

    func applicationWillTerminate(_ notification: Notification) {
        removeEventMonitors()
        store.stop()
    }

    // MARK: - Status Item Sizing

    private func updateStatusItemWidth() {
        guard let item = statusItem, let host = statusHostingView, let button = item.button else { return }
        host.layoutSubtreeIfNeeded()
        let fit = host.fittingSize
        let width = max(46, ceil(fit.width) + 2)
        item.length = width
        let h = max(22, button.bounds.height)
        host.frame = NSRect(x: 0, y: (h - 22) / 2, width: width, height: 22)
    }

    // MARK: - Show / Hide Floating Liquid Glass HUD

    @objc private func statusItemClicked(_ sender: Any?) {
        if let event = NSApp.currentEvent, event.type == .rightMouseUp {
            showQuickContextMenu()
            return
        }
        toggleHUD()
    }

    private func toggleHUD() {
        guard let panel = hudPanel else { return }
        if panel.isVisible {
            closeHUD()
        } else {
            // Debounce if outside-click monitor just closed the panel on the same mouse click
            if CFAbsoluteTimeGetCurrent() - lastCloseTime < 0.14 {
                return
            }
            openHUD()
        }
    }

    private func openHUD() {
        guard let panel = hudPanel, let host = hudHostingView else { return }

        host.layoutSubtreeIfNeeded()
        let fit = host.fittingSize
        let panelSize = NSSize(
            width: max(376, ceil(fit.width)),
            height: max(220, ceil(fit.height))
        )

        let targetFrame = anchoredFrame(for: panelSize)
        var startFrame = targetFrame
        startFrame.origin.y += 10

        panel.setFrame(startFrame, display: false)
        panel.alphaValue = 0.0
        panel.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        store.isPopoverOpen = true

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.24
            ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.18, 0.92, 0.28, 1.0)
            panel.animator().alphaValue = 1.0
            panel.animator().setFrame(targetFrame, display: true)
        }

        installEventMonitors()
    }

    private func closeHUD() {
        guard let panel = hudPanel, panel.isVisible else { return }
        lastCloseTime = CFAbsoluteTimeGetCurrent()
        removeEventMonitors()
        store.isPopoverOpen = false

        var endFrame = panel.frame
        endFrame.origin.y += 6

        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.15
            ctx.timingFunction = CAMediaTimingFunction(name: .easeIn)
            panel.animator().alphaValue = 0.0
            panel.animator().setFrame(endFrame, display: true)
        }, completionHandler: { [weak self] in
            Task { @MainActor in
                guard let self, let panel = self.hudPanel, !self.store.isPopoverOpen else { return }
                panel.orderOut(nil)
            }
        })
    }

    private func anchoredFrame(for size: NSSize) -> NSRect {
        let buttonFrame = statusItem?.button?.window?.frame
        let screen = statusItem?.button?.window?.screen ?? NSScreen.main ?? NSScreen.screens.first
        let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)

        let x: CGFloat
        let y: CGFloat

        if let bf = buttonFrame {
            let centeredX = bf.midX - size.width / 2
            // Clamp inside screen bounds while respecting transparent shadow gutter
            let minX = visible.minX - outerGutter + 10
            let maxX = visible.maxX - size.width + outerGutter - 10
            x = min(maxX, max(minX, centeredX))

            // Top edge of visible glass slab sits cleanly 6pt beneath the menu bar
            y = bf.minY - 6 + outerGutter - size.height
        } else {
            x = visible.maxX - size.width + outerGutter - 12
            y = visible.maxY - size.height + outerGutter - 8
        }

        let clampedY = max(visible.minY - outerGutter + 8, y)
        return NSRect(x: round(x), y: round(clampedY), width: size.width, height: size.height)
    }

    private func resizePanelIfNeeded(to newSize: CGSize) {
        guard let panel = hudPanel else { return }
        let targetW = max(376, ceil(newSize.width))
        let targetH = max(200, ceil(newSize.height))
        let cur = panel.frame
        guard abs(cur.width - targetW) > 1 || abs(cur.height - targetH) > 1 else { return }

        // Keep top edge anchored steadily as drawers expand/collapse
        let newOriginY = cur.maxY - targetH
        let newOriginX = store.isPinned ? cur.origin.x : anchoredFrame(for: NSSize(width: targetW, height: targetH)).origin.x
        let updated = NSRect(x: round(newOriginX), y: round(newOriginY), width: targetW, height: targetH)

        if panel.isVisible {
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.22
                ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.20, 0.90, 0.30, 1.0)
                panel.animator().setFrame(updated, display: true)
            }
        } else {
            panel.setFrame(updated, display: false)
        }
    }

    private func applyPinnedState(_ pinned: Bool) {
        guard let panel = hudPanel else { return }
        panel.isMovableByWindowBackground = pinned
        panel.level = pinned ? .floating : .statusBar
        panel.collectionBehavior = pinned
            ? [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
            : [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]

        if !pinned && panel.isVisible {
            // Gently glide back to menu bar anchor when unpinning
            let target = anchoredFrame(for: panel.frame.size)
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.26
                ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.20, 0.90, 0.30, 1.0)
                panel.animator().setFrame(target, display: true)
            }
        }
    }

    // MARK: - Event Monitors

    private func installEventMonitors() {
        removeEventMonitors()

        globalClickMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
            Task { @MainActor in
                guard let self, let panel = self.hudPanel, panel.isVisible, !self.store.isPinned else { return }
                let loc = NSEvent.mouseLocation
                if panel.frame.contains(loc) { return }
                if let btnFrame = self.statusItem?.button?.window?.frame, btnFrame.contains(loc) {
                    return
                }
                self.closeHUD()
            }
        }

        localKeyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            if event.keyCode == 53 { // Escape
                Task { @MainActor in
                    guard let self, let panel = self.hudPanel, panel.isVisible else { return }
                    if self.store.isPinned {
                        self.store.isPinned = false
                    }
                    self.closeHUD()
                }
                return nil
            }
            return event
        }
    }

    private func removeEventMonitors() {
        if let m = globalClickMonitor {
            NSEvent.removeMonitor(m)
            globalClickMonitor = nil
        }
        if let m = localKeyMonitor {
            NSEvent.removeMonitor(m)
            localKeyMonitor = nil
        }
    }

    func windowDidResignKey(_ notification: Notification) {
        guard !store.isPinned, let panel = hudPanel, panel.isVisible else { return }
        // Close smoothly when another app takes focus, unless clicking the status bar button
        let loc = NSEvent.mouseLocation
        if let btnFrame = statusItem?.button?.window?.frame, btnFrame.contains(loc) {
            return
        }
        closeHUD()
    }

    // MARK: - Right-Click Context Menu

    private func showQuickContextMenu() {
        guard let item = statusItem else { return }
        let menu = NSMenu()
        menu.addItem(withTitle: (hudPanel?.isVisible == true) ? "Hide MLX Spark" : "Open MLX Spark", action: #selector(menuToggleHUD), keyEquivalent: "")
        menu.addItem(withTitle: store.isPinned ? "Unpin HUD" : "Pin HUD on Desktop", action: #selector(menuTogglePin), keyEquivalent: "")
        menu.addItem(.separator())
        let parallelItem = NSMenuItem(title: "Spawn Parallel Instance", action: #selector(menuSpawnParallel), keyEquivalent: "")
        parallelItem.isEnabled = store.canSafelySpawnParallel
        menu.addItem(parallelItem)
        menu.addItem(withTitle: "Restart Primary (:18129)", action: #selector(menuRestartPrimary), keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit MLX Spark", action: #selector(menuQuit), keyEquivalent: "q")

        for mi in menu.items { mi.target = self }
        item.menu = menu
        item.button?.performClick(nil)
        item.menu = nil
    }

    @objc private func menuToggleHUD() { toggleHUD() }
    @objc private func menuTogglePin() {
        if hudPanel?.isVisible != true { openHUD() }
        store.isPinned.toggle()
    }
    @objc private func menuSpawnParallel() { store.spawnParallelInstance() }
    @objc private func menuRestartPrimary() { store.restartPrimary() }
    @objc private func menuQuit() { NSApp.terminate(nil) }
}

@main
struct MLXMonitorApp {
    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.run()
    }
}
