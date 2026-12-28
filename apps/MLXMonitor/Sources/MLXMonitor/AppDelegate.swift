import AppKit
import MLXMonitorCore
import SwiftUI

/// Transparent `NSHostingView` subclass that passes mouse clicks through any transparent
/// headroom below the active HUD content height so the panel never needs to reallocate
/// its WindowServer backing store during density switches, parallel spawns, or accordions.
final class PassthroughHostingView<Content: View>: NSHostingView<Content> {
    var activeContentHeight: CGFloat = 0

    override func hitTest(_ point: NSPoint) -> NSView? {
        // `point` is in the superview's coordinate system (unflipped NSThemeFrame).
        // Convert into `self`'s local bounds before measuring distance from the top edge.
        let localPoint = convert(point, from: superview)
        guard bounds.contains(localPoint) else { return nil }
        if activeContentHeight > 0 {
            let distFromTop = isFlipped ? localPoint.y : (bounds.height - localPoint.y)
            if distFromTop > activeContentHeight + 16 {
                return nil
            }
        }
        return super.hitTest(point)
    }
}

/// Floating, borderless, transparent HUD panel hosting high-contrast frosted macOS slabs,
/// smooth presentation, and optional draggable Pin-to-Desktop mode.
final class GlassHUDPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 408, height: 740),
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
    private let statusBarRenderer = StatusBarRenderer()
    private var hudPanel: GlassHUDPanel?
    private var hudHostingView: PassthroughHostingView<PopoverView>?
    private let store = MonitorStore()

    private var globalClickMonitor: Any?
    private var localKeyMonitor: Any?
    private var lastCloseTime: CFAbsoluteTime = 0
    private var lastMeasuredContentSize: CGSize = .zero
    private let outerGutter: CGFloat = 16
    private let defaultCanvasHeight: CGFloat = 760

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        self.statusItem = item

        if let button = item.button {
            button.target = self
            button.action = #selector(statusItemClicked(_:))
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
            button.toolTip = "MLXMonitor — Local Apple Silicon Inference"
        }

        store.onMenuBarChanged = { [weak self] presentation in
            guard let self, let button = self.statusItem?.button else { return }
            self.statusBarRenderer.apply(presentation, to: button)
        }

        store.onPinnedChanged = { [weak self] pinned in
            self?.applyPinnedState(pinned)
        }

        store.start()
        if !CommandLine.arguments.contains("--login") {
            store.connectServices()
            openHUD()
        }
        if let button = item.button {
            statusBarRenderer.apply(store.currentMenuBar, to: button)
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        store.connectServices()
        if hudPanel?.isVisible != true { openHUD() }
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        removeEventMonitors()
        store.stop()
    }

    // MARK: - Lazy Floating Liquid Glass HUD

    private func ensureHudPanel() -> (GlassHUDPanel, PassthroughHostingView<PopoverView>) {
        if let panel = hudPanel, let host = hudHostingView {
            return (panel, host)
        }
        let panel = GlassHUDPanel()
        panel.delegate = self

        let rootView = PopoverView(store: store) { [weak self] newSize in
            self?.handleMeasuredContentSize(newSize)
        }
        let host = PassthroughHostingView(rootView: rootView)
        // Disable automatic window-sizing constraints so SwiftUI animations never fight AppKit frame layout.
        host.sizingOptions = []
        host.wantsLayer = true
        host.layer?.backgroundColor = NSColor.clear.cgColor
        panel.contentView = host

        self.hudPanel = panel
        self.hudHostingView = host
        return (panel, host)
    }

    @objc private func statusItemClicked(_ sender: Any?) {
        if let event = NSApp.currentEvent, event.type == .rightMouseUp {
            showQuickContextMenu()
            return
        }
        toggleHUD()
    }

    private func toggleHUD() {
        if let panel = hudPanel, panel.isVisible {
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
        // Hydrate observable HUD properties BEFORE layout on first or subsequent opens.
        store.isPopoverOpen = true
        let (panel, host) = ensureHudPanel()

        // Allocate the transparent backing canvas ONCE with full vertical headroom so switching
        // density, spawning instances, or expanding accordions triggers ZERO WindowServer frame reallocations.
        // Never overwrite `lastMeasuredContentSize` / `activeContentHeight` with `host.fittingSize`
        // (which returns `.zero` when `sizingOptions == []`); `.onGeometryChange` is the single source of truth.
        let minSize = NSSize(
            width: max(408, ceil(lastMeasuredContentSize.width)),
            height: max(200, ceil(lastMeasuredContentSize.height))
        )
        let targetFrame = anchoredCanvasFrame(minContentSize: minSize)
        panel.setFrame(targetFrame, display: false)
        host.layoutSubtreeIfNeeded()
        panel.alphaValue = 0.0
        panel.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        if let layer = host.layer {
            layer.removeAnimation(forKey: "mlxHudCloseSlide")
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            let slide = CABasicAnimation(keyPath: "transform")
            let dy: CGFloat = layer.isGeometryFlipped ? -6 : 6
            slide.fromValue = NSValue(caTransform3D: CATransform3DMakeTranslation(0, dy, 0))
            slide.toValue = NSValue(caTransform3D: CATransform3DIdentity)
            slide.duration = 0.20
            slide.timingFunction = CAMediaTimingFunction(controlPoints: 0.16, 1.0, 0.30, 1.0)
            layer.add(slide, forKey: "mlxHudOpenSlide")
            CATransaction.commit()
        }

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.16
            ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.16, 1.0, 0.30, 1.0)
            panel.animator().alphaValue = 1.0
        }

        installEventMonitors()
    }

    private func closeHUD() {
        guard let panel = hudPanel, panel.isVisible else { return }
        lastCloseTime = CFAbsoluteTimeGetCurrent()
        removeEventMonitors()
        store.isPopoverOpen = false

        if let layer = hudHostingView?.layer {
            layer.removeAnimation(forKey: "mlxHudOpenSlide")
            let slide = CABasicAnimation(keyPath: "transform")
            let dy: CGFloat = layer.isGeometryFlipped ? -5 : 5
            slide.fromValue = NSValue(caTransform3D: CATransform3DIdentity)
            slide.toValue = NSValue(caTransform3D: CATransform3DMakeTranslation(0, dy, 0))
            slide.duration = 0.13
            slide.timingFunction = CAMediaTimingFunction(name: .easeIn)
            layer.add(slide, forKey: "mlxHudCloseSlide")
        }

        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.13
            ctx.timingFunction = CAMediaTimingFunction(name: .easeIn)
            panel.animator().alphaValue = 0.0
        }, completionHandler: { [weak self] in
            Task { @MainActor in
                guard let self, let panel = self.hudPanel, !self.store.isPopoverOpen else { return }
                panel.orderOut(nil)
            }
        })
    }

    private func anchoredCanvasFrame(minContentSize: NSSize) -> NSRect {
        let buttonFrame = statusItem?.button?.window?.frame
        let screen = statusItem?.button?.window?.screen ?? NSScreen.main ?? NSScreen.screens.first
        let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let width = max(408, ceil(minContentSize.width))
        let bottomMargin = visible.minY - outerGutter + 8

        let x: CGFloat
        let topEdge: CGFloat
        if let bf = buttonFrame {
            let centeredX = bf.midX - width / 2
            let minX = visible.minX - outerGutter + 10
            let maxX = visible.maxX - width + outerGutter - 10
            x = min(maxX, max(minX, centeredX))
            topEdge = bf.minY - 6 + outerGutter
        } else {
            x = visible.maxX - width + outerGutter - 12
            topEdge = visible.maxY + outerGutter - 8
        }

        let maxAvailableH = max(240, floor(topEdge - bottomMargin))
        let desiredH = max(ceil(minContentSize.height), defaultCanvasHeight)
        let height = min(desiredH, maxAvailableH)
        let originY = max(bottomMargin, topEdge - height)
        return NSRect(x: round(x), y: round(originY), width: width, height: height)
    }

    private func visiblePanelFrame(for panel: NSPanel) -> NSRect {
        let contentH = lastMeasuredContentSize.height > 0
            ? min(panel.frame.height, ceil(lastMeasuredContentSize.height) + 16)
            : panel.frame.height
        return NSRect(
            x: panel.frame.origin.x,
            y: panel.frame.maxY - contentH,
            width: panel.frame.width,
            height: contentH
        )
    }

    private func handleMeasuredContentSize(_ newSize: CGSize) {
        lastMeasuredContentSize = newSize
        hudHostingView?.activeContentHeight = ceil(newSize.height)

        // Only ever expand the backing canvas if content genuinely exceeds the initial 760 pt headroom.
        guard let panel = hudPanel else { return }
        let neededW = max(408, ceil(newSize.width))
        let neededH = ceil(newSize.height)
        if neededW > panel.frame.width + 1 || neededH > panel.frame.height + 1 {
            let cur = panel.frame
            let nextH = max(cur.height, neededH + 40)
            let nextFrame: NSRect
            if store.isPinned {
                nextFrame = NSRect(
                    x: round(cur.origin.x),
                    y: round(cur.maxY - nextH),
                    width: neededW,
                    height: nextH
                )
            } else {
                nextFrame = anchoredCanvasFrame(minContentSize: NSSize(width: neededW, height: nextH))
            }
            panel.setFrame(nextFrame, display: false)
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
            let target = anchoredCanvasFrame(minContentSize: lastMeasuredContentSize)
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.24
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
                if self.visiblePanelFrame(for: panel).contains(loc) { return }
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
        menu.addItem(withTitle: (hudPanel?.isVisible == true) ? "Hide MLXMonitor" : "Open MLXMonitor", action: #selector(menuToggleHUD), keyEquivalent: "")
        menu.addItem(withTitle: store.isPinned ? "Unpin HUD" : "Pin HUD on Desktop", action: #selector(menuTogglePin), keyEquivalent: "")
        menu.addItem(.separator())
        let parallelItem = NSMenuItem(title: "Spawn Parallel Instance", action: #selector(menuSpawnParallel), keyEquivalent: "")
        parallelItem.isEnabled = store.canSafelySpawnParallelLive
        menu.addItem(parallelItem)
        menu.addItem(withTitle: "Restart Primary (:18129)", action: #selector(menuRestartPrimary), keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit MLXMonitor", action: #selector(menuQuit), keyEquivalent: "q")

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
