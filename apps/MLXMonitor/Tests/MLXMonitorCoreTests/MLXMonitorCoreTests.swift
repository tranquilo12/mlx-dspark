import XCTest
@testable import MLXMonitorCore

final class MLXMonitorCoreTests: XCTestCase {
    func testDecodesRealHealthMetricsRouterAndSsePayloads() throws {
        let healthJson = """
        {
          "status": "ok",
          "model": "Inkling-2-Mini-Uncensored",
          "mode": "dflash",
          "drafter": "incoai/Inkling-2-Mini-DFlash2",
          "max_draft": "6",
          "cpu_split": null,
          "context_window": 65536,
          "turbo": {
            "enabled": true,
            "precision": "qvgo8",
            "mega_moe": true,
            "qrsg": true,
            "drafter_turbo": true
          },
          "warnings": [],
          "memory_guard": { "enabled": true, "level": "normal", "sheds": 0 },
          "reasoning_effort": "high",
          "pid": 70697,
          "max_batch": 1,
          "active_requests": 0,
          "queued_requests": 0
        }
        """
        let health = try JSONDecoder().decode(HealthResponse.self, from: Data(healthJson.utf8))
        XCTAssertEqual(health.status, "ok")
        XCTAssertEqual(health.pid, 70697)
        XCTAssertEqual(health.max_draft?.stringValue, "6")
        XCTAssertEqual(health.turbo?.precision, "qvgo8")
        XCTAssertEqual(health.turbo?.mega_moe, true)

        let healthNumericMaxDraft = """
        {
          "status": "loading",
          "phase": "warming_up",
          "max_draft": 8,
          "progress": { "stage": "warming_up", "percent": 0.91, "detail": "Warming Metal kernels…", "elapsed_s": 4.2 },
          "download": { "bytes_done": 1073741824, "bytes_total": 4294967296, "repo": "repo/m" }
        }
        """
        let loading = try JSONDecoder().decode(HealthResponse.self, from: Data(healthNumericMaxDraft.utf8))
        XCTAssertEqual(loading.max_draft?.stringValue, "8")
        XCTAssertEqual(loading.progress?.stage, "warming_up")
        XCTAssertEqual(loading.download?.bytes_total, 4_294_967_296)

        let noModelJson = """
        { "status": "no_model", "error": "Weights missing" }
        """
        let noModel = try JSONDecoder().decode(HealthResponse.self, from: Data(noModelJson.utf8))
        XCTAssertEqual(noModel.status, "no_model")
        XCTAssertEqual(noModel.error, "Weights missing")

        let metricsJson = """
        {
          "model": "Inkling-2-Mini-Uncensored",
          "requests": 12,
          "prompt_tokens": 5400,
          "completion_tokens": 1820,
          "mean_accept_len": 3.4,
          "mean_decode_tokens_per_sec": 62.5,
          "rounds": { "rounds": 410, "draft_acceptance": 0.72 },
          "memory": { "available": true, "active_bytes": 21108930073, "peak_bytes": 21761865213, "cache_bytes": 1048576 },
          "prefix_cache": { "cached_tokens": 2048, "hits": 5, "reused_tokens": 4096 },
          "memory_guard": { "level": "normal", "sheds": 1 },
          "max_batch": 1,
          "active_requests": 0,
          "queued_requests": 0
        }
        """
        let metrics = try JSONDecoder().decode(MetricsResponse.self, from: Data(metricsJson.utf8))
        XCTAssertEqual(metrics.mean_decode_tokens_per_sec, 62.5)
        XCTAssertEqual(metrics.memory?.active_bytes, 21_108_930_073)
        XCTAssertEqual(metrics.prefix_cache?.cached_tokens, 2048)
        XCTAssertEqual(metrics.memory_guard?.sheds, 1)

        let routerJson = """
        {
          "status": "ok",
          "fan_control": { "label": "Standby · fewer than two models" },
          "backends": [{ "port": 18129, "pid": 70697, "status": "ok", "ready": true }]
        }
        """
        let router = try JSONDecoder().decode(RouterHealthResponse.self, from: Data(routerJson.utf8))
        XCTAssertEqual(router.fan_control.label, "Standby · fewer than two models")
        XCTAssertEqual(router.backends?.first?.port, 18129)

        let sseRoundJson = """
        {"req":"r-1","i":2,"committed":4,"drafted":6,"accepted":3,"ms":42.5}
        """
        let sse = try JSONDecoder().decode(SseEventData.self, from: Data(sseRoundJson.utf8))
        XCTAssertEqual(sse.req, "r-1")
        XCTAssertEqual(sse.committed, 4)
        XCTAssertEqual(sse.ms, 42.5)
    }

    func testMenuBarPresenterCoversAllSevenStatesAndDensity() {
        var hw = HardwareSnapshot(gpuDevicePct: 12.4, memoryPressure: .normal)

        // 1. Stopped
        let stopped = ModelInstanceSnapshot(port: 18129, state: .stopped)
        let barStopped = MenuBarPresenter.derive(instances: [stopped], hardware: hw, displayDensity: .compact)
        XCTAssertEqual(barStopped.text, "MLX")
        XCTAssertEqual(barStopped.tone, .muted)
        XCTAssertTrue(barStopped.outlinedDot)

        // 2. Error
        let errored = ModelInstanceSnapshot(port: 18129, state: .error("boom"))
        let barErr = MenuBarPresenter.derive(instances: [errored], hardware: hw, displayDensity: .compact)
        XCTAssertEqual(barErr.text, "MLX ERR")
        XCTAssertEqual(barErr.tone, .critical)
        XCTAssertFalse(barErr.outlinedDot)

        // 3. Loading (single + mixed ready/loading)
        let loading = ModelInstanceSnapshot(
            port: 18129,
            state: .loading,
            loadProgress: LoadProgressInfo(stage: "weights", percent: 0.42, detail: "Loading", elapsedSec: nil)
        )
        let barLoad = MenuBarPresenter.derive(instances: [loading], hardware: hw, displayDensity: .compact)
        XCTAssertEqual(barLoad.text, "MLX 42%")
        XCTAssertEqual(barLoad.tone, .warning)

        let readyOne = ModelInstanceSnapshot(
            port: 18129,
            state: .ready,
            mlxActiveBytes: 21_474_836_480 // 20 GiB
        )
        let loadingTwo = ModelInstanceSnapshot(
            port: 18130,
            state: .loading,
            loadProgress: LoadProgressInfo(stage: "weights", percent: 0.42, detail: "Loading", elapsedSec: nil)
        )
        let barMixedLoad = MenuBarPresenter.derive(instances: [readyOne, loadingTwo], hardware: hw, displayDensity: .compact)
        XCTAssertEqual(barMixedLoad.text, "1+1 · 42%")
        XCTAssertEqual(barMixedLoad.tone, .warning)

        // 4. Prefilling
        let prefillWithPct = ModelInstanceSnapshot(
            port: 18129,
            state: .prefilling,
            prefillProgress: PrefillProgressInfo(doneTokens: 65, totalTokens: 100)
        )
        let barPrefill = MenuBarPresenter.derive(instances: [prefillWithPct], hardware: hw, displayDensity: .compact)
        XCTAssertEqual(barPrefill.text, "pf 65%")
        XCTAssertEqual(barPrefill.tone, .active)

        let prefillNoPct = ModelInstanceSnapshot(port: 18129, state: .prefilling)
        XCTAssertEqual(
            MenuBarPresenter.derive(instances: [prefillNoPct], hardware: hw, displayDensity: .compact).text,
            "prefill"
        )

        // 5. Generating (single + multi)
        let gen1 = ModelInstanceSnapshot(port: 18129, state: .generating, liveTps: 48.24)
        let barGen1 = MenuBarPresenter.derive(instances: [gen1], hardware: hw, displayDensity: .compact)
        XCTAssertEqual(barGen1.text, "48.2 t/s")
        XCTAssertEqual(barGen1.tone, .active)

        let gen2 = ModelInstanceSnapshot(port: 18130, state: .generating, liveTps: 48.16)
        let barGenMulti = MenuBarPresenter.derive(instances: [gen1, gen2], hardware: hw, displayDensity: .compact)
        XCTAssertEqual(barGenMulti.text, "2× 96.4 t/s")
        XCTAssertEqual(barGenMulti.tone, .active)

        // 6. Idle (single, multi, detailed GPU %, warn/critical pressure)
        let barIdle1 = MenuBarPresenter.derive(instances: [readyOne], hardware: hw, displayDensity: .compact)
        XCTAssertEqual(barIdle1.text, "MLX 20G")
        XCTAssertNil(barIdle1.secondaryText)
        XCTAssertEqual(barIdle1.tone, .neutral)

        let readyTwo = ModelInstanceSnapshot(port: 18130, state: .ready, mlxActiveBytes: 21_474_836_480)
        let barIdleMulti = MenuBarPresenter.derive(instances: [readyOne, readyTwo], hardware: hw, displayDensity: .detailed)
        XCTAssertEqual(barIdleMulti.text, "2× 40G")
        XCTAssertEqual(barIdleMulti.secondaryText, "12%")

        hw.memoryPressure = .warn
        XCTAssertEqual(MenuBarPresenter.derive(instances: [readyOne], hardware: hw, displayDensity: .compact).tone, .warning)
        hw.memoryPressure = .critical
        XCTAssertEqual(MenuBarPresenter.derive(instances: [readyOne], hardware: hw, displayDensity: .compact).tone, .critical)
    }

    func testByteFormatterPureIntegerFormatting() {
        let oneGiB: UInt64 = 1_073_741_824
        XCTAssertEqual(ByteFormatter.gb(128 * oneGiB), "128 GB")
        XCTAssertEqual(ByteFormatter.gb(21_108_930_073), "19.7 GB")
        XCTAssertEqual(ByteFormatter.gb(536_870_912), "0.50 GB")
        XCTAssertEqual(ByteFormatter.gb(52_428_800), "50 MB")

        XCTAssertEqual(ByteFormatter.gbCompact(1_610_612_736), "1.5 GB")
        XCTAssertEqual(ByteFormatter.gbCompact(524_288_000), "500 MB")

        XCTAssertEqual(ByteFormatter.gbShort(21_108_930_073), "20G")
        XCTAssertEqual(ByteFormatter.gbShort(5_368_709_120), "5.0G")

        XCTAssertEqual(ByteFormatter.gbTenth(21_108_930_073), "19.7G")
        XCTAssertEqual(ByteFormatter.gbTenth(67_108_864), "64M")

        XCTAssertEqual(ByteFormatter.tokensCompact(999), "999")
        XCTAssertEqual(ByteFormatter.tokensCompact(2_450), "2.5K")
        XCTAssertEqual(ByteFormatter.tokensCompact(1_250_000), "1.3M")
    }

    func testAdminModelsDecodingAndCatalogBuilder() throws {
        let json = """
        {
          "loaded": "OpenUncensored/Inkling-2-Mini-Uncensored",
          "installed": [
            { "repo": "OpenUncensored/Inkling-2-Mini-Uncensored" },
            { "repo": "mlx-community/gemma-4-12B-it-8bit" }
          ],
          "models": [
            {
              "id": "inkling-2-mini",
              "target": "thinkingmachines/Inkling-2-Mini",
              "mode": "dflash",
              "ram": "~22 GB",
              "ram_gb": 22.0,
              "fits": true,
              "target_installed": false
            },
            {
              "id": "gemma-4-12b",
              "target": "mlx-community/gemma-4-12B-it-8bit",
              "mode": "dflash",
              "ram": "~14 GB",
              "ram_gb": 14.0,
              "fits": true,
              "target_installed": true
            }
          ]
        }
        """
        let decoded = try JSONDecoder().decode(AdminModelsResponse.self, from: Data(json.utf8))
        let entries = ModelCatalogBuilder.build(from: decoded, loadedModelName: "Inkling-2-Mini-Uncensored", totalRamGB: 128)

        let uncensored = entries.first(where: { $0.repo == "OpenUncensored/Inkling-2-Mini-Uncensored" })
        XCTAssertEqual(uncensored?.isLoaded, true)
        XCTAssertEqual(uncensored?.cached, true)
        XCTAssertEqual(uncensored?.fits, true)

        let gemma = entries.first(where: { $0.repo == "mlx-community/gemma-4-12B-it-8bit" })
        XCTAssertNotNil(gemma)
        XCTAssertEqual(gemma?.cached, true)

        // Verify RAM fit calculation on a 16 GB MacBook
        let entries16 = ModelCatalogBuilder.build(from: nil, loadedModelName: nil, totalRamGB: 16)
        let inkling16 = entries16.first(where: { $0.repo == "thinkingmachines/Inkling-2-Mini" })
        let qwen8 = entries16.first(where: { $0.repo == "mlx-community/Qwen3-8B-8bit" })
        XCTAssertEqual(inkling16?.fits, false)
        XCTAssertEqual(qwen8?.fits, true)
    }

    func testQwen4HealthDecodingAndMemoryAdmission() throws {
        let q4HealthJson = """
        {
          "status": "ok",
          "model": "Qwen4-35B-A3B-abliterated-MLX",
          "target": "orcarouter/Qwen4-35B-A3B-abliterated-MLX",
          "mode": "dflash",
          "drafter": "RadixArk/Qwen4-35B-A3B-Dflash2",
          "max_draft": "5",
          "context_window": 32768,
          "max_input_tokens": 32768,
          "max_output_tokens": 4096,
          "slot_gib": 48,
          "fallback_reason": null,
          "turbo": {
            "enabled": true,
            "family": "qwen4_moe",
            "kernel": "qwen4_turbo_m3_off",
            "width": 6,
            "frspec_v": 65536,
            "native_ext": true,
            "native_qsa": false
          }
        }
        """
        let decoded = try JSONDecoder().decode(HealthResponse.self, from: Data(q4HealthJson.utf8))
        XCTAssertEqual(decoded.slot_gib, 48)
        XCTAssertEqual(decoded.max_input_tokens, 32768)
        XCTAssertEqual(decoded.max_output_tokens, 4096)
        XCTAssertEqual(decoded.turbo?.family, "qwen4_moe")
        XCTAssertEqual(decoded.turbo?.native_qsa, false)
        XCTAssertEqual(decoded.turbo?.frspec_v, 65536)

        let gib = MemoryAdmission.oneGiB
        let q4 = MemoryAdmission.qwen4SlotBytes
        let ink = MemoryAdmission.inklingSlotBytes

        // Single Qwen4 fits 64 GiB (48 + 8 = 56)
        XCTAssertTrue(MemoryAdmission.evaluate(
            physicalBytes: 64 * gib, freeBytes: 60 * gib, pressure: .normal,
            swapGrowthBytes: 0, activeSlotBytes: 0, pendingSlotBytes: 0, nextSlotBytes: q4
        ).admit)

        // Mixed Qwen4 + Inkling denied on 64 GiB
        XCTAssertFalse(MemoryAdmission.evaluate(
            physicalBytes: 64 * gib, freeBytes: 60 * gib, pressure: .normal,
            swapGrowthBytes: 0, activeSlotBytes: q4, pendingSlotBytes: 0, nextSlotBytes: ink
        ).admit)

        // Double Qwen4 allowed on 128 GiB (48 + 48 + 8 = 104)
        XCTAssertTrue(MemoryAdmission.evaluate(
            physicalBytes: 128 * gib, freeBytes: 70 * gib, pressure: .normal,
            swapGrowthBytes: 0, activeSlotBytes: q4, pendingSlotBytes: 0, nextSlotBytes: q4
        ).admit)

        // Pending launch blocks third slot
        XCTAssertFalse(MemoryAdmission.evaluate(
            physicalBytes: 128 * gib, freeBytes: 70 * gib, pressure: .normal,
            swapGrowthBytes: 0, activeSlotBytes: q4, pendingSlotBytes: q4, nextSlotBytes: q4
        ).admit)

        // Pressure, swap growth, and stale readings block
        XCTAssertFalse(MemoryAdmission.evaluate(
            physicalBytes: 128 * gib, freeBytes: 100 * gib, pressure: .warn,
            swapGrowthBytes: 0, activeSlotBytes: 0, pendingSlotBytes: 0, nextSlotBytes: q4
        ).admit)
        XCTAssertFalse(MemoryAdmission.evaluate(
            physicalBytes: 128 * gib, freeBytes: 100 * gib, pressure: .normal,
            swapGrowthBytes: 4096, activeSlotBytes: 0, pendingSlotBytes: 0, nextSlotBytes: q4
        ).admit)
        XCTAssertFalse(MemoryAdmission.evaluate(
            physicalBytes: 128 * gib, freeBytes: 100 * gib, pressure: .normal,
            swapGrowthBytes: 0, activeSlotBytes: 0, pendingSlotBytes: 0, nextSlotBytes: q4, isStale: true
        ).admit)
    }
}

final class ServiceManagerTests: XCTestCase {
    private let directory = URL(fileURLWithPath: "/Users/example/Library/LaunchAgents")

    func testStartStopAndRestartLoadedJobs() throws {
        for service in LocalService.allCases {
            let job = "gui/504/" + service.label
            for (action, expected) in [(ServiceAction.start, ["kickstart", job]),
                                      (.stop, ["bootout", job]), (.restart, ["kickstart", "-k", job])] {
                let called = expectation(description: action.rawValue)
                let manager = ServiceManager(domain: "gui/504", directory: directory) { args in
                    if args == ["print", job] { return "loaded" }
                    XCTAssertEqual(args, expected)
                    called.fulfill()
                    return ""
                }
                try manager.perform(action, on: service)
                wait(for: [called], timeout: 1)
            }
        }
    }

    func testStartAfterBootoutBootstrapsOnce() throws {
        let called = expectation(description: "bootstrap")
        let manager = ServiceManager(domain: "gui/504", directory: directory) { args in
            if args.first == "print" { throw CocoaError(.fileNoSuchFile) }
            XCTAssertEqual(args, ["bootstrap", "gui/504",
                "/Users/example/Library/LaunchAgents/local.inkling-mlx.router.plist"])
            called.fulfill()
            return ""
        }
        try manager.perform(.stop, on: .router)
        try manager.perform(.start, on: .router)
        wait(for: [called], timeout: 1)
    }

    func testLoginToggleAffectsOnlyMonitor() throws {
        let manager = ServiceManager(domain: "gui/504", directory: directory) { args in
            if args.first == "print-disabled" { return "\"local.inkling-mlx.monitor\" => disabled" }
            XCTAssertEqual(args, ["enable", "gui/504/local.inkling-mlx.monitor"])
            return ""
        }
        XCTAssertFalse(try manager.loginEnabled())
        try manager.setLogin(true)
    }
}
