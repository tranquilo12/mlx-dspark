import Foundation

public enum LocalService: String, CaseIterable, Sendable {
    case worker = "Server"
    case router = "Router"

    public var label: String { self == .worker ? "local.inkling-mlx" : "local.inkling-mlx.router" }
    public var logName: String { self == .worker ? "server.log" : "router.log" }
}

public enum ServiceAction: String, CaseIterable, Sendable {
    case start = "Start"
    case stop = "Stop"
    case restart = "Restart"
}

/// Keep a stopped job out of launchd. Both services use KeepAlive.
public struct ServiceManager: Sendable {
    public typealias Runner = @Sendable ([String]) throws -> String
    let domain: String
    let directory: URL
    let run: Runner
    public static let monitor = "local.inkling-mlx.monitor"

    public init(domain: String, directory: URL, run: @escaping Runner) {
        self.domain = domain
        self.directory = directory
        self.run = run
    }

    public func installed(_ service: LocalService) -> Bool {
        FileManager.default.fileExists(atPath: plist(service))
    }

    private func plist(_ service: LocalService) -> String {
        directory.appendingPathComponent(service.label + ".plist").path
    }

    public func perform(_ action: ServiceAction, on service: LocalService) throws {
        let job = domain + "/" + service.label
        let loaded = (try? run(["print", job])) != nil
        if action == .stop {
            if loaded { _ = try run(["bootout", job]) }
        } else if !loaded {
            // RunAtLoad will start the process. A second kickstart would interrupt model loading.
            _ = try run(["bootstrap", domain, plist(service)])
        } else {
            _ = try run(action == .restart ? ["kickstart", "-k", job] : ["kickstart", job])
        }
    }

    public func loginEnabled() throws -> Bool {
        let overrides = try run(["print-disabled", domain])
        return !overrides.contains("\"\(Self.monitor)\" => disabled")
    }

    public func setLogin(_ enabled: Bool) throws {
        _ = try run([enabled ? "enable" : "disable", domain + "/" + Self.monitor])
    }
}
