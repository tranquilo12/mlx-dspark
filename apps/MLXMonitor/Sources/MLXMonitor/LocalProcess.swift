import Foundation
import MLXMonitorCore

enum LocalProcess {
    static let services = ServiceManager(
        domain: "gui/\(getuid())",
        directory: URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/LaunchAgents"),
        run: { try output("/bin/launchctl", $0) }
    )

    // Call only from a background task. Drain the pipe before waiting for process exit.
    static func output(_ executable: String, _ arguments: [String], report: URL? = nil) throws -> String {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: executable)
        task.arguments = arguments
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = pipe
        try task.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        task.waitUntilExit()
        if let report { try data.write(to: report, options: .atomic) }
        if task.terminationStatus != 0 && report == nil {
            throw NSError(domain: "MLXMonitor", code: Int(task.terminationStatus))
        }
        return String(decoding: data, as: UTF8.self)
    }
}
