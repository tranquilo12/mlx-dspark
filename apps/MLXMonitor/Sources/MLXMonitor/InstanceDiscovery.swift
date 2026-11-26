import Foundation
import Darwin

/// Pure native libproc discovery of all `mlx-dspark serve` processes owned by the current user.
/// Zero shell subprocesses, zero sudo.
final class InstanceDiscovery {
    private let currentUID = getuid()

    func discover() -> [DiscoveredProcess] {
        let count = proc_listallpids(nil, 0)
        guard count > 0 else { return [] }
        var pids = [pid_t](repeating: 0, count: Int(count) + 64)
        let bytes = proc_listallpids(&pids, Int32(pids.count * MemoryLayout<pid_t>.size))
        guard bytes > 0 else { return [] }
        let numPids = Int(bytes) / MemoryLayout<pid_t>.size

        var results: [DiscoveredProcess] = []
        for i in 0..<numPids {
            let pid = pids[i]
            if pid <= 0 { continue }

            // Fast filter: current user & python/mlx-dspark process
            var bsdInfo = proc_bsdinfo()
            let bsdSize = proc_pidinfo(
                pid,
                PROC_PIDTBSDINFO,
                0,
                &bsdInfo,
                Int32(MemoryLayout<proc_bsdinfo>.size)
            )
            guard bsdSize == Int32(MemoryLayout<proc_bsdinfo>.size),
                  bsdInfo.pbi_uid == currentUID else {
                continue
            }

            let comm = withUnsafePointer(to: &bsdInfo.pbi_comm) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: Int(MAXCOMLEN)) { String(cString: $0) }
            }
            let lower = comm.lowercased()
            guard lower.contains("python") || lower.contains("mlx") else { continue }

            guard let args = readProcessArgs(pid: pid) else { continue }
            let joined = args.joined(separator: " ")
            guard joined.contains("mlx-dspark") || joined.contains("mlx_dspark") else { continue }
            guard args.contains("serve") else { continue }

            let argPort = parseFlag(args, flag: "--port").flatMap(Int.init)
            let listeningPorts = readListeningPorts(pid: pid)
            let port = listeningPorts.first ?? argPort ?? 8080
            let isListening = !listeningPorts.isEmpty

            let rawModel = parseFlag(args, flag: "--model")
                ?? parseFlag(args, flag: "--target")
                ?? parseFlag(args, flag: "--family")
            let modelHint = rawModel.map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "/")).components(separatedBy: "/").last ?? $0 }
            let modeHint = parseFlag(args, flag: "--mode")
            let footprint = readPhysicalFootprint(pid: pid)

            results.append(DiscoveredProcess(
                pid: pid,
                port: port,
                modelHint: modelHint,
                modeHint: modeHint,
                footprintBytes: footprint,
                isListening: isListening
            ))
        }

        // Deduplicate by port (keep newest/highest PID if somehow duplicated)
        var byPort: [Int: DiscoveredProcess] = [:]
        for item in results {
            if let existing = byPort[item.port] {
                if item.pid > existing.pid { byPort[item.port] = item }
            } else {
                byPort[item.port] = item
            }
        }
        return byPort.values.sorted { $0.port < $1.port }
    }

    private func parseFlag(_ args: [String], flag: String) -> String? {
        for i in 0..<args.count {
            if args[i] == flag, i + 1 < args.count {
                return args[i + 1]
            }
            if args[i].hasPrefix(flag + "=") {
                return String(args[i].dropFirst(flag.count + 1))
            }
        }
        return nil
    }

    private func readProcessArgs(pid: pid_t) -> [String]? {
        var mib: [Int32] = [CTL_KERN, KERN_PROCARGS2, pid]
        var size: size_t = 0
        guard sysctl(&mib, 3, nil, &size, nil, 0) == 0, size > 4 else { return nil }
        var buf = [UInt8](repeating: 0, count: size)
        guard sysctl(&mib, 3, &buf, &size, nil, 0) == 0, size > 4 else { return nil }

        let argc: Int32 = buf.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: 0, as: Int32.self)
        }
        guard argc > 0 && argc < 512 else { return nil }

        // Layout: [Int32 argc][exec_path\0][\0 padding][argv[0]\0][argv[1]\0]...
        var idx = MemoryLayout<Int32>.size
        // Skip exec_path
        while idx < size && buf[idx] != 0 { idx += 1 }
        // Skip null padding
        while idx < size && buf[idx] == 0 { idx += 1 }

        var args: [String] = []
        args.reserveCapacity(Int(argc))
        while idx < size && args.count < Int(argc) {
            let start = idx
            while idx < size && buf[idx] != 0 { idx += 1 }
            if let str = String(bytes: buf[start..<idx], encoding: .utf8) {
                args.append(str)
            }
            idx += 1
        }
        return args
    }

    private func readListeningPorts(pid: pid_t) -> [Int] {
        let bufSize = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, nil, 0)
        guard bufSize > 0 else { return [] }
        let fdCount = Int(bufSize) / MemoryLayout<proc_fdinfo>.size
        var fds = [proc_fdinfo](repeating: proc_fdinfo(), count: fdCount)
        let actual = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, &fds, bufSize)
        guard actual > 0 else { return [] }
        let count = Int(actual) / MemoryLayout<proc_fdinfo>.size

        var ports: [Int] = []
        for i in 0..<count {
            if fds[i].proc_fdtype != UInt32(PROX_FDTYPE_SOCKET) { continue }
            var si = socket_fdinfo()
            let siSize = proc_pidfdinfo(
                pid,
                fds[i].proc_fd,
                PROC_PIDFDSOCKETINFO,
                &si,
                Int32(MemoryLayout<socket_fdinfo>.size)
            )
            guard siSize == Int32(MemoryLayout<socket_fdinfo>.size) else { continue }
            let kind = si.psi.soi_kind
            let family = si.psi.soi_family
            if kind == SOCKINFO_TCP && (family == AF_INET || family == AF_INET6) {
                let tcp = si.psi.soi_proto.pri_tcp
                if tcp.tcpsi_state == TSI_S_LISTEN {
                    let rawPort = UInt16(truncatingIfNeeded: tcp.tcpsi_ini.insi_lport)
                    let port = Int(UInt16(bigEndian: rawPort))
                    if port > 0 && !ports.contains(port) {
                        ports.append(port)
                    }
                }
            }
        }
        return ports.sorted()
    }

    private func readPhysicalFootprint(pid: pid_t) -> UInt64 {
        var rusage = rusage_info_v4()
        let res = withUnsafeMutablePointer(to: &rusage) { ptr in
            ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(pid, RUSAGE_INFO_V4, $0)
            }
        }
        guard res == 0 else { return 0 }
        return rusage.ri_phys_footprint
    }
}
