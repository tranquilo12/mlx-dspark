// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "MLXMonitor",
    platforms: [
        .macOS(.v26)
    ],
    products: [
        .executable(name: "MLXMonitor", targets: ["MLXMonitor"])
    ],
    targets: [
        .executableTarget(
            name: "MLXMonitor",
            path: "Sources/MLXMonitor",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ],
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("IOKit"),
                .linkedFramework("Foundation")
            ]
        )
    ]
)
