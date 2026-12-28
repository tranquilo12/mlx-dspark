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
        .target(
            name: "MLXMonitorCore",
            path: "Sources/MLXMonitorCore",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .executableTarget(
            name: "MLXMonitor",
            dependencies: ["MLXMonitorCore"],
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
        ),
        .testTarget(
            name: "MLXMonitorRenderTests",
            dependencies: ["MLXMonitor"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "MLXMonitorCoreTests",
            dependencies: ["MLXMonitorCore"],
            path: "Tests/MLXMonitorCoreTests",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
