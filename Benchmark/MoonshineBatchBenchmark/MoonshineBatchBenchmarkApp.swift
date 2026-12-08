import SwiftUI

@main
struct MoonshineBatchBenchmarkApp: App {
    @State private var benchmark = Benchmark()

    var body: some Scene {
        WindowGroup {
            BenchmarkView(benchmark: benchmark)
                .task { await benchmark.runOnce() }
        }
    }
}

/// The progress, then each clip's median. Keep the app in front until it says Done: watchOS suspends it otherwise.
struct BenchmarkView: View {
    let benchmark: Benchmark

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 4) {
                Text(benchmark.status)
                    .font(.headline)
                ForEach(benchmark.clipMedians, id: \.self) { clipMedian in
                    Text(clipMedian)
                        .font(.footnote)
                        .monospacedDigit()
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
