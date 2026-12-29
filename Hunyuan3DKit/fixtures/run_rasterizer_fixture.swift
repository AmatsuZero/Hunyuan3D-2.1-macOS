import Foundation
import Metal

@main
struct RunRasterizerFixture {
    static func main() throws {
        guard CommandLine.arguments.count == 2, let device = MTLCreateSystemDefaultDevice() else {
            throw RasterizerFixture.Failure.kernel
        }
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        let receipt = try RasterizerFixture.run(device: device, library: device.makeLibrary(URL: url))
        print(String(decoding: try JSONEncoder().encode(receipt), as: UTF8.self))
        if !receipt.matchesExpected {
            throw RasterizerFixture.Failure.command
        }
    }
}
