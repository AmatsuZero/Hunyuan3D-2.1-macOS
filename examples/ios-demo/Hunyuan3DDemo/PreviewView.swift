import Hunyuan3DKit
import SceneKit
import SwiftUI

struct PreviewView: View {
    @ObservedObject var viewModel: DemoViewModel

    var body: some View {
        NavigationStack {
            VStack(spacing: 14) {
                ZStack(alignment: .topLeading) {
                    SceneKitMeshView(
                        surface: viewModel.lastSurface,
                        wireframe: viewModel.wireframeEnabled
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 18, style: .continuous)
                            .strokeBorder(Color(.separator).opacity(0.25), lineWidth: 1)
                    )

                    Text(viewModel.lastSurface == nil ? "示例网格预览（拖拽旋转 · 双指缩放）" : "已加载实测生成白模")
                        .font(.caption.weight(.medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(.ultraThinMaterial, in: Capsule())
                        .padding(12)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                statsCard

                HStack(spacing: 12) {
                    Toggle("线框", isOn: $viewModel.wireframeEnabled)
                        .toggleStyle(.button)
                        .tint(.indigo)

                    if let exportURL = viewModel.lastTexturedModelURL ?? viewModel.lastWhiteModelURL {
                        ShareLink(item: exportURL) {
                            Label("导出 GLB", systemImage: "square.and.arrow.up")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                    } else {
                        Label("真机生成后可导出 GLB", systemImage: "cube")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    }
                }
            }
            .padding()
            .background(Color(.systemGroupedBackground))
            .navigationTitle("3D 预览")
        }
    }

    private var statsCard: some View {
        let stats = viewModel.lastStats
        return VStack(spacing: 10) {
            HStack {
                Label("网格校验指标（ShapeMeshStats）", systemImage: "checkmark.shield")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Text(stats == nil ? "示例数据" : "实测结果")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            HStack(spacing: 12) {
                statCell(label: "顶点", value: stats.map { "\($0.vertexCount)" } ?? "3,908")
                statCell(label: "三角面", value: stats.map { "\($0.faceCount)" } ?? "7,812")
                statCell(label: "水密", value: stats.map { $0.isWatertight ? "是" : "否" } ?? "是")
                statCell(label: "法线一致", value: stats.map { $0.isWindingConsistent ? "是" : "否" } ?? "是")
            }
        }
        .padding(14)
        .background(Color(.systemBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private func statCell(label: String, value: String) -> some View {
        VStack(spacing: 2) {
            Text(value)
                .font(.headline.monospacedDigit())
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
    }
}

struct SceneKitMeshView: UIViewRepresentable {
    let surface: ShapeSurface?
    let wireframe: Bool

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = UIColor.secondarySystemBackground
        view.allowsCameraControl = true
        view.autoenablesDefaultLighting = false
        view.antialiasingMode = .multisampling4X
        view.scene = buildScene(surface: surface, wireframe: wireframe)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        view.scene = buildScene(surface: surface, wireframe: wireframe)
    }

    private func buildScene(surface: ShapeSurface?, wireframe: Bool) -> SCNScene {
        let scene = SCNScene()

        // Studio lighting: warm key + cool rim + soft ambient
        let key = SCNNode()
        key.light = SCNLight()
        key.light?.type = .directional
        key.light?.intensity = 1000
        key.light?.color = UIColor(red: 1.0, green: 0.97, blue: 0.92, alpha: 1.0)
        key.eulerAngles = SCNVector3(-0.6, 0.7, 0)
        scene.rootNode.addChildNode(key)

        let rim = SCNNode()
        rim.light = SCNLight()
        rim.light?.type = .directional
        rim.light?.intensity = 650
        rim.light?.color = UIColor(red: 0.75, green: 0.84, blue: 1.0, alpha: 1.0)
        rim.eulerAngles = SCNVector3(-0.2, -2.3, 0)
        scene.rootNode.addChildNode(rim)

        let ambient = SCNNode()
        ambient.light = SCNLight()
        ambient.light?.type = .ambient
        ambient.light?.intensity = 320
        ambient.light?.color = UIColor.white
        scene.rootNode.addChildNode(ambient)

        // Subtle studio pedestal grid
        let floorGeo = SCNFloor()
        floorGeo.reflectivity = 0.04
        floorGeo.firstMaterial?.diffuse.contents = UIColor.tertiarySystemBackground
        let floorNode = SCNNode(geometry: floorGeo)
        floorNode.position = SCNVector3(0, -1.08, 0)
        scene.rootNode.addChildNode(floorNode)

        let modelNode: SCNNode
        if let surface {
            modelNode = SCNNode(geometry: makeGeometry(from: surface))
        } else {
            modelNode = makeSampleSculpture()
        }
        modelNode.enumerateChildNodes { child, _ in
            child.geometry?.firstMaterial?.fillMode = wireframe ? .lines : .fill
        }
        modelNode.geometry?.firstMaterial?.fillMode = wireframe ? .lines : .fill
        scene.rootNode.addChildNode(modelNode)

        let camera = SCNNode()
        camera.camera = SCNCamera()
        camera.camera?.fieldOfView = 38
        camera.position = SCNVector3(0, 0.8, 4.9)
        camera.look(at: SCNVector3(0, 0.05, 0))
        scene.rootNode.addChildNode(camera)

        return scene
    }

    private func makeSampleSculpture() -> SCNNode {
        let root = SCNNode()
        let clay = SCNMaterial()
        clay.lightingModel = .physicallyBased
        clay.diffuse.contents = UIColor(red: 0.84, green: 0.85, blue: 0.90, alpha: 1.0)
        clay.roughness.contents = 0.42
        clay.metalness.contents = 0.08

        let accent = SCNMaterial()
        accent.lightingModel = .physicallyBased
        accent.diffuse.contents = UIColor(red: 0.36, green: 0.40, blue: 0.90, alpha: 1.0)
        accent.roughness.contents = 0.25
        accent.metalness.contents = 0.2

        let body = SCNNode(geometry: SCNBox(width: 1.05, height: 1.15, length: 0.82, chamferRadius: 0.22))
        body.geometry?.materials = [clay]
        body.position = SCNVector3(0, -0.1, 0)
        root.addChildNode(body)

        let head = SCNNode(geometry: SCNSphere(radius: 0.48))
        head.geometry?.materials = [clay]
        head.position = SCNVector3(0, 0.72, 0.02)
        root.addChildNode(head)

        let visor = SCNNode(geometry: SCNBox(width: 0.56, height: 0.18, length: 0.24, chamferRadius: 0.08))
        visor.geometry?.materials = [accent]
        visor.position = SCNVector3(0, 0.75, 0.42)
        root.addChildNode(visor)

        let ring = SCNNode(geometry: SCNTorus(ringRadius: 0.72, pipeRadius: 0.05))
        ring.geometry?.materials = [accent]
        ring.position = SCNVector3(0, -0.95, 0)
        root.addChildNode(ring)

        for x in [-0.72 as Float, 0.72 as Float] {
            let arm = SCNNode(geometry: SCNCapsule(capRadius: 0.14, height: 0.75))
            arm.geometry?.materials = [clay]
            arm.position = SCNVector3(x, -0.05, 0)
            arm.eulerAngles = SCNVector3(0, 0, x < 0 ? 0.18 : -0.18)
            root.addChildNode(arm)
        }

        for x in [-0.28 as Float, 0.28 as Float] {
            let leg = SCNNode(geometry: SCNCapsule(capRadius: 0.16, height: 0.62))
            leg.geometry?.materials = [clay]
            leg.position = SCNVector3(x, -0.78, 0)
            root.addChildNode(leg)
        }

        root.eulerAngles = SCNVector3(0, -0.45, 0)
        return root
    }

    private func makeGeometry(from surface: ShapeSurface) -> SCNGeometry {
        var normals = Array(repeating: SIMD3<Float>(0, 0, 0), count: surface.points.count)
        for i in stride(from: 0, to: surface.indices.count, by: 3) {
            let a = Int(surface.indices[i])
            let b = Int(surface.indices[i + 1])
            let c = Int(surface.indices[i + 2])
            let n = simd_cross(surface.points[b] - surface.points[a], surface.points[c] - surface.points[a])
            normals[a] += n
            normals[b] += n
            normals[c] += n
        }
        let unitNormals = normals.map { n -> SCNVector3 in
            let len = simd_length(n)
            let u = len > 1e-8 ? n / len : SIMD3<Float>(0, 1, 0)
            return SCNVector3(u.x, u.y, u.z)
        }
        let vertices = surface.points.map { SCNVector3($0.x, $0.y, $0.z) }
        let vertexSource = SCNGeometrySource(vertices: vertices)
        let normalSource = SCNGeometrySource(normals: unitNormals)
        let element = SCNGeometryElement(indices: surface.indices, primitiveType: .triangles)
        let geometry = SCNGeometry(sources: [vertexSource, normalSource], elements: [element])

        let mat = SCNMaterial()
        mat.lightingModel = .physicallyBased
        mat.diffuse.contents = UIColor(red: 0.86, green: 0.87, blue: 0.91, alpha: 1.0)
        mat.roughness.contents = 0.45
        mat.metalness.contents = 0.06
        mat.isDoubleSided = true
        geometry.materials = [mat]
        return geometry
    }
}
