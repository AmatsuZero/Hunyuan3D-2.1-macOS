"""Instrument a disposable source snapshot of Hunyuan3DKit and pinned MLX."""
from pathlib import Path
import difflib
import sys

args = sys.argv[1:]
include_matmul = args[-1:] == ["--include-matmul"]
if include_matmul:
    args.pop()
scratch, evidence = (Path(arg).resolve(strict=True) for arg in args)
if any((parent / ".git").exists() for parent in (scratch, *scratch.parents)):
    raise SystemExit("Export a disposable source snapshot before instrumenting")
if not evidence.is_dir() or any((evidence / name).exists() for name in (
        "local-package.patch", "wide-projection.patch", "metal-dispatch.patch")):
    raise SystemExit("Pass an existing evidence directory with no previous patches")

def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one patch anchor: {old}")
    return text.replace(old, new)

def update(file, original, candidate, name):
    if file.resolve() != file or not file.is_relative_to(scratch):
        raise ValueError(f"Refusing to patch outside the snapshot: {file}")
    file.chmod(file.stat().st_mode | 0o200)
    file.write_text(candidate)
    (evidence / name).write_text("".join(difflib.unified_diff(
        original.splitlines(keepends=True), candidate.splitlines(keepends=True),
        fromfile=f"a/{file.relative_to(scratch)}", tofile=f"b/{file.relative_to(scratch)}")))

package = scratch / "Hunyuan3DKit/Package.swift"
before = package.read_text()
after = replace(before, '.package(url: "https://github.com/ml-explore/mlx-swift.git", exact: "0.33.1")',
                '.package(path: "../deps/mlx-swift")')
update(package, before, after, "local-package.patch")

blocks = scratch / "Hunyuan3DKit/Sources/Hunyuan3DKit/Blocks.swift"
before = blocks.read_text()
after = replace(before, "    private let fusedDenseBias: Bool", """    private let fusedDenseBias: Bool
    private static let diagnoseWideDensePaint = ProcessInfo.processInfo.environment["HY3D_DIAG_WIDE_PAINT_DENSE"] == "1"
""".rstrip("\n"))
after = replace(after, "                return addMM(bias, x, weight.T)", """                if Self.diagnoseWideDensePaint, affineBits == nil, x.dtype == .float16,
                   weight.dtype == .float16, bias.dtype == .float16 {
                    return addMM(bias.asType(.float32), x.asType(.float32),
                                 weight.asType(.float32).T).asType(.float16)
                }
                return addMM(bias, x, weight.T)""")
update(blocks, before, after, "wide-projection.patch")

matmul = scratch / "deps/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/matmul.cpp"
before = matmul.read_text()
start = before.index("void steel_matmul_axpby(")
end = before.index("// GEMV dispatch", start)
section = before[start:end]
section = replace(section, "  char devc", """  static const bool force_regular_dense = std::getenv("HY3D_DIAG_NO_NAX_ADDMM") != nullptr;
  static const bool trace_dispatch = std::getenv("HY3D_DIAG_ADDMM_DISPATCH") != nullptr;
  if (CHECK_AB && force_regular_dense && a.dtype() == float16) {
    use_nax = false;
  }
  auto trace = [&](const char* route) {
    if (CHECK_AB && trace_dispatch) {
      std::fprintf(stderr, "hy3d-addmm route=%s dtype=%s M=%d N=%d K=%d batch=%d\\n",
                   route, a.dtype() == float16 ? "f16" : a.dtype() == float32 ? "f32" : "other",
                   M, N, K, batch_size_out);
    }
  };
  char devc""")
if include_matmul:
    section = replace(section, "  if (CHECK_AB && force_regular_dense && a.dtype() == float16) {", """  static const bool force_regular_matmul = std::getenv("HY3D_DIAG_NO_NAX_MATMUL") != nullptr;
  if ((CHECK_AB ? force_regular_dense : force_regular_matmul) && a.dtype() == float16) {""")
    section = replace(section, "    if (CHECK_AB && trace_dispatch) {", "    if (trace_dispatch) {")
    section = replace(section, 'hy3d-addmm route=%s dtype=%s M=%d N=%d K=%d batch=%d\\n",\n                   route,',
                      'hy3d-%s route=%s dtype=%s M=%d N=%d K=%d batch=%d\\n",\n'
                      '                   CHECK_AB ? "addmm" : "matmul", route,')
for anchor, line in (
    ("    return steel_gemm_splitk_axpby<CHECK_AB>(", '    trace("steel-split-k");'),
    ("    int sn = M < 2048 ? 1 : 2, ks = 4 / sn;", '    trace("nax-thin");'),
    ("    return steel_gemm_splitk_axpby_nax<CHECK_AB>(", '    trace("nax-split-k");'),
    ("    return steel_matmul_regular_axpby_nax<CHECK_AB>(", '    trace("nax-regular");'),
    ("  return steel_matmul_regular_axpby<CHECK_AB>(", '  trace("steel-regular");'),
):
    section = replace(section, anchor, line + "\n" + anchor)
after = "#include <cstdio>\n#include <cstdlib>\n" + before[:start] + section + before[end:]
update(matmul, before, after, "metal-dispatch.patch")
