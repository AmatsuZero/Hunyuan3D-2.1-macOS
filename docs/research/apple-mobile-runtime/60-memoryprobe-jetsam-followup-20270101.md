# MemoryProbe Controlled Jetsam Follow-up — 2027-01-01

## Result

- **Verified**: iPhone 16 Pro Max (`00008140-0008703436D3001C`) ran the already signed Increased `MemoryProbe.personal` with `--probe-jetsam` from a fresh launch.
- **Verified**: 187 JSONL samples were collected. The probe reached `5,760 MiB` of touched CPU allocation and a sampled `phys_footprint` peak of `5,783.30 MiB`.
- **Verified**: the device delivered a Memory Warning; the probe released its buffers and emitted `jetsam_probe_survived`.
- **Blocked**: no new system JetsamEvent matched this run. The only top-level event returned by the immediate system crash-log readback was `JetsamEvent-2027-01-01-003256.ips`, timestamped 00:32:56. The run started at about 00:36:02, so that event predates this probe and is retained only as raw context.

## Evidence

The raw JSONL, launch receipt, system crash-log listing, copied pre-existing JetsamEvent, attribution record and SHA-256 manifest are preserved under:

`experiments/apple-mobile-runtime/evidence/memoryprobe-jetsam-A4575C7E-9711-48BF-80FC-73FB3105E401/`

This stage strengthens the single-device budget and safe-release evidence. It does not claim an exact system termination threshold, PID/time attribution, or 12 GiB/iPad coverage.

## Synchronization

- Issue #19 comment: `https://github.com/AmatsuZero/Hunyuan3D-2.1-macOS/issues/19#issuecomment-8259873071`
- Wiki commit: `807bb14`
- Project #1 remains open; #19 stays `In Progress`.
