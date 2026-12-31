# CI Runner Recheck · 2027-01-01

## 结论

- **Verified**：GitHub API reports the only self-hosted runner as `mac-mini-17`, labels `self-hosted`, `macOS`, `ARM64`, `online`, `busy=false`.
- **Verified**：PR #89 required `build-kit` rerun `53024886172` failed before compilation. `actions/checkout@v4` attempted to fetch current head `96356514561d96ef27a53ada64195793e3e68c35` and returned `git upload-pack: not our ref`.
- **Verified**：The head SHA is present in the public GitHub repository branch, so the failure does not prove that the PR branch or commit is missing from GitHub.
- **Blocked**：From the local host, `snailycmacmini.local` does not resolve; SSH, ICMP and TCP probes to `192.168.50.114` time out. The runner cannot currently be inspected or have its mirror/network repaired through the authorized path.
- **Documented**：No BlockParity compilation ran in this recheck. PR #89/#90/#91 remain open, and no required check was bypassed or force-merged.
- **Verified**：After correcting the local working directory to `Hunyuan3DKit`, the same `7415744` source completed a fresh macOS `BlockParity` build with `BUILD SUCCEEDED` in 17.047 seconds.

## Evidence

Raw API JSON, PR status, failed rerun log, SSH/DNS/network probes, milestone/project readbacks, comments and SHA-256 are preserved in:

`experiments/apple-mobile-runtime/evidence/ci-runner-recheck-20270101-6473DB2A-2464-4815-B846-667B3252264D/`

The corrected local build receipt is preserved separately at:

`experiments/apple-mobile-runtime/evidence/blockparity-local-recheck-20270101-BED358C9-2313-4E98-AA27-A9120D664DB7/`

The Wiki was updated at commit `18bbb78`. A fresh Project API readback on 2027-01-01 confirms **Verified: 21/30 Done (70%)**, with 3 In Progress, 3 Blocked and 3 Backlog. Milestone #8 remains open with 24 closed and 3 open issues. The fresh readback and SHA-256 are preserved in `experiments/apple-mobile-runtime/evidence/project-1-status-refresh-981874C4-33D3-4040-AB44-7B0B5D96C6DB/`.

## Next gate

When Runner #17 is reachable again, inspect and back up the loaded GitLab/Actions runner configuration, repair the mirror or outbound GitHub route, and rerun PR #91 first. Only after the required `build-kit` check passes should PR #89 and the other documentation PRs be merged. The local build proves source compilation but does not satisfy the required self-hosted check. This CI boundary does not change the dense parity, q8, MemoryProbe or device acceptance labels.

No model weights, macOS default Python/MLX entrypoint, minimum OS version, or local `.venv` were changed or removed.
