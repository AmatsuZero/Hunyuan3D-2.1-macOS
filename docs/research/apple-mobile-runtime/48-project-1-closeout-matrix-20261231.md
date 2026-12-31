# Project #1 Closeout Matrix — 2026-12-31

## Scope and evidence labels

This report answers whether the entire GitHub Project #1 is complete. It distinguishes board progress from technical acceptance and keeps the existing evidence labels: **Verified**, **Documented**, **Estimated**, **Hypothesis**, and **Blocked**.

The authoritative compact GitHub readback is stored beside this report in `48-project-1-closeout-matrix-20261231.json`. It was generated from `gh project item-list 1 --owner AmatsuZero --format json` and the repository Milestone API on 2026-12-31.

## Current Project #1 state

- **Verified**: Project #1 is open (`closed=false`) and contains 30 items.
- **Verified**: 21 items are `Done`, 3 are `In Progress`, 3 are `Blocked`, and 3 are `Backlog`.
- **Verified**: Board completion by item count is `21/30 = 70%`.
- **Verified**: The current GitHub readback on 2027-01-01 is 21 Done, 3 In Progress, 3 Blocked and 3 Backlog; #19 is now explicitly Blocked pending system-event attribution and multi-device evidence.

**Documented**: The 70% figure is a tracking ratio. It is not a claim that the whole production scope is 70% quality-complete.

### Remaining items

| Status | Issues | Meaning |
|---|---|---|
| In Progress | #13, #24, #31 | Active acceptance gates remain open. |
| Blocked | #19, #15, #16 | #19 lacks strict system-event attribution and multi-device extension; #15/#16 lack required hardware evidence. |
| Blocked | #15, #16 | iPhone 17 Pro Max and physical iPad evidence cannot be collected with the currently available hardware. |
| Backlog | #25, #26, #27 | Ordinary-image end-to-end generation, production migration, and model distribution remain separate deliverables. |

## What is already accepted

- **Verified**: macOS Paint Engine dual-sample generation, Swift core stages, VAE, DINO, Reference UNet, PBR export, execution-policy evidence, and current-source MetalToolchain/BlockParity gates.
- **Verified**: iPhone 16 Pro Max can run the current-source app and complete Paint with GLB/PBR structure, coverage and release checks. The control replay `D7B7B34D-B0F7-44FA-A328-6E6761701233` passed 75/75 current-source trajectory checks and released MLX cache to zero.
- **Verified**: q8 bundle layout is valid, but q8 strict parity is outside the acceptance gate. q8 remains opt-in.
- **Hypothesis**: the historical dense baseline drift is narrowed to the `up_3_2_0` transformer interior; the first strict trajectory mismatch remains `guided_11`. No individual attention or feed-forward operator is proven as the root cause.

## Milestone dependencies

Project #1 spans several milestones, so closing Milestone #8 does not close the entire Project:

- **Verified**: Milestone #8, Paint Engine Alpha, has 24 closed and 3 open issues. Its remaining open issues are #13, #15 and #16.
- **Documented**: Milestone #9 contains the ordinary-image to PBR GLB pipeline and device-tier acceptance tracked by #25.
- **Documented**: Milestone #10 contains shared Swift Runtime production migration tracked by #26.
- **Documented**: Milestone #11 contains model installation, recovery and distribution tracked by #27.

## Closeout decision

- **Estimated**: The core Apple Paint Engine is on a credible path to completion because the Mac path and the iPhone 16 Pro Max execution path are already verified.
- **Blocked**: The entire Project cannot be marked complete while #13, #19, #24, #31, #25, #26 or #27 remain unresolved, and while #15/#16 have no accepted device evidence or an explicit scope decision. #19 is now explicitly Blocked because its exact Jetsam attribution and multi-device extension remain unproven.
- **Documented**: A defensible Project #1 close requires one of two explicit product decisions:
  1. finish all 30 board items, including Milestones #9–#11; or
  2. close the current Alpha scope after #13 and the selected device gates, then move #19/#25/#26/#27 into a separately scoped production project.

No issue is closed by this report. It is a scope and evidence correction so that board percentage, Milestone #8 status, and whole-project completion are not conflated.

## Next acceptance gates

1. Resolve the historical dense drift at the transformer interior or document a reviewed baseline update with exact evidence.
2. Complete iPhone 16 Pro Max Robot and Aloe strict dense acceptance for #13.
3. Decide whether iPhone 17 Pro Max and physical iPad are required for this Project or move them to a hardware-dependent follow-up.
4. Finish the independent Balanced policy and partial-residency acceptance for #24 and #31.
5. Keep #19, #25, #26 and #27 open until their own acceptance conditions are met.

## 2027-01-01 策略阶段更新

- **Verified**：实时 Project readback 为 30 项：21 Done、3 In Progress、3 Blocked、3 Backlog，按条目计数仍为 70%；#19 已从 In Progress 调整为 Blocked。
- **Verified**：Milestone #8 仍为 Open，24 closed、3 open；#13、#15、#16 仍未全部完成。
- **Documented**：#24 的独立策略报告 [`52-balanced-policy-closeout-20270101.md`](52-balanced-policy-closeout-20270101.md) 已收口 Quality、Low Memory 与 Balanced/q8 的边界。Quality 是无损候选，Low Memory 是有损候选，q8 继续 opt-in。
- **Blocked**：#24 仍不能关闭，因为组合 q8 严格质量门禁未通过；本阶段没有改变 Project 或 Milestone 状态。
- **Documented**：Wiki 已同步到 `db5d8b1`，Issue #24 已追加回读评论；原始 CLI/API 输出和哈希保存在 `experiments/apple-mobile-runtime/evidence/balanced-policy-closeout-20270101-4105DFD3-21EB-454D-BD1F-B5ECECFF15F7/`。
