#!/bin/bash
set -euo pipefail
script=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$script/../../.." && pwd)
evidence="$script/../evidence"
base=$(cd "${HY3D_REFMV_EVIDENCE_ROOT:?Pass a fresh evidence root in HY3D_REFMV_EVIDENCE_ROOT}" && pwd -P)
[[ "$(dirname "$base")" == "$(cd "$evidence" && pwd -P)" && "$(basename "$base")" == paint-reference-multiview-deltas-* ]]
prior_root="$evidence/paint-reference-multiview-15A28E1F-F00B-4905-904F-BC0FB12AFE48"
prior="$prior_root/device-D86A6BD9-F226-4BA2-B5B7-DDDB99F57125"
prior_mac="$prior_root/mac-trace-9B6F62A2-E068-4830-B5BA-4387F169EC26"
donor_file=reference-multiview-deltas.safetensors
set_mode() {
    mode=$1
    case "$mode" in
        control) substitute=false ;;
        reference|multiview|both) substitute=true ;;
        *) echo "Expected control, reference, multiview or both" >&2; return 64 ;;
    esac
}
device=00008140-0008703436D3001C
bundle=org.hunyuan3d.experiments.MemoryProbe.personal
dc() { rtk proxy xcrun devicectl device "$@"; }
copy() { local direction=$1; shift; dc copy "$direction" --device "$device" --domain-type appDataContainer --domain-identifier "$bundle" --timeout 120 "$@"; }
files() { dc info files --device "$device" --domain-type appDataContainer --domain-identifier "$bundle" --timeout 15 --subdirectory "$1" --no-recurse; }
collect() {
    local capture="$out/readback-$(uuidgen)" n qkv_digest delta_digest
    mkdir "$capture"
    qkv_digest=$(shasum -a 256 "$out/fixture/self-attention-qkv.safetensors" | cut -d " " -f1)
    delta_digest=null
    if [[ "$substitute" == true ]]; then
        delta_digest=$(shasum -a 256 "$out/fixture/$donor_file" | cut -d " " -f1 | jq -R .)
    fi
    jq -e '.info.outcome == "success" and (.result.process.processIdentifier > 0)' "$out/launch.json" >/dev/null
    for n in $(seq 1 40); do
        files "$remote" > "$capture/poll-$n.log" 2>&1 || true
        if rg -q "^receipt\.json[[:space:]]" "$capture/poll-$n.log"; then
            copy from --source "$remote/receipt.json" --destination "$capture/receipt.json" > "$capture/copy-receipt.log" 2>&1
            copy from --source "$remote/telemetry.jsonl" --destination "$capture/telemetry.jsonl" > "$capture/copy-telemetry.log" 2>&1
            if [[ ! -e "$out/terminal-receipt.json" ]]; then
                cp -n "$capture/receipt.json" "$out/terminal-receipt.json"
            fi
            jq -e --arg id "$id" --arg qkv "$qkv_digest" \
                --argjson substitute "$substitute" --argjson digest "$delta_digest" '
                .status == "success" and .reason == "completed" and .runID == $id
                and .frozenStep == 4 and .traceSpatialProjInAll == true
                and .traceFirstSpatialTransformerBranch == 2 and .traceFirstReferenceMultiview == true
                and .traceFirstResNet == false and .substituteFirstSpatialProjIn == true
                and .substituteFirstSelfAttentionQKV == true and .selfAttentionQKVDonorSHA256 == $qkv
                and ((.substituteFirstReferenceMultiviewDeltas // false) == $substitute)
                and .referenceMultiviewDeltasDonorSHA256 == $digest' "$capture/receipt.json"
            copy from --source "$remote/output" --destination "$capture/output" > "$capture/copy-output.log" 2>&1
            (cd "$capture" && shasum -a 256 receipt.json telemetry.jsonl output/frozen-step.safetensors) > "$capture/result.sha256"
            printf "%s\n" "$capture"
            return
        fi
        sleep 8
    done
    echo "No terminal receipt observed; run collect $out for the same UUID." >&2
    return 2
}
if [[ ${1:-} == collect ]]; then
    out=$(cd "${2:?Existing device run directory required}" && pwd)
    [[ $(dirname "$out") == "$base" && $(basename "$out") == device-* ]]
    id=$(cat "$out/run-id.txt")
    set_mode "$(cat "$out/mode.txt")"
    [[ "$id" =~ ^[[:xdigit:]]{8}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{12}$ ]]
    [[ $(basename "$out") == "device-$id" ]]
    remote="Documents/paint-frozen-step-$id"
    [[ "$remote" == "$(cat "$out/remote.txt")" ]]
    collect
    exit
fi
set_mode "${1:?Usage: run-device.sh MODE [PREVIOUS_RUN_DIR] | collect RUN_DIR}"
id=$(uuidgen)
out="$base/device-$id"
remote="Documents/paint-frozen-step-$id"
mkdir "$out" "$out/fixture"
printf "%s\n" "$id" > "$out/run-id.txt"
printf "%s\n" "$mode" > "$out/mode.txt"
printf "%s\n" "$remote" > "$out/remote.txt"
printf "%s\n" "$out"
dc info details --device "$device" --timeout 20 --json-output "$out/device-details.json" > "$out/device-details.log" 2>&1
jq -e ".result.hardwareProperties.marketingName == \"iPhone 16 Pro Max\" and .result.connectionProperties.tunnelState == \"connected\"" "$out/device-details.json" >/dev/null
dc info processes --device "$device" --timeout 20 --json-output "$out/processes-before.json" > "$out/processes-before.log" 2>&1
running=$(jq -r ".result.runningProcesses[] | select((.executable // \"\") | contains(\"/MemoryProbeIncreased.personal.app/\")) | .processIdentifier" "$out/processes-before.json")
restart=()
if [[ -n "$running" ]]; then
    previous=$(cd "${2:?Previous run directory with a terminal receipt is required}" && pwd)
    launch="$previous/launch.json"
    terminal="$previous/terminal-receipt.json"
    terminal_id=$(jq -er 'select(.status == "success" or .status == "failed" or .status == "stopped") | .runID' "$terminal")
    [[ $(basename "$previous") == "device-$terminal_id" ]]
    [[ "$running" == "$(jq -er '.result.process.processIdentifier' "$launch")" ]]
    executable=$(jq -er '.result.process.executable' "$launch")
    jq -e --argjson pid "$running" --arg executable "$executable" \
        'any(.result.runningProcesses[]; .processIdentifier == $pid and .executable == $executable)' \
        "$out/processes-before.json" >/dev/null
    restart=(--terminate-existing)
fi
(cd "$prior/fixture" && shasum -a 256 -c ../fixture.sha256) > "$out/source-fixture-readback.log"
for file in assets.json conditions.safetensors first-spatial-proj-in.safetensors frozen-trajectory.safetensors self-attention-qkv.safetensors; do
    cp -c "$prior/fixture/$file" "$out/fixture/$file"
done
jq --argjson substitute "$substitute" \
    '. + {traceFirstReferenceMultiview: true} | if $substitute then . + {substituteFirstReferenceMultiviewDeltas: true} else . end' \
    "$prior/fixture/frozen-step.json" > "$out/fixture/frozen-step.json"
if [[ "$substitute" == true ]]; then
    "$repo/.venv/bin/python" "$script/compare.py" donor --mode "$mode" --prior-mac "$prior_mac" \
        --output "$out/fixture/$donor_file" > "$out/donor.json"
fi
(cd "$out/fixture" && shasum -a 256 ./*) > "$out/fixture.sha256"
asset_dir=$(jq -er ".inner_unet | split(\"/\") | .[2]" "$out/fixture/assets.json")
files "Documents/$asset_dir" > "$out/assets-on-device.log" 2>&1
rg -q "^inner_unet\.safetensors[[:space:]]" "$out/assets-on-device.log"
rg -q "^scheduler\.json[[:space:]]" "$out/assets-on-device.log"
copy to --source "$out/fixture" --destination "$remote/fixture" > "$out/upload.log" 2>&1
copy from --source "$remote/fixture" --destination "$out/fixture-readback" > "$out/fixture-copy-back.log" 2>&1
(cd "$out/fixture-readback" && shasum -a 256 -c ../fixture.sha256) > "$out/fixture-readback.log"
DEVICECTL_CHILD_MLX_CONV_WINOGRAD=0 dc process launch --device "$device" --timeout 30     ${restart[@]+"${restart[@]}"} --json-output "$out/launch.json" "$bundle" -- "$id" --probe-paint-frozen-step     > "$out/launch.log" 2>&1
jq -e ".result.launchOptions.environmentVariables.MLX_CONV_WINOGRAD == \"0\"" "$out/launch.json" >/dev/null
collect
