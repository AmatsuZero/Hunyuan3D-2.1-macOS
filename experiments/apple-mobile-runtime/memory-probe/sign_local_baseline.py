"""Sign a copied Baseline app with an existing eligible development profile."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import tempfile

BUNDLE = "org.hunyuan3d.experiments.MemoryProbe"
LIMIT = "com.apple.developer.kernel.increased-memory-limit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unsigned", type=Path)
    parser.add_argument("signed", type=Path)
    parser.add_argument("device_details", type=Path)
    args = parser.parse_args()
    device = json.loads(args.device_details.read_text())["result"]["hardwareProperties"]["udid"]
    identities = subprocess.check_output(["security", "find-identity", "-v", "-p", "codesigning"], text=True)
    local_ids = set(re.findall(r'([A-F0-9]{40}) "Apple Development:', identities))
    profile_dir = Path.home() / "Library/Developer/Xcode/UserData/Provisioning Profiles"
    profiles = []
    for path in sorted(profile_dir.glob("*")):
        data = subprocess.run(["security", "cms", "-D", "-i", str(path)], capture_output=True)
        if data.returncode:
            continue
        profile = plistlib.loads(data.stdout)
        entitlements = profile.get("Entitlements", {})
        full_id = entitlements.get("application-identifier", "")
        prefix, _, bundle = full_id.partition(".")
        if bundle != BUNDLE and not (bundle.endswith("*") and BUNDLE.startswith(bundle[:-1])):
            continue
        if (device not in profile.get("ProvisionedDevices", []) or not entitlements.get("get-task-allow")
                or entitlements.get(LIMIT) or profile["ExpirationDate"] <= datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)):
            continue
        certs = {hashlib.sha1(cert).hexdigest().upper() for cert in profile.get("DeveloperCertificates", [])}
        if certs & local_ids:
            profiles.append((path, prefix, entitlements.get("com.apple.developer.team-identifier", prefix),
                             sorted(certs & local_ids)[0]))
    print(json.dumps({"eligible_baseline_profiles": len(profiles)}), flush=True)
    if not profiles:
        raise SystemExit("No locally usable Baseline development signing profile")
    profile, prefix, team, identity = profiles[0]
    app_info = plistlib.loads((args.unsigned / "Info.plist").read_bytes())
    if app_info["CFBundleIdentifier"] != BUNDLE or args.signed.exists():
        raise SystemExit("Requires the unsigned probe and a fresh destination")
    shutil.copytree(args.unsigned, args.signed)
    shutil.copyfile(profile, args.signed / "embedded.mobileprovision")

    sign = ["codesign", "--force", "--sign", identity, "--timestamp=none"]
    for library in sorted(args.signed.rglob("*.dylib")):
        subprocess.run([*sign, str(library)], check=True, capture_output=True)
    for framework in sorted(args.signed.rglob("*.framework"), key=lambda path: -len(path.parts)):
        subprocess.run([*sign, str(framework)], check=True, capture_output=True)
    with tempfile.TemporaryDirectory(prefix="h3d-probe-entitlements-") as directory:
        path = Path(directory) / "baseline.plist"
        path.write_bytes(plistlib.dumps({"application-identifier": prefix + "." + BUNDLE,
                                        "com.apple.developer.team-identifier": team, "get-task-allow": True}))
        signed = subprocess.run([*sign, "--entitlements", str(path), str(args.signed)], capture_output=True)
        if signed.returncode:
            raise SystemExit(signed.stderr.decode(errors="replace").replace(identity, "[redacted]"))
    subprocess.run(["codesign", "--verify", "--strict", "--deep", str(args.signed)], check=True)
    out = subprocess.run(["codesign", "-d", "--entitlements", ":-", str(args.signed)],
                         check=True, capture_output=True)
    entitlements = plistlib.loads(out.stdout)
    if entitlements.get(LIMIT) or entitlements["application-identifier"].split(".", 1)[1] != BUNDLE:
        raise SystemExit("unexpected signed application entitlements")
    print(json.dumps({"codesign_verified": True, "signed_increased_memory": False}), flush=True)


if __name__ == "__main__":
    main()
