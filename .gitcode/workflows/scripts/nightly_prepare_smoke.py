import json
import os
from pathlib import Path
import shlex

package_patterns = (
    "Ascend-mindxsdk-mxrec_linux-{arch}.tar.gz",
    "Ascend-recsdk-npu-ops-A2-TF-linux-{arch}.tar.gz",
    "Ascend-mindxsdk-hybrid-torchrec-1.2.0-pytorch2.7.1-linux-{arch}.tar.gz",
    "Ascend-mindxsdk-torchrec-1.2.0-npu-linux-{arch}.tar.gz",
    "Ascend-recsdk-npu-ops-A2-linux-{arch}.tar.gz",
)
template = json.loads(
    Path("resources/device_desc/mindsdk/mindsdk_rec_single_A2_device_env.json").read_text(encoding="utf-8")
)
# Normally the six INIs request ARM. Explicit device overrides may use either CPU architecture.
architectures = {node["cpu_arch"] for nodes in template["env_definition"].values() for node in nodes}
if os.environ["DEVICE_RESOURCE"].strip():
    architectures = {"ARM", "X86"}
aliases = {"ARM": "aarch64", "AARCH64": "aarch64", "X86": "x86_64", "X86_64": "x86_64"}
keys = [
    os.environ["OBS_PREFIX"].rstrip("/") + "/" + pattern.format(arch=aliases[arch.upper()])
    for arch in sorted(architectures)
    for pattern in package_patterns
]
with open(os.environ["ATOMGIT_OUTPUT"], "a", encoding="utf-8") as output:
    output.write("keys<<SMOKE_PACKAGE_KEYS\n" + "\n".join(keys) + "\nSMOKE_PACKAGE_KEYS\n")

script = Path("testcase/mindsdk/rec/Deployment/download_rec_code.sh")
original = script.read_text(encoding="utf-8")
# Keep the three external wheel downloads and their original version choices.
marker = "# 从obs拉取fbgemm_ascend"
external_downloads = "\n".join(
    line for line in original[original.index(marker) :].splitlines() if not line.startswith("obsutil config ")
)
settings = {
    "AK": os.environ["MINDCLUSTER_OBS_AK"],
    "SK": os.environ["MINDCLUSTER_OBS_SK"],
}
header = "#!/bin/bash\nset -euo pipefail\numask 077\n"
header += "".join(key + "=" + shlex.quote(value) + "\n" for key, value in settings.items())
downloads = r'''
OBS_CONFIG=$(mktemp)
trap 'rm -f -- "$OBS_CONFIG" "$0"' EXIT
# Only the three legacy external wheels still need device-side OBS access.
obsutil() { command obsutil "$@" -config="$OBS_CONFIG"; }
obsutil config -i="$AK" -k="$SK" -e=obs.cn-north-4.myhuaweicloud.com
mkdir -p ./build_images_torch
'''
script.write_text(header + downloads + "\n" + external_downloads, encoding="utf-8")
script.chmod(0o600)

# The executor transfers the testcase directory; upload its local packages to the test device.
test_file = script.with_name("test_mxrec_pull_code.py")
source = test_file.read_text(encoding="utf-8")
marker = '        sh_path = os.path.join(current, "download_rec_code.sh")'
if source.count(marker) != 1:
    raise RuntimeError("Cannot locate the RecSDK device preparation step")
upload = '        arch = rec.env.sendcmd_oneshot("uname -m").strip()\n'
upload += '        if arch not in ("aarch64", "x86_64"):\n            raise RuntimeError("Unsupported smoke device architecture: " + arch)\n'
upload += "        for pattern in " + repr(package_patterns) + ":\n"
upload += '            filename = pattern.format(arch=arch)\n'
upload += '            package = os.path.join(current, "run-packages", filename)\n'
upload += '            if not os.path.isfile(package):\n                raise RuntimeError("Missing current-run package: " + filename)\n'
upload += '            if environment.upload_file(package, os.path.join(mxrec_home, filename)) is False:\n                raise RuntimeError("Failed to upload package: " + filename)\n'
test_file.write_text(source.replace(marker, upload + marker), encoding="utf-8")
