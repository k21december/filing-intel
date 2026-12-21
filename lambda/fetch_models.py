"""Build-stage only: download the Phase 2 models from the private HF repo and verify sha256.

HF_TOKEN comes from a BuildKit secret mount for this one RUN step, so it never lands in a layer.
"""
import hashlib
import json
import os
import sys

from huggingface_hub import hf_hub_download

man = json.load(open(sys.argv[1]))
out = sys.argv[2]
for name, meta in man["files"].items():
    p = hf_hub_download(man["hf_repo"], name, token=os.environ["HF_TOKEN"], local_dir=out)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if h != meta["sha256"]:
        sys.exit(f"{name}: sha256 {h[:12]} != manifest {meta['sha256'][:12]}")
    print("ok", name, h[:12])
