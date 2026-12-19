"""Upload the two int8 ONNX models + tokenizer to the PRIVATE HF repo and record hashes.

    python -m ml.upload_hf

Uses HF_TOKEN from the environment (huggingface_hub reads it; never printed).
Writes results/phase2/models_manifest.json; the Phase 2 gate checks the remote
LFS sha256 of each file against it.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.phase2_checks import sha256  # noqa: E402

REPO = "k21december/filing-intel-models"
KO = ROOT / "data" / "kaggle_out"
MD = ROOT / "data" / "models"  # written by ml.export_onnx
FILES = {  # manifest key -> (local path, path in repo)
    "event_type_int8.onnx": (MD / "event_type_int8.onnx", "event_type_int8.onnx"),
    "eps_dir_int8.onnx": (MD / "eps_dir_int8.onnx", "eps_dir_int8.onnx"),
    "event_type_labels.json": (KO / "a" / "event_type_labels.json", "event_type_labels.json"),
}


def main():
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(REPO, private=True, exist_ok=True, repo_type="model")
    if not api.model_info(REPO).private:
        sys.exit(f"{REPO} exists but is public; refusing to upload")
    files = {}
    for key, (local, remote) in FILES.items():
        api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=REPO)
        files[key] = {"path": remote, "sha256": sha256(local), "bytes": local.stat().st_size}
    tok = KO / "a" / "tokenizer"
    api.upload_folder(folder_path=str(tok), path_in_repo="tokenizer", repo_id=REPO)
    for p in sorted(tok.iterdir()):
        files[f"tokenizer/{p.name}"] = {"path": f"tokenizer/{p.name}", "sha256": sha256(p), "bytes": p.stat().st_size}
    out = {"hf_repo": REPO, "private": True, "files": files,
           "note": "ml/export_onnx.py: onnxruntime quantize_dynamic, MatMul only, per-channel QInt8, full range; agreement in results/phase2/onnx_check.json"}
    (ROOT / "results/phase2/models_manifest.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"uploaded {len(files)} files to {REPO}")


if __name__ == "__main__":
    main()
