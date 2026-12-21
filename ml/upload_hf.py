"""Write results/phase2/models_manifest.json for the two int8 ONNX models + tokenizer,
then upload them to the PRIVATE HF repo.

    python -m ml.upload_hf                  # manifest + upload (needs write-scoped HF_TOKEN)
    python -m ml.upload_hf --manifest-only  # manifest from local files, hf_uploaded=false

Uses HF_TOKEN from the environment (huggingface_hub reads it; never printed).
The offline Phase 2 gate checks the hashes; the online gate also checks hf_uploaded
and the remote LFS sha256 of each file against the manifest.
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
TOK = KO / "a" / "tokenizer"
OUT = ROOT / "results/phase2/models_manifest.json"
FILES = {  # manifest key -> (local path, path in repo)
    "event_type_int8.onnx": (MD / "event_type_int8.onnx", "event_type_int8.onnx"),
    "eps_dir_int8.onnx": (MD / "eps_dir_int8.onnx", "eps_dir_int8.onnx"),
    "event_type_labels.json": (KO / "a" / "event_type_labels.json", "event_type_labels.json"),
}


def manifest(uploaded):
    files = {k: {"path": remote, "sha256": sha256(local), "bytes": local.stat().st_size}
             for k, (local, remote) in FILES.items()}
    for p in sorted(TOK.iterdir()):
        files[f"tokenizer/{p.name}"] = {"path": f"tokenizer/{p.name}", "sha256": sha256(p), "bytes": p.stat().st_size}
    met = json.loads((ROOT / "results/phase2/metrics.json").read_text())
    oc = json.loads((ROOT / "results/phase2/onnx_check.json").read_text())
    return {"hf_repo": REPO, "private": True, "hf_uploaded": uploaded, "files": files,
            "models": {  # headline numbers are from the GPU fp16 model; int8 drift is from onnx_check.json
                "event_type_int8.onnx": {"task": "a: 8-K event type (9 classes)", "base": "distilbert-base-uncased",
                                         "test_macro_f1_gpu": met["task_a"]["macro_f1"], **oc["event_type_int8"]},
                "eps_dir_int8.onnx": {"task": "b: next-quarter YoY diluted EPS direction", "base": "distilbert-base-uncased",
                                      "walk_forward_auc_gpu": met["task_b"]["auc"], **oc["eps_dir_int8"]}},
            "note": "ml/export_onnx.py: onnxruntime quantize_dynamic, MatMul only, per-channel QInt8, full range; agreement in results/phase2/onnx_check.json"}


def write(m):
    OUT.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")


def main():
    write(manifest(False))  # local hashes first, so the manifest exists even if the upload fails
    if "--manifest-only" in sys.argv:
        print(f"wrote {OUT.relative_to(ROOT)} (hf_uploaded=false)")
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(REPO, private=True, exist_ok=True, repo_type="model")
    if not api.model_info(REPO).private:
        sys.exit(f"{REPO} exists but is public; refusing to upload")
    for local, remote in FILES.values():
        api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=REPO)
    api.upload_folder(folder_path=str(TOK), path_in_repo="tokenizer", repo_id=REPO)
    write(manifest(True))
    print(f"uploaded {len(FILES) + len(list(TOK.iterdir()))} files to {REPO}")


if __name__ == "__main__":
    main()
