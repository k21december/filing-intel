"""Run the built Lambda image under the runtime interface emulator (RIE, bundled in the AWS base).

  python scripts/lambda_local.py parity IMAGE   -> results/phase5/parity.json
      3 fixture filings scored in the container (score_only event via RIE) vs ml/scoring.py locally
      (same int8 ONNX files, FI_MODEL_DIR=data/models). Fails if any prob differs by > 1e-6.
  python scripts/lambda_local.py bench IMAGE    -> results/phase5/memory_bench.json
      cold (first request: model load + hash check) and warm latency of the Item 2.02 fixture
      (both models) at 1024/1536/2048 MB with the CPU share Lambda gives that memory
      (1 vCPU per 1769 MB), plus peak container memory from cgroup v2 memory.peak.
"""
import gzip
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIX = ROOT / "tests" / "fixtures" / "lambda"
OUT = ROOT / "results" / "phase5"
DOCKER = os.environ.get("DOCKER", "sudo docker").split()
URL = "http://127.0.0.1:{port}/2015-03-31/functions/function/invocations"
TOL = 1e-6


def fixtures():
    return [dict(f, text=gzip.decompress((FIX / f["file"]).read_bytes()).decode())
            for f in json.loads((FIX / "fixtures.json").read_text())]


def start(image, mem_mb, port):
    cpus = f"{mem_mb / 1769:.3f}"
    cid = subprocess.check_output(DOCKER + ["run", "-d", "--rm", "-p", f"127.0.0.1:{port}:8080",
                                            f"--memory={mem_mb}m", f"--cpus={cpus}", image], text=True).strip()
    for _ in range(100):  # RIE answers once the runtime is up
        try:
            urllib.request.urlopen(URL.format(port=port).replace("/2015-03-31/functions/function/invocations", ""), timeout=1)
        except urllib.error.HTTPError:
            break
        except Exception:
            time.sleep(0.1)
            continue
        break
    return cid, float(cpus)


def invoke(port, event):
    req = urllib.request.Request(URL.format(port=port), data=json.dumps(event).encode(), method="POST")
    t = time.perf_counter()
    body = urllib.request.urlopen(req, timeout=120).read()
    return json.loads(body), (time.perf_counter() - t) * 1000


def image_id(image):
    return subprocess.check_output(DOCKER + ["image", "inspect", "-f", "{{.Id}}", image], text=True).strip()


def maxdiff(a, b):
    d = 0.0
    if (a["eps_up_prob"] is None) != (b["eps_up_prob"] is None) or (a["event_probs"] is None) != (b["event_probs"] is None):
        return float("inf")
    if a["eps_up_prob"] is not None:
        d = abs(a["eps_up_prob"] - b["eps_up_prob"])
    if a["event_probs"]:
        if a["event_probs"].keys() != b["event_probs"].keys():
            return float("inf")
        d = max([d] + [abs(a["event_probs"][k] - b["event_probs"][k]) for k in a["event_probs"]])
    return d


def parity(image):
    os.environ.setdefault("FI_MODEL_DIR", str(ROOT / "data" / "models"))
    from ml import scoring
    fx = fixtures()
    cid, _ = start(image, 2048, 9011)
    try:
        resp, _ = invoke(9011, {"score_only": [{k: f[k] for k in ("id", "text", "form", "items")} for f in fx]})
    finally:
        subprocess.run(DOCKER + ["stop", cid], capture_output=True)
    rows, worst = [], 0.0
    for f in fx:
        loc, lam = scoring.score(f["text"], f["form"], f["items"]), resp["scores"][f["id"]]
        d = maxdiff(loc, lam)
        same = all(loc[k] == lam[k] for k in ("event_type", "model_a_sha256", "model_b_sha256"))
        worst = max(worst, d if same else float("inf"))
        rows.append({"id": f["id"], "accession": f["file"].removesuffix(".txt.gz"), "form": f["form"],
                     "event_type": lam["event_type"], "eps_up_prob": lam["eps_up_prob"],
                     "max_abs_diff": round(d, 9), "labels_and_hashes_equal": same})
    out = {"image": image, "image_id": image_id(image), "tolerance": TOL, "n_fixtures": len(rows),
           "max_abs_diff": round(worst, 9), "pass": worst <= TOL, "fixtures": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


def bench(image, warm_n=5):
    f = next(x for x in fixtures() if "2.02" in x["items"])
    ev = {"score_only": [{k: f[k] for k in ("id", "text", "form", "items")}]}
    res = []
    for mem in (1024, 1536, 2048):
        cid, cpus = start(image, mem, 9012)
        try:
            _, cold = invoke(9012, ev)
            warm = [invoke(9012, ev)[1] for _ in range(warm_n)]
            peak = int(subprocess.check_output(DOCKER + ["exec", cid, "cat", "/sys/fs/cgroup/memory.peak"], text=True))
        finally:
            subprocess.run(DOCKER + ["stop", cid], capture_output=True)
        res.append({"memory_mb": mem, "cpus": cpus, "cold_ms": round(cold, 1),
                    "warm_median_ms": round(statistics.median(warm), 1), "peak_mem_mb": round(peak / 2**20, 1)})
        print(res[-1], flush=True)
    out = {"image": image, "image_id": image_id(image), "fixture": f["file"],
           "note": "local docker --cpus = memory/1769 approximates Lambda's CPU share; RIE, not real Lambda",
           "results": res}
    (OUT / "memory_bench.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit({"parity": parity, "bench": bench}[sys.argv[1]](sys.argv[2]))
