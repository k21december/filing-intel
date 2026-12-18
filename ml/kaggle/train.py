# filing-intel Phase 2 GPU kernel. Pushed twice by ml/kaggle/push.sh with TASK = "a" or "b".
#   a: 8-K event type (9 classes), train <= 2022 / val 2023 / test 2024-2026, + embeddings
#   b: YoY EPS direction, walk-forward folds from folds.json, + one labelled leaky-ceiling fold
# Both: distilbert-base-uncased, max_len 512, fp16, AdamW, early stopping on val, int8 ONNX export.
TASK = "a"

import glob, gzip, json, os, subprocess, sys, time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx==1.19.1", "onnxruntime==1.23.2"], check=False)

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

T0 = time.time()
MODEL, MAX_LEN, LR = "distilbert-base-uncased", 512, 3e-5
# Real training only on a GPU. FI_DRY=1 is a local smoke test of the code path: 4 rows per split, 128 tokens,
# 1 epoch, run under `timeout 300`; it never produces a reported number.
DRY = os.environ.get("FI_DRY") == "1"
if DRY:
    MAX_LEN = 128  # dry run only checks the code path
assert DRY or torch.cuda.is_available(), "no GPU attached: refusing to train on CPU"
EPOCHS = 1 if DRY else {"a": 2, "b": 3}[TASK]
BS = 4 if DRY else 32  # CPU dry run OOMs at 32 x 512 tokens in 15 GB RAM
OUT = os.environ.get("FI_OUT", "/kaggle/working")
os.makedirs(OUT, exist_ok=True)
INP = os.environ.get("FI_INPUT", "/kaggle/input")
dev = torch.device("cpu" if DRY else "cuda")
AMP = dict(device_type=dev.type, dtype=torch.float16, enabled=not DRY)
torch.manual_seed(0)
np.random.seed(0)


def find(name):
    # Kaggle unzips .gz files on dataset upload, so accept the plain name too
    hits = glob.glob(f"{INP}/**/{name}", recursive=True) + glob.glob(f"{INP}/**/{name.removesuffix('.gz')}", recursive=True)
    assert hits, f"{name} not found under {INP}"
    return hits[0]


def read_jsonl(name):
    p = find(name)
    with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as fh:
        df = pd.DataFrame([json.loads(l) for l in fh])
    return df.groupby(df["split"] if "split" in df else df["test_year"], group_keys=False).head(4).reset_index(drop=True) if DRY else df


tok = AutoTokenizer.from_pretrained(MODEL)
LOG = {"task": TASK, "gpu": "cpu-dry-run" if DRY else torch.cuda.get_device_name(0), "n_gpu": torch.cuda.device_count(), "folds": {}}


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def encode(texts):
    return tok(list(texts), truncation=True, max_length=MAX_LEN)


def batches(enc, idx, labels=None):
    for i in range(0, len(idx), BS):
        b = idx[i:i + BS]
        feats = [{"input_ids": enc["input_ids"][j], "attention_mask": enc["attention_mask"][j]} for j in b]
        x = tok.pad(feats, return_tensors="pt")
        x = {k: v.to(dev) for k, v in x.items()}
        yield x, (torch.tensor(labels[b]).to(dev) if labels is not None else None)


@torch.no_grad()
def predict(model, enc, idx, pool=False):
    model.eval()
    order = np.argsort([len(enc["input_ids"][j]) for j in idx])  # length-sorted = less padding
    sidx = np.asarray(idx)[order]
    probs, embs = [], []
    for x, _ in batches(enc, sidx):
        with torch.autocast(**AMP):
            out = model(**x, output_hidden_states=pool)
        probs.append(torch.softmax(out.logits.float(), -1).cpu().numpy())
        if pool:
            h, m = out.hidden_states[-1].float(), x["attention_mask"].unsqueeze(-1).float()
            embs.append(((h * m).sum(1) / m.sum(1)).cpu().numpy().astype(np.float16))
    inv = np.argsort(order)
    return np.concatenate(probs)[inv], (np.concatenate(embs)[inv] if pool else None)


def train(enc, tr, va, y, n_cls, score, weights=None):
    """Fine-tune; keep the epoch with the best val score (early stopping, patience 1)."""
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=n_cls).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(tr) + BS - 1) // BS)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(dev.type, enabled=not DRY)
    lossf = torch.nn.CrossEntropyLoss(weight=None if weights is None else torch.tensor(weights, dtype=torch.float).to(dev))
    best, best_state, hist = -1, None, []
    rng = np.random.default_rng(0)
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(tr)
        # bucket by length inside chunks of 50 batches: fast, still shuffled
        chunks = [perm[i:i + BS * 50] for i in range(0, len(perm), BS * 50)]
        perm = np.concatenate([c[np.argsort([len(enc["input_ids"][j]) for j in c])] for c in chunks])
        bl = [perm[i:i + BS] for i in range(0, len(perm), BS)]
        rng.shuffle(bl)
        for k, b in enumerate(bl):
            x, t = next(batches(enc, b, y))
            with torch.autocast(**AMP):
                loss = lossf(model(**x).logits.float(), t)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            if k % 200 == 0 or DRY:
                log(f"ep {ep} step {k}/{len(bl)} loss {loss.item():.4f}")
        p, _ = predict(model, enc, va)
        s = score(y[va], p) if len(np.unique(y[va])) > 1 else float("nan")  # AUC undefined on a one-class val set
        hist.append(round(float(s), 6))  # nan when val has one class
        log(f"epoch {ep}: val score {s:.4f}")
        if best_state is None or s > best:  # nan never beats a real score but the first epoch is always kept
            best, best_state = s, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif ep >= 1:
            break  # patience 1
    model.load_state_dict(best_state)
    return model, {"val_history": hist, "best_epoch": int(np.nanargmax(hist)) if not np.isnan(hist).all() else 0, "n_train": len(tr), "n_val": len(va)}


class Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def export_onnx(model, name, sample_texts):
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    model = model.float().eval().cpu()
    x = tok(sample_texts[:4], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    fp32, int8 = f"{OUT}/{name}_fp32.onnx", f"{OUT}/{name}_int8.onnx"
    kw = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=17,
              dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}, "logits": {0: "b"}})
    try:
        torch.onnx.export(Logits(model), (x["input_ids"], x["attention_mask"]), fp32, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(Logits(model), (x["input_ids"], x["attention_mask"]), fp32, **kw)
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
    os.remove(fp32)
    with torch.no_grad():
        ref = torch.softmax(model(**x).logits, -1).numpy()
    sess = ort.InferenceSession(int8, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input_ids": x["input_ids"].numpy(), "attention_mask": x["attention_mask"].numpy()})[0]
    got = np.exp(got - got.max(-1, keepdims=True)); got /= got.sum(-1, keepdims=True)
    LOG[f"{name}_int8_check"] = {"max_abs_prob_diff_vs_torch": round(float(np.abs(got - ref).max()), 6),
                                 "argmax_agree": float((got.argmax(-1) == ref.argmax(-1)).mean()),
                                 "bytes": os.path.getsize(int8)}
    log(f"exported {int8}: {LOG[name + '_int8_check']}")
    model.to(dev)


def task_a():
    df = read_jsonl("task_a.jsonl.gz")
    classes = sorted(df["label"].unique())
    cid = {c: i for i, c in enumerate(classes)}
    y = df["label"].map(cid).to_numpy()
    enc = encode(df["text"])
    tr, va = np.where(df["split"] == "train")[0], np.where(df["split"] == "val")[0]
    freq = np.bincount(y[tr], minlength=len(classes))
    w = (freq.sum() / (len(classes) * np.maximum(freq, 1))) ** 0.5  # sqrt-balanced class weights
    macro = lambda yt, p: f1_score(yt, p.argmax(1), average="macro")
    model, info = train(enc, tr, va, y, len(classes), macro, w)
    LOG["folds"]["task_a"] = info
    probs, emb = predict(model, enc, np.arange(len(df)), pool=True)
    out = df[["accession", "split", "label"]].copy()
    out["pred_bert"] = [classes[i] for i in probs.argmax(1)]
    out["p_max"] = probs.max(1).round(6)
    out.to_csv(f"{OUT}/task_a_bert_preds.csv", index=False)
    np.save(f"{OUT}/embeddings_a.npy", emb.astype(np.float16))
    df[["accession", "split", "label"]].rename(columns={"label": "event_type"}).to_csv(f"{OUT}/embeddings_a_index.csv", index=False)
    json.dump({"classes": classes}, open(f"{OUT}/event_type_labels.json", "w"))
    export_onnx(model, "event_type", list(df["text"].iloc[:4]))


def task_b():
    df = read_jsonl("task_b.jsonl.gz")
    folds = json.load(open(find("folds.json")))
    df["lts"] = pd.to_datetime(df["label_ts"], utc=True)
    df["cut"] = pd.to_datetime(df["cutoff_ts"], utc=True)
    y = df["label"].to_numpy()
    auc = lambda yt, p: roc_auc_score(yt, p[:, 1])
    enc = encode(df["text"])
    lk_mask = df["leaky_text"].notna().to_numpy()
    enc_lk = encode(df["leaky_text"].fillna(""))
    preds = []
    last_model = None
    for kind, f in [("text", f) for f in folds["text"]] + [("leaky", f) for f in folds["leaky"]]:
        start = min(f["scored_test_years"])
        cut = pd.Timestamp(year=start, month=1, day=1, tz="UTC")
        e = enc_lk if kind == "leaky" else enc
        pool = (df["test_year"] < start) & (df["lts"] < cut)
        score_rows = df["test_year"].isin(f["scored_test_years"]) & ~df["history"]
        if kind == "leaky":
            pool &= lk_mask
            score_rows &= lk_mask
        tr_all = np.where(pool)[0]
        assert (df.loc[tr_all, "test_year"] < start).all(), "fold trains on its scored year"
        tr_all = tr_all[np.argsort(df.loc[tr_all, "cut"].to_numpy(), kind="stable")]
        n_va = max(int(round(VAL_FRAC * len(tr_all))), 1)  # last 15% of the window by time
        tr, va = tr_all[:-n_va], tr_all[-n_va:]
        log(f"fold {f['fold']}: train {len(tr)} val {len(va)} score {int(score_rows.sum())}")
        model, info = train(e, tr, va, y, 2, auc)
        sc = np.where(score_rows)[0]
        p, _ = predict(model, e, sc)
        info["n_scored"] = len(sc)
        LOG["folds"][f["fold"]] = info
        col, fcol = ("p_leaky", "leaky_fold") if kind == "leaky" else ("p_text", "fold")
        preds.append(pd.DataFrame({"cik": df.loc[sc, "cik"].values, "period_end": df.loc[sc, "period_end"].values,
                                   col: p[:, 1].round(6), fcol: f["fold"]}))
        if kind == "text":
            last_model = model  # latest walk-forward fold is the deployed model
        else:
            del model
        torch.cuda.empty_cache()
    text = pd.concat([d for d in preds if "p_text" in d])
    leaky = pd.concat([d for d in preds if "p_leaky" in d])
    keep = ["cik", "period_end", "test_year", "src_accession", "src_accepted_ts", "leaky_accession"]
    out = df.loc[~df["history"], keep].merge(text, on=["cik", "period_end"]).merge(leaky, on=["cik", "period_end"], how="left")
    out.to_csv(f"{OUT}/task_b_text_preds.csv", index=False)
    export_onnx(last_model, "eps_dir", list(df["text"].iloc[:4]))


VAL_FRAC = 0.15
{"a": task_a, "b": task_b}[TASK]()
tok.save_pretrained(f"{OUT}/tokenizer")
LOG["wall_seconds"] = round(time.time() - T0, 1)
json.dump(LOG, open(f"{OUT}/run_log_{TASK}.json", "w"), indent=1)
log("done")
