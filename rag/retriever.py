"""Retrieval for the filing-intel RAG: text (two-stage, cosine top-k) and/or XBRL facts."""
import datetime as dt
import functools

import numpy as np
import pandas as pd

from rag import common, corpus, xbrl

DATE_WINDOW_DAYS = 10


@functools.lru_cache(maxsize=1)
def _model_a():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.TOKENIZER_A)
    model = AutoModelForSequenceClassification.from_pretrained(common.MODEL_A_DIR, dtype=torch.float32).eval()
    return tok, model


@functools.lru_cache(maxsize=1)
def _emb_a():
    return common.l2n(np.load(common.EMB_A))


def embed_a(text):
    """Question vector in the embeddings_a space: same as ml/kaggle/train.py predict(pool=True) -
    mean of the last hidden state over the attention mask, max_length 512 (fp32 on CPU instead of fp16 autocast)."""
    import torch
    tok, model = _model_a()
    x = tok([text], truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        h = model(**x, output_hidden_states=True).hidden_states[-1].float()
    m = x["attention_mask"].unsqueeze(-1).float()
    return ((h * m).sum(1) / m.sum(1)).numpy()


def _chunk_prefix(c):
    return f"{c['company']} 8-K accepted {c['accepted_ts'][:10]} {c['section']}: "


def retrieve(question, route="both", k_filings=3, k_chunks=6, log_name=None):
    ciks = corpus.resolve_companies(question)
    trace = {"resolved_ciks": ciks, "topk_backend": common.topk_backend()}
    out = {"route": route, "chunks": [], "facts": [], "trace": trace}
    if route in ("text", "both"):
        out["chunks"] = _text(question, ciks, k_filings, k_chunks, log_name, trace)
    if route in ("xbrl", "both"):
        out["facts"] = xbrl.lookup_for_question(question, ciks)
    return out


def _text(question, ciks, k_filings, k_chunks, log_name, trace):
    f = corpus.filings()
    cand = f[f["cik"].isin(ciks)] if ciks else f
    dates = corpus.dates_in(question)
    trace["date_filter"] = None
    if dates:
        ts = pd.to_datetime(cand["accepted_ts"]).dt.date
        win = np.zeros(len(cand), bool)
        for d in dates:
            win |= ((ts >= d - dt.timedelta(DATE_WINDOW_DAYS)) & (ts <= d + dt.timedelta(DATE_WINDOW_DAYS))).to_numpy()
        trace["date_filter"] = {"dates": [str(d) for d in dates], "window_days": DATE_WINDOW_DAYS,
                                "applied": bool(win.any())}
        if win.any():  # else: no filing of these companies in the window -> fall back to no date filter
            cand = cand[win]
    trace["n_candidates"] = len(cand)
    if cand.empty:
        trace["selected"] = []
        return []

    # Stage 1, filing level, on the EXISTING phase-2 embeddings. Model (a) was fine-tuned for 8-K event type and
    # separates event types well (precision@10 0.928), so among the company's filings in the window this picks
    # the right kind of filing (e.g. the 2.02 earnings release for an EPS question).
    s1, i1 = common.topk(embed_a(question), _emb_a()[cand["emb_row"].to_numpy()], k_filings,
                         log_name=log_name and log_name + "_s1")
    sel = cand.iloc[i1[0]]
    trace["selected"] = [{"accession": a, "company": c, "accepted_ts": t, "items": it, "score": round(float(s), 4)}
                         for a, c, t, it, s in zip(sel["accession"], sel["company"], sel["accepted_ts"],
                                                   sel["items"], s1[0])]

    # Stage 2, chunk level: text-embedding-3-small over the selected filings' chunks.
    chs = [c for a in sel["accession"] for c in corpus.chunks(a)]
    trace["n_chunks"] = len(chs)
    if not chs:
        return []
    X = common.l2n(common.embed([_chunk_prefix(c) + c["text"] for c in chs]))
    q = common.embed([question])
    s2, i2 = common.topk(q, X, k_chunks, log_name=log_name and log_name + "_s2")
    return [{**chs[i], "score": round(float(s), 4)} for s, i in zip(s2[0], i2[0])]
