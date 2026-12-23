"""Build the frozen 50-question eval set: results/phase7/questions.jsonl.

    python -m rag.questions            # writes questions.jsonl + questions_build.json (cost, seed)

Mix (fixed): 20 xbrl, 20 text, 10 both. Gold comes from data, not from a model's opinion:
  xbrl: a quarterly XBRL fact (diluted EPS or net income) -> gold number = the fact value.
  both: diluted EPS whose value is printed in the Exhibit 99 press release of the company's
        Item 2.02 8-K for that quarter -> gold = the number + both sources (fact and press release).
  text: gpt-4.1 writes one question per sampled chunk, and the gold answer must be a span copied
        verbatim from that chunk (checked here; non-verbatim generations are discarded).
Every question names the company and the date, like a real analyst would.
"""
import hashlib
import json
import random
import re
from datetime import date, timedelta

import pandas as pd

from rag import common, corpus, xbrl

SEED = 7
N_XBRL, N_TEXT, N_BOTH = 20, 20, 10
YEARS = ("2019", "2020", "2021", "2022", "2023", "2024", "2025")
TEXT_SECTIONS = ("Item 1.01", "Item 2.02", "Item 5.02", "Item 5.07", "Item 7.01", "Item 8.01", "Exhibit 99")


def fmt_date(d):
    d = date.fromisoformat(str(d)[:10])
    return f"{d:%B} {d.day}, {d.year}"


def norm(s):
    return re.sub(r"\s+", " ", s.replace("\u00a0", " ")).strip().lower()


def quarter_facts(cik, concept):
    fs = [f for f in xbrl.facts(cik, concepts=[concept]) if f["fp"] in ("Q1", "Q2", "Q3") and f["form"] == "10-Q"
          and YEARS[0] <= f["end"][:4] <= YEARS[-1]]
    return fs


def eps_str(v):
    return f"{abs(v):.2f}"


def build(rng):
    F = corpus.filings()
    F = F[F.accepted_ts.str[:4].isin(YEARS)]
    ciks = sorted(F.cik.unique())
    rng.shuffle(ciks)
    used = set()
    out = []

    # both: EPS fact whose value appears in the matching 2.02 8-K's Exhibit 99
    for cik in ciks:
        if sum(q["type"] == "both" for q in out) >= N_BOTH:
            break
        rel = F[(F.cik == cik) & F["items"].str.contains("2.02", regex=False)]
        facts = quarter_facts(cik, "EarningsPerShareDiluted")
        rng.shuffle(facts)
        for f in facts[:6]:
            end = date.fromisoformat(f["end"])
            win = rel[(rel.accepted_ts.str[:10] > str(end)) & (rel.accepted_ts.str[:10] <= str(end + timedelta(days=50)))]
            if len(win) != 1:
                continue
            acc = win.iloc[0]
            ex = next((s["text"] for s in corpus.sections(acc.accession) if s["section"] == "Exhibit 99"), "")
            if not ex or not re.search(rf"(?<![\d.]){re.escape(eps_str(f['val']))}(?!\d)", ex):
                continue
            out.append({"type": "both", "question":
                        f"What diluted EPS did {acc.company} report for the fiscal quarter ended {fmt_date(f['end'])}, "
                        f"and which earnings release 8-K (filed around {fmt_date(acc.accepted_ts)}) announced it?",
                        "gold": {"answer_text": f"{f['val']} per diluted share, announced in 8-K {acc.accession}",
                                 "numbers": [{"value": f["val"], "tol": 0.005}],
                                 "sources": [{"kind": "fact", "cik": cik, "concept": f["concept"], "end": f["end"]},
                                             {"kind": "chunk", "accession": acc.accession, "section": "Exhibit 99"}]}})
            used.add(cik)
            break

    # xbrl: diluted EPS (10) and net income (10), one company each
    for cik in ciks:
        nx = sum(q["type"] == "xbrl" for q in out)
        if nx >= N_XBRL:
            break
        if cik in used:
            continue
        concept = "EarningsPerShareDiluted" if nx < N_XBRL // 2 else "NetIncomeLoss"
        facts = quarter_facts(cik, concept)
        if not facts:
            continue
        f = rng.choice(facts)
        name = F[F.cik == cik].company.iloc[0]
        if concept == "EarningsPerShareDiluted":
            q = f"What diluted earnings per share did {name} report for the fiscal quarter ended {fmt_date(f['end'])}?"
            gold_txt, tol = f"{f['val']} USD per diluted share", 0.005
        else:
            q = f"What net income (loss) did {name} report for the fiscal quarter ended {fmt_date(f['end'])}?"
            gold_txt, tol = f"{f['val']} USD", abs(f["val"]) * 0.005  # 0.5% lets "$1.23 billion" round
        out.append({"type": "xbrl", "question": q,
                    "gold": {"answer_text": gold_txt, "numbers": [{"value": f["val"], "tol": tol}],
                             "sources": [{"kind": "fact", "cik": cik, "concept": concept, "end": f["end"]}]}})
        used.add(cik)

    # text: one generated question per sampled chunk, answer must be verbatim in the chunk
    gen_sys = ("You write evaluation questions for a retrieval system over SEC 8-K filings. Given one passage, "
               "write ONE question about a specific fact stated in it (a person, amount, date, count, percentage, "
               "product, counterparty or vote result). The question must name the company and say 'in its 8-K filed "
               "on <date>' using the date given. It must be answerable from this passage alone and must not mention "
               "the passage. Avoid asking which Item a filing is, addresses, phone numbers, or boilerplate. "
               "The answer must be a short span (1-12 words) copied EXACTLY from the passage. "
               'Return JSON {"question": str, "answer": str} or {"skip": true} if the passage has no good fact.')
    pool = F[~F.cik.isin(used)].sample(frac=1.0, random_state=SEED)
    for _, r in pool.iterrows():
        if sum(q["type"] == "text" for q in out) >= N_TEXT:
            break
        if r.cik in used:
            continue
        chs = [c for c in corpus.chunks(r.accession) if c["section"] in TEXT_SECTIONS and len(c["text"].split()) > 80]
        if not chs:
            continue
        c = rng.choice(chs)
        g, _ = common.llm_json(gen_sys, f"Company: {r.company}\n8-K filing date: {fmt_date(r.accepted_ts)}\n"
                                        f"Section: {c['section']}\n\nPassage:\n{c['text']}", model=common.JUDGE_MODEL)
        a, qtext = str(g.get("answer", "")), str(g.get("question", ""))
        if g.get("skip") or not a or not qtext or norm(a) not in norm(c["text"]) or r.company.split()[0].lower() not in qtext.lower():
            continue
        out.append({"type": "text", "question": qtext,
                    "gold": {"answer_text": a, "numbers": [],
                             "sources": [{"kind": "chunk", "accession": r.accession, "section": c["section"]}]}})
        used.add(r.cik)
    return out


def main():
    rng = random.Random(SEED)
    m = common.Meter()
    tok = common.use_meter(m)
    qs = build(rng)
    common.reset_meter(tok)
    counts = {t: sum(q["type"] == t for q in qs) for t in ("xbrl", "text", "both")}
    assert counts == {"xbrl": N_XBRL, "text": N_TEXT, "both": N_BOTH}, counts
    random.Random(SEED).shuffle(qs)
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    p = common.RESULTS / "questions.jsonl"
    p.write_text("".join(json.dumps({"qid": f"q{i + 1:02d}", **q}) + "\n" for i, q in enumerate(qs)))
    (common.RESULTS / "questions_build.json").write_text(json.dumps(
        {"seed": SEED, "counts": counts, "generator_model": common.JUDGE_MODEL, "build_cost": m.as_dict(),
         "questions_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}, indent=1) + "\n")
    print(counts, m.as_dict())


if __name__ == "__main__":
    main()
