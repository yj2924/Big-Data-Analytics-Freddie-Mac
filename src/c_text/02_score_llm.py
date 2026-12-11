import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import pandas as pd

DEFAULT_MODEL = "gemini-3.8-flash"
PRICES = {"gemini-3.8-flash": (0.75, 3.75), "gemini-3.6-flash": (0.75, 3.75), "gemini-3.5-flash-lite": (0.30, 2.50)}
TOPICS = ["housing", "labor", "credit"]
SEED = 6893

SYSTEM_PROMPT = """You are an economist reading one regional report from the Federal Reserve's Beige Book. \
The report describes economic conditions in one Federal Reserve district, compared with the previous report \
about six weeks earlier.

Score three topics for this district:
- housing: residential real estate. Home sales, house prices, residential construction, mortgage demand, rents.
- labor: employment and hiring, layoffs, labor demand, wages.
- credit: lending conditions, loan demand, credit quality, delinquencies, bank lending standards.

Scale, describing the change since the previous report:
-2  sharp deterioration
-1  mild deterioration
 0  flat, mixed or little change
+1  mild improvement
+2  strong improvement
For labor, rising employment or hiring is an improvement. For credit, easier lending, stronger loan demand and \
fewer delinquencies are improvements. Rising wages alone are not a deterioration.

Rules:
- Use only what this report says. Do not use anything you know about the period, other districts or later events.
- If the report says nothing about a topic, set discussed to false and score to 0.
- evidence is one short quote (at most 30 words) copied exactly from the report that best supports the score. \
Use an empty string when the topic is not discussed."""

TOPIC_SCHEMA = {
    "type": "object",
    "properties": {
        "discussed": {"type": "boolean"},
        "score": {"type": "integer", "enum": [-2, -1, 0, 1, 2]},
        "evidence": {"type": "string"},
    },
    "required": ["discussed", "score", "evidence"],
    "additionalProperties": False,
}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {t: TOPIC_SCHEMA for t in TOPICS},
    "required": TOPICS,
    "additionalProperties": False,
}
PROMPT_VERSION = hashlib.sha256((SYSTEM_PROMPT + json.dumps(OUTPUT_SCHEMA, sort_keys=True)).encode()).hexdigest()[:10]


def user_message(text: str) -> str:
    return f"<report>\n{text}\n</report>\n\nScore housing, labor and credit for this report."


def gen_config() -> dict:
    return {
        "system_instruction": SYSTEM_PROMPT,
        "temperature": 0.0,
        "seed": SEED,
        "response_mime_type": "application/json",
        "response_json_schema": OUTPUT_SCHEMA,
        "max_output_tokens": 16000,
    }


def load_reports(path: str) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d = d[d["district_num"].between(1, 12)].copy()
    d["key"] = d["issue"] + "-" + d["district_code"]
    return d.set_index("key", drop=False)


def pilot_sample(d: pd.DataFrame, n: int, seed: int = 7) -> pd.DataFrame:
    yr = d["release_date"].dt.year
    era = pd.cut(yr, [1997, 2006, 2010, 2016, 2019, 2026], labels=["1998-06", "2007-10", "2011-16", "2017-19", "2020-26"])
    per = max(1, n // era.nunique())
    pick = (d.assign(era=era).groupby("era", observed=True, group_keys=False)
             .apply(lambda g: g.sample(min(per, len(g)), random_state=seed)))
    return pick.head(n)


def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_ok(evidence: str, text: str) -> bool:
    t = _norm(text)
    parts = [p.strip(" .\"'") for p in re.split(r"\.\.\.|…", _norm(evidence))]
    parts = [p for p in parts if p]
    return bool(parts) and all(p in t for p in parts)


def raw_dir(out: str, run: str) -> str:
    p = os.path.join(out, "scores_raw", run)
    os.makedirs(p, exist_ok=True)
    return p


def save_result(out, run, key, model, scores, usage, backend):
    rec = {"key": key, "model": model, "backend": backend, "prompt_version": PROMPT_VERSION, "temperature": 0.0,
           "seed": SEED, "scores": scores, "usage": usage}
    path = os.path.join(raw_dir(out, run), f"{key}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(path + ".tmp", path)


def parse_response(resp) -> tuple:
    fb = getattr(resp, "prompt_feedback", None)
    if fb is not None and getattr(fb, "block_reason", None):
        return None, f"prompt blocked ({fb.block_reason})"
    cands = getattr(resp, "candidates", None) or []
    if not cands:
        return None, "no candidates"
    reason = getattr(cands[0].finish_reason, "name", str(cands[0].finish_reason))
    if reason != "STOP":
        return None, f"finish_reason {reason}"
    try:
        scores = json.loads(resp.text)
    except (json.JSONDecodeError, TypeError) as e:
        return None, f"bad JSON: {e}"
    bad = [t for t in TOPICS if not isinstance(scores.get(t), dict) or scores[t].get("score") not in (-2, -1, 0, 1, 2)]
    return (None, f"schema violation in {bad}") if bad else (scores, None)


def usage_dict(resp) -> dict:
    u = resp.usage_metadata
    return {"input_tokens": u.prompt_token_count or 0,
            "output_tokens": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
            "thinking_tokens": u.thoughts_token_count or 0}


def cost(model, inp, out, batch=False):
    if model not in PRICES:
        return None
    pi, po = PRICES[model]
    c = (inp * pi + out * po) / 1e6
    return c / 2 if batch else c


def cmd_dry_run(a, d):
    ex = d.iloc[0]
    print(f"model {a.model} | prompt_version {PROMPT_VERSION} | temperature 0 | seed {SEED}")
    print("\n===== SYSTEM PROMPT =====\n" + SYSTEM_PROMPT)
    print("\n===== EXAMPLE USER MESSAGE (first 600 chars) =====\n" + user_message(ex["text"])[:600] + " ...")
    prompt_tok = int(len(SYSTEM_PROMPT.split()) * 1.33) + 300
    inp = (d["n_words"] * 1.33 + prompt_tok).sum()
    for out_tok in (300, 1000, 2500):
        c = cost(a.model, inp, len(d) * out_tok)
        price = f"standard ${c:,.2f}, batch ${c/2:,.2f}" if c is not None else "price unknown for this model"
        print(f"estimate, {out_tok:>5} output tokens per report: input {inp/1e6:.1f}M tokens, {price}")
    print("The pilot measures the real output tokens.")


def make_client(a):
    try:
        from google import genai
    except ImportError:
        sys.exit("Google's SDK is missing: pip install google-genai")
    if a.backend == "vertex":
        if not a.project:
            sys.exit("Vertex needs --project (or GOOGLE_CLOUD_PROJECT). `dry-run` works without it.")
        return genai.Client(vertexai=True, project=a.project, location=a.location)
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("No Gemini API key found. Set GEMINI_API_KEY in your shell and retry. `dry-run` works without it.")
    return genai.Client()


def vertex_request(client, model, text) -> dict:
    from google.genai import models, types
    params = {"model": model, "contents": [types.Content(role="user", parts=[types.Part(text=user_message(text))])],
              "config": types.GenerateContentConfig(**gen_config())}
    req = models._GenerateContentParameters_to_vertex(client._api_client, params)
    return {k: v for k, v in req.items() if not k.startswith("_") and k != "model"}


def gcloud_storage(*args):
    try:
        subprocess.run(["gcloud", "storage", *args], check=True)
    except FileNotFoundError:
        sys.exit("gcloud CLI not found (needed to copy batch files to and from Cloud Storage)")


def score_one_by_one(a, sample):
    from google.genai import errors
    client = make_client(a)
    rows, tot_in, tot_out = [], 0, 0
    for key, r in sample.iterrows():
        path = os.path.join(raw_dir(a.out, a.run), f"{key}.json")
        while not os.path.exists(path):
            try:
                resp = client.models.generate_content(model=a.model, contents=user_message(r["text"]),
                                                      config=gen_config())
            except errors.ClientError as e:
                if e.code == 429 and "PerDay" in str(e):
                    sys.exit(f"{key}: daily request quota used up, rerun later (saved reports are kept)")
                if e.code == 429:
                    print(f"{key}: rate limited, waiting 60 s"); time.sleep(60); continue
                sys.exit(f"{key}: request rejected ({e.code}), fix before scoring more: {e}")
            except errors.ServerError as e:
                print(f"{key}: server error {e.code}, retrying in 30 s"); time.sleep(30); continue
            scores, problem = parse_response(resp)
            if problem:
                print(f"{key}: {problem}"); break
            save_result(a.out, a.run, key, a.model, scores, usage_dict(resp), a.backend)
            time.sleep(a.sleep)
        if not os.path.exists(path):
            continue
        rec = json.load(open(path))
        u = rec["usage"]; tot_in += u["input_tokens"]; tot_out += u["output_tokens"]
        s = rec["scores"]
        rows.append({"key": key, **{t: (s[t]["score"] if s[t]["discussed"] else None) for t in TOPICS},
                     "quotes_ok": sum(quote_ok(s[t]["evidence"], r["text"]) for t in TOPICS if s[t]["discussed"]),
                     "discussed": sum(s[t]["discussed"] for t in TOPICS),
                     "think_tok": u["thinking_tokens"], "out_tok": u["output_tokens"]})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print(res.to_string(index=False))
    return res, tot_in, tot_out


def cmd_pilot(a, d):
    res, tot_in, tot_out = score_one_by_one(a, pilot_sample(d, a.n))
    if len(res):
        c = cost(a.model, tot_in, tot_out)
        line = (f"\n{len(res)} reports | quotes found in text: {res.quotes_ok.sum()}/{res.discussed.sum()} | "
                f"avg output tokens {tot_out/len(res):.0f} (thinking {res.think_tok.mean():.0f})")
        if c is not None:
            per = c / len(res)
            line += (f" | cost ${c:.3f} -> all {len(d)} reports: standard ${per*len(d):,.2f}, "
                     f"batch ${per*len(d)/2:,.2f} (paid tier)")
        print(line)
        print("Read each score next to its evidence quote: scores_raw/" + a.run)


def cmd_online(a, d):
    done = {f[:-5] for f in os.listdir(raw_dir(a.out, a.run)) if f.endswith(".json")}
    todo = d[~d["key"].isin(done)]
    if todo.empty:
        print("nothing to score"); return
    if len(todo) > a.max_online:
        sys.exit(f"{len(todo)} reports not scored yet, more than --max-online {a.max_online}: use batch-submit "
                 f"(half price) or raise --max-online")
    res, tot_in, tot_out = score_one_by_one(a, todo)
    c = cost(a.model, tot_in, tot_out)
    print(f"{len(res)} of {len(todo)} reports scored" + (f", cost ${c:.3f}" if c is not None else ""))
    if len(res) < len(todo):
        sys.exit("some reports were not scored, see the messages above")


def cmd_batch_submit(a, d):
    client = make_client(a)
    done = {f[:-5] for f in os.listdir(raw_dir(a.out, a.run)) if f.endswith(".json")}
    todo = d[~d["key"].isin(done)]
    if a.keys:
        todo = todo[todo["key"].isin({k.strip() for k in open(a.keys) if k.strip()})]
    if a.limit:
        todo = todo.head(a.limit)
    if todo.empty:
        print("nothing to score"); return
    jobs_path = os.path.join(a.out, f"batch_{a.run}.json")
    jobs = json.load(open(jobs_path)) if os.path.exists(jobs_path) else []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if a.backend == "vertex":
        if not a.bucket:
            sys.exit("Vertex batch needs --bucket gs://<bucket> in the same project")
        name = f"beige-book-{a.run}-{PROMPT_VERSION}-{stamp}"
        local = os.path.join(a.out, "batch_io", name, "input.jsonl")
        os.makedirs(os.path.dirname(local), exist_ok=True)
        with open(local, "w") as f:
            for _, r in todo.iterrows():
                f.write(json.dumps({"request": vertex_request(client, a.model, r["text"])}) + "\n")
        prefix = f"{a.bucket.rstrip('/')}/beige_book/batch/{name}"
        gcloud_storage("cp", local, f"{prefix}/input.jsonl")
        job = client.batches.create(model=a.model, src=f"{prefix}/input.jsonl",
                                    config={"display_name": name, "dest": f"{prefix}/output"})
        jobs.append({"name": job.name, "backend": "vertex", "keys": todo["key"].tolist(), "model": a.model,
                     "prompt_version": PROMPT_VERSION, "project": a.project, "location": a.location})
        print(f"submitted {len(todo)} requests as {job.name}")
    else:
        for i in range(0, len(todo), a.chunk):
            part = todo.iloc[i:i + a.chunk]
            reqs = [{"contents": [{"role": "user", "parts": [{"text": user_message(r["text"])}]}],
                     "config": gen_config(), "metadata": {"key": k}} for k, r in part.iterrows()]
            job = client.batches.create(model=a.model, src=reqs,
                                        config={"display_name": f"beige-book-{a.run}-{PROMPT_VERSION}-{i // a.chunk}"})
            jobs.append({"name": job.name, "backend": "aistudio", "keys": part["key"].tolist(), "model": a.model,
                         "prompt_version": PROMPT_VERSION})
            print(f"submitted {len(reqs)} requests as {job.name}")
    with open(jobs_path, "w") as f:
        json.dump(jobs, f, indent=1)
    print("Run batch-collect to wait for the jobs and save results (Google targets 24 h, usually faster).")


def vertex_results(job, out_dir):
    local = os.path.join(out_dir, "batch_io", job.display_name, "output")
    os.makedirs(local, exist_ok=True)
    gcloud_storage("cp", "-r", job.dest.gcs_uri.rstrip("/") + "/*", local)
    for root, _, files in os.walk(local):
        for fn in sorted(files):
            if not fn.endswith(".jsonl"):
                continue
            for line in open(os.path.join(root, fn)):
                row = json.loads(line)
                text = row["request"]["contents"][0]["parts"][0]["text"]
                yield text, (row.get("response") or None), row.get("status") or ""


def cmd_batch_collect(a, d):
    from google.genai import types
    jobs = json.load(open(os.path.join(a.out, f"batch_{a.run}.json")))
    done_states = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED", "JOB_STATE_FAILED",
                   "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
    by_message = {user_message(t): k for k, t in d["text"].items()}
    ok = bad = 0
    for jb in jobs:
        if jb["prompt_version"] != PROMPT_VERSION:
            sys.exit(f"{jb['name']}: the prompt changed since submission, results would be mislabelled")
        backend = jb.get("backend", "aistudio")
        a.backend = backend
        if backend == "vertex":
            a.project, a.location = jb["project"], jb["location"]
        client = make_client(a)
        while True:
            job = client.batches.get(name=jb["name"])
            if job.state.name in done_states:
                break
            print(f"{jb['name']}: {job.state.name}, waiting 60 s"); time.sleep(60)
        if job.state.name not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
            print(f"{jb['name']}: {job.state.name} {job.error or ''}, resubmit with batch-submit")
            bad += len(jb["keys"]); continue
        if backend == "vertex":
            items = []
            for text, resp, status in vertex_results(job, a.out):
                key = by_message.get(text)
                if key is None:
                    print("output line matches no report, skipped"); bad += 1; continue
                items.append((key, types.GenerateContentResponse.model_validate(resp) if resp else None, status))
        else:
            items = [((it.metadata or {}).get("key") or jb["keys"][i], it.response, it.error)
                     for i, it in enumerate(job.dest.inlined_responses or [])]
        for key, resp, err in items:
            if err or resp is None:
                print(f"{key}: error {err}"); bad += 1; continue
            scores, problem = parse_response(resp)
            if problem:
                print(f"{key}: {problem}"); bad += 1; continue
            save_result(a.out, a.run, key, jb["model"], scores, usage_dict(resp), backend)
            ok += 1
    print(f"saved {ok}, not saved {bad}. Re-run batch-submit to retry the missing ones.")


def cmd_assemble(a, d):
    rows = []
    for f in sorted(os.listdir(raw_dir(a.out, a.run))):
        if not f.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(raw_dir(a.out, a.run), f)))
        if rec["prompt_version"] != PROMPT_VERSION:
            continue
        r = d.loc[rec["key"]]
        row = {"issue": r["issue"], "release_date": r["release_date"], "district_num": int(r["district_num"]),
               "district_code": r["district_code"], "model": rec["model"], "backend": rec.get("backend", "aistudio"),
               "prompt_version": rec["prompt_version"]}
        for t in TOPICS:
            s = rec["scores"][t]
            row[t] = float(s["score"]) if s["discussed"] else float("nan")
            row[f"{t}_evidence"] = s["evidence"]
            row[f"{t}_quote_ok"] = quote_ok(s["evidence"], r["text"]) if s["discussed"] else None
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["release_date", "district_num"])
    if out["model"].nunique() > 1:
        print(f"WARNING: more than one model in this run: {out['model'].unique().tolist()}")
    path = os.path.join(a.out, f"scores_{a.run}.parquet")
    out.to_parquet(path, index=False)
    q = [v for t in TOPICS for v in out[f"{t}_quote_ok"] if v is not None]
    print(f"{len(out)} of {len(d)} reports -> {path} | quotes found: {sum(q) / max(len(q), 1):.1%} | "
          f"not discussed: " + ", ".join(f"{t} {out[t].isna().mean():.1%}" for t in TOPICS))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["dry-run", "pilot", "online", "batch-submit", "batch-collect", "assemble"])
    ap.add_argument("--reports", default="data/beige_book/beige_book_reports.parquet")
    ap.add_argument("--out", default="data/beige_book")
    ap.add_argument("--run", default="main", help="name of this scoring run, e.g. main or rerun1 (stability)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--backend", choices=["vertex", "aistudio"], default="vertex")
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"), help="vertex: Google Cloud project id")
    ap.add_argument("--location", default="global", help="vertex: region or global")
    ap.add_argument("--bucket", default=os.environ.get("BB_BUCKET"), help="vertex batch: gs://bucket for input/output")
    ap.add_argument("--n", type=int, default=20, help="pilot sample size")
    ap.add_argument("--sleep", type=float, default=0.0, help="pilot: seconds between requests (free tier: try 5)")
    ap.add_argument("--chunk", type=int, default=800, help="aistudio batch-submit: reports per inline job (keeps < 20 MB)")
    ap.add_argument("--limit", type=int, default=0, help="batch-submit at most this many reports (0 = all)")
    ap.add_argument("--keys", default="", help="batch-submit only the report keys listed in this file, one per line")
    ap.add_argument("--max-online", type=int, default=36, help="online: refuse if more reports than this are new")
    a = ap.parse_args()
    d = load_reports(a.reports)
    {"dry-run": cmd_dry_run, "pilot": cmd_pilot, "online": cmd_online, "batch-submit": cmd_batch_submit,
     "batch-collect": cmd_batch_collect, "assemble": cmd_assemble}[a.command](a, d)


if __name__ == "__main__":
    main()
