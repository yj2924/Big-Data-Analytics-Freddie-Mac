import argparse
import concurrent.futures as cf
import datetime as dt
import html
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

import pandas as pd

BASE = "https://www.minneapolisfed.org/beige-book-reports/{y}/{y}-{m:02d}-{code}"
UA = "Mozilla/5.0 (compatible; EECS6893-course-project Beige Book research scraper)"

DISTRICTS = [
    (1, "bo", "Boston"), (2, "ny", "New York"), (3, "ph", "Philadelphia"), (4, "cl", "Cleveland"),
    (5, "ri", "Richmond"), (6, "at", "Atlanta"), (7, "ch", "Chicago"), (8, "sl", "St. Louis"),
    (9, "mi", "Minneapolis"), (10, "kc", "Kansas City"), (11, "da", "Dallas"), (12, "sf", "San Francisco"),
    (0, "su", "National Summary"),
]

COLUMNS = {
    "issue": "issue month as on the archive, 'YYYY-MM'",
    "release_date": "date the issue was published (from the report's first line); use this for the as-of join",
    "district_num": "Fed district 1..12 (0 = national summary)",
    "district_code": "archive code (bo, ny, ..., su)",
    "district": "district name",
    "url": "source page",
    "text": "plain text of the report, paragraphs separated by blank lines",
    "sections": "JSON list of {heading, text}; heading '' = text before the first heading",
    "n_words": "word count of text",
}

_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE_RE = re.compile(rf"({_MONTHS})\s+(\d{{1,2}})\s*,?\s*(\d{{4}})")


class Fetcher:

    def __init__(self, delay: float):
        self.delay = delay
        self.lock = threading.Lock()
        self.next_ok = 0.0

    def _wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_ok)
            self.next_ok = t + self.delay
        time.sleep(max(0.0, t - now))

    def get(self, url: str, tries: int = 4):
        for attempt in range(tries):
            self._wait()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.read().decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if attempt == tries - 1:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == tries - 1:
                    raise
            time.sleep(2 ** attempt * 2)


def report_fields(page: str) -> dict:
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', page, re.S)
    if not m:
        raise ValueError("no __NEXT_DATA__ on page")
    fields = json.loads(m.group(1))["props"]["pageProps"]["layoutData"]["sitecore"]["route"]["fields"]
    return {k: (v.get("value") if isinstance(v, dict) else v) for k, v in fields.items()
            if k in ("Report", "Title", "District", "ReportMonth", "ReportYear")}


_BOLD = re.compile(r"<(b|strong)\b[^>]*>(.*?)</\1>", re.S | re.I)


def _strip(s: str) -> str:
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def html_to_paragraphs(report_html: str):
    h = re.sub(r"(?is)<(script|style)\b.*?</\1>", "", report_html)
    h = re.sub(r"\s+", " ", h)
    def mark(m):
        inner = _strip(m.group(2))
        if 0 < len(inner) <= 80 and not inner.endswith("."):
            return f"\n\n@@H@@{inner}\n\n"
        return m.group(0)
    h = _BOLD.sub(mark, h)
    h = re.sub(r"(?i)</?p\b[^>]*>|</?div\b[^>]*>|(<br\s*/?>\s*){2,}|</?h\d\b[^>]*>|</?li\b[^>]*>", "\n\n", h)
    out = []
    for block in re.split(r"\n\s*\n", h):
        if block.strip().startswith("@@H@@"):
            out.append((True, block.strip()[5:].strip()))
            continue
        t = _strip(block)
        if t:
            out.append((False, t))
    return out


def parse_report(report_html: str):
    paras = html_to_paragraphs(report_html)
    release = None
    for _, t in paras[:3]:
        m = DATE_RE.search(t)
        if m and len(t) < 40:
            release = dt.datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%B %d %Y").date()
            paras = [p for p in paras if p[1] != t]
            break
    sections, cur = [], {"heading": "", "text": []}
    for is_h, t in paras:
        if is_h:
            if cur["text"] or cur["heading"]:
                sections.append(cur)
            cur = {"heading": t, "text": []}
        else:
            cur["text"].append(t)
    sections.append(cur)
    sections = [{"heading": s["heading"], "text": "\n\n".join(s["text"])} for s in sections if s["text"]]
    text = "\n\n".join((f"{s['heading']}\n" if s["heading"] else "") + s["text"] for s in sections)
    return release, text, sections


def find_issues(fetcher, years, out_dir, workers):
    cache_path = os.path.join(out_dir, "issues.csv")
    cached = pd.read_csv(cache_path, dtype=str) if os.path.exists(cache_path) else pd.DataFrame(columns=["issue"])
    known = set(cached["issue"])
    this_year = dt.date.today().year
    probed_years = {int(i[:4]) for i in known}
    todo = [(y, m) for y in years for m in range(1, 13)
            if y not in probed_years or y == this_year]
    found = {i for i in known if int(i[:4]) in years}

    raw_dir = os.path.join(out_dir, "raw")

    def probe(ym):
        y, m = ym
        if y == this_year and m > dt.date.today().month:
            return None
        path, _ = fetch_page(fetcher, raw_dir, f"{y}-{m:02d}", "bo", fallback=False)
        return f"{y}-{m:02d}" if path else None

    with cf.ThreadPoolExecutor(workers) as ex:
        for r in ex.map(probe, todo):
            if r:
                found.add(r)
    allk = sorted(known | found)
    pd.DataFrame({"issue": allk}).to_csv(cache_path, index=False)
    return sorted(i for i in found if int(i[:4]) in years)


BOARD = "https://www.federalreserve.gov/monetarypolicy/beigebook/beigebook{y}{m:02d}.htm"


def board_fallback(fetcher, y, m, code):
    url = BOARD.format(y=y, m=m)
    page = fetcher.get(url)
    if page is None:
        return None
    name = dict((c, n) for _, c, n in DISTRICTS)[code]
    div = "div_summary" if code == "su" else "div_" + name.lower().replace(".", "").replace(" ", "_")
    mm = re.search(rf'<div id="{div}"[^>]*>(.*?)(?=<div id="div_|$)', page, re.S)
    if not mm:
        return None
    body = re.sub(r"(?is)<h2\b.*?</h2>|<img\b[^>]*>|<a\b[^>]*>\s*Return to top\s*</a>", "", mm.group(1))
    d = re.search(r"<h1[^>]*>\s*Beige Book\s*-\s*([^<]+)", page)
    return {"url": url, "Report": f"<p><b>{d.group(1).strip() if d else ''}</b></p>{body}",
            "District": name, "source": "federalreserve.gov (fallback)"}


def fetch_page(fetcher, raw_dir, issue, code, fallback=True):
    path = os.path.join(raw_dir, f"{issue}-{code}.json")
    if os.path.exists(path):
        if not fallback or (json.load(open(path)).get("Report") or "").strip():
            return path, "cached"
    y, m = int(issue[:4]), int(issue[5:])
    url = BASE.format(y=y, m=m, code=code)
    page = fetcher.get(url)
    fields = report_fields(page) if page is not None else {}
    if not (fields.get("Report") or "").strip() and fallback:
        fields = board_fallback(fetcher, y, m, code) or fields
        if fields.get("source"):
            url = fields.pop("url")
    if page is None and not fields:
        return None, "404"
    rec = {"url": url, "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **fields}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)
    return path, "downloaded"


def fix_duplicates(fetcher, raw_dir, df) -> int:
    dist = df[df["district_num"] > 0]
    dup = dist[dist.duplicated(["issue", "text"], keep=False)]
    fixed = 0
    for _, r in dup.iterrows():
        y, m = int(r["issue"][:4]), int(r["issue"][5:])
        fields = board_fallback(fetcher, y, m, r["district_code"])
        if not fields:
            print(f"  {r['issue']}-{r['district_code']}: same text as another district, no Board page to check")
            continue
        _, text, _ = parse_report(fields["Report"])
        if text and text != r["text"]:
            url = fields.pop("url")
            rec = {"url": url, "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   **fields, "replaced": f"archive page duplicated another district ({r['url']})"}
            with open(os.path.join(raw_dir, f"{r['issue']}-{r['district_code']}.json"), "w") as f:
                json.dump(rec, f)
            print(f"  {r['issue']}-{r['district_code']}: archive page held another district's text, used {url}")
            fixed += 1
    return fixed


def build_table(raw_dir, issues):
    rows, problems = [], []
    by_num = {c: (n, name) for n, c, name in DISTRICTS}
    for issue in issues:
        for n, code, name in DISTRICTS:
            path = os.path.join(raw_dir, f"{issue}-{code}.json")
            if not os.path.exists(path):
                problems.append((issue, code, "missing page"))
                continue
            rec = json.load(open(path))
            release, text, sections = parse_report(rec.get("Report") or "")
            if release is None:
                problems.append((issue, code, "no release date in text"))
            if len(text.split()) < 100:
                problems.append((issue, code, f"short text ({len(text.split())} words)"))
            if len(text.split()) == 0:
                continue
            rows.append({"issue": issue, "release_date": release, "district_num": n, "district_code": code,
                         "district": by_num[code][1], "url": rec["url"], "text": text,
                         "sections": json.dumps(sections), "n_words": len(text.split())})
    df = pd.DataFrame(rows)
    mode = df.dropna(subset=["release_date"]).groupby("issue")["release_date"].agg(lambda s: s.mode().iloc[0])
    miss = df["release_date"].isna()
    df.loc[miss, "release_date"] = df.loc[miss, "issue"].map(mode)
    odd = df[df["release_date"] != df["issue"].map(mode)]
    for _, r in odd.iterrows():
        problems.append((r["issue"], r["district_code"], f"release_date {r['release_date']} != issue's {mode.get(r['issue'])}"))
    df["release_date"] = pd.to_datetime(df["release_date"])
    return df, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start-year", type=int, default=1998)
    ap.add_argument("--end-year", type=int, default=dt.date.today().year)
    ap.add_argument("--out", default="data/beige_book")
    ap.add_argument("--results", default="results/beige_book")
    ap.add_argument("--delay", type=float, default=0.25, help="seconds between requests (shared by all threads)")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()

    raw_dir = os.path.join(a.out, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(a.results, exist_ok=True)
    fetcher = Fetcher(a.delay)
    years = list(range(a.start_year, a.end_year + 1))

    issues = find_issues(fetcher, years, a.out, a.workers)
    print(f"{len(issues)} issues found for {a.start_year}-{a.end_year}")

    jobs = [(i, c) for i in issues for _, c, _ in DISTRICTS]
    counts = {"cached": 0, "downloaded": 0, "404": 0}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch_page, fetcher, raw_dir, i, c): (i, c) for i, c in jobs}
        for k, f in enumerate(cf.as_completed(futs), 1):
            _, status = f.result()
            counts[status] += 1
            if k % 200 == 0 or k == len(jobs):
                print(f"  pages {k}/{len(jobs)}  {counts}", flush=True)

    all_issues = sorted(pd.read_csv(os.path.join(a.out, "issues.csv"), dtype=str)["issue"])
    df, problems = build_table(raw_dir, all_issues)
    if fix_duplicates(fetcher, raw_dir, df):
        df, problems = build_table(raw_dir, all_issues)
    df = df.sort_values(["release_date", "district_num"]).reset_index(drop=True)
    out_path = os.path.join(a.out, "beige_book_reports.parquet")
    df.to_parquet(out_path, index=False)

    dist = df[df["district_num"] > 0]
    cov = (dist.groupby(dist["release_date"].dt.year)
               .agg(issues=("issue", "nunique"), district_reports=("text", "size"), words=("n_words", "sum"))
               .rename_axis("year").reset_index())
    cov.to_csv(os.path.join(a.results, "coverage_by_year.csv"), index=False)
    vol = {
        "source": "https://www.minneapolisfed.org/beige-book-reports/",
        "years": f"{all_issues[0][:4]}-{all_issues[-1][:4]}",
        "issues": int(df["issue"].nunique()),
        "district_reports": int(len(dist)),
        "national_summaries": int((df["district_num"] == 0).sum()),
        "total_words_district_reports": int(dist["n_words"].sum()),
        "median_words_per_district_report": int(dist["n_words"].median()),
        "parquet_mb": round(os.path.getsize(out_path) / 1e6, 2),
        "raw_json_mb": round(sum(os.path.getsize(os.path.join(raw_dir, f)) for f in os.listdir(raw_dir)) / 1e6, 1),
        "first_release": str(df["release_date"].min().date()),
        "last_release": str(df["release_date"].max().date()),
        "problems": len(problems),
    }
    with open(os.path.join(a.results, "volume.json"), "w") as f:
        json.dump(vol, f, indent=2)
    pd.DataFrame(problems, columns=["issue", "district_code", "problem"]).to_csv(
        os.path.join(a.results, "problems.csv"), index=False)
    print(json.dumps(vol, indent=2))
    if problems:
        print(f"{len(problems)} problems, see {a.results}/problems.csv; first few:", problems[:5])


if __name__ == "__main__":
    main()
