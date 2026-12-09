#!/usr/bin/env python3
"""Fetch open PDFs for the entries in papers.bib into papers/pdf/.

Sources tried, in order:
  1. arXiv id in the bib        -> https://arxiv.org/pdf/<id>
  2. a direct .pdf URL in bib   -> as given
  3. PMLR / ACL / OpenReview derive a .pdf from the landing page URL
  4. DOI                        -> doi.org redirect, only if it returns a PDF
  5. arXiv title search         -> only when the title matches closely

Nothing is written for an entry that fails; the outcome goes into pdf/MANIFEST.md.
Standard library only (the checks run in a bare python3).
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BIB = os.path.join(HERE, "papers.bib")
OUT = os.path.join(HERE, "pdf")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"
ARXIV_DELAY = 3.0  # arXiv API asks for >= 3 s between calls


def fields(entry):
    def f(name):
        m = re.search(name + r"\s*=\s*\{(.*?)\},\n", entry, re.S)
        if not m:
            return ""
        return re.sub(r"\s+", " ", m.group(1)).strip()
    return {
        "eprint": f("eprint"),
        "doi": f("doi"),
        "url": f("url"),
        "title": f("title"),
        "note": f("note"),
    }


def entries():
    text = open(BIB, encoding="utf-8").read()
    out = []
    for block in re.split(r"\n(?=@)", text):
        m = re.match(r"@\w+\{([^,]+),", block.strip())
        if not m:
            continue
        d = fields(block)
        d["key"] = m.group(1)
        out.append(d)
    return out


def clean_title(t):
    t = re.sub(r"[{}]", "", t)
    t = re.sub(r"\$[^$]*\$", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def slug(s, n=60):
    s = clean_title(s).lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s[:n].rstrip("-")


def get(url, timeout=30, accept="application/pdf"):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.geturl(), r.headers.get("Content-Type", "")


def save(key, title, blob, source):
    if not blob.startswith(b"%PDF") or len(blob) < 20_000:
        return None
    name = f"{key}__{slug(title)}.pdf"
    path = os.path.join(OUT, name)
    with open(path, "wb") as fh:
        fh.write(blob)
    return {"file": name, "source": source, "bytes": len(blob)}


def arxiv_title_search(title):
    q = urllib.parse.quote(f'ti:"{clean_title(title)[:200]}"')
    url = f"https://export.arxiv.org/api/query?search_query={q}&max_results=5"
    try:
        blob, _, _ = get(url, accept="application/atom+xml")
    except Exception:
        return None, None
    xml = blob.decode("utf-8", "replace")
    cands = re.findall(r"<entry>(.*?)</entry>", xml, re.S)
    wanted = set(re.findall(r"[a-z0-9]+", clean_title(title).lower()))
    best = None
    for c in cands:
        t = re.search(r"<title>(.*?)</title>", c, re.S)
        i = re.search(r"<id>(.*?)</id>", c, re.S)
        if not (t and i):
            continue
        ct = re.sub(r"\s+", " ", t.group(1)).strip()
        got = set(re.findall(r"[a-z0-9]+", ct.lower()))
        if not got:
            continue
        jac = len(wanted & got) / len(wanted | got)
        aid = i.group(1).rstrip("/").split("/abs/")[-1]
        if jac >= 0.75 and (best is None or jac > best[0]):
            best = (jac, ct, aid)
    if best:
        return best[2], best[1]
    return None, None


def candidates(e):
    """Yield (label, url) pairs to try for this entry."""
    t = clean_title(e["title"])
    ep = e["eprint"]
    if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", ep):
        yield "arxiv:" + ep, f"https://arxiv.org/pdf/{ep}"
    u = e["url"]
    if u:
        if "github.com" not in u:
            if u.endswith(".pdf"):
                yield "url", u
            elif "aclanthology.org" in u:
                yield "url", u + ".pdf"
            elif "proceedings.mlr.press" in u and u.endswith(".html"):
                stem = u[:-5]
                base = stem.rsplit("/", 1)[-1]
                yield "pmlr", f"{stem}/{base}.pdf"
            elif "nature.com/articles/" in u:
                yield "nature", u + ".pdf"
            elif "proceedings.iclr.cc" in u:
                yield "iclr", u
            elif "pmc.ncbi.nlm.nih.gov" in u:
                yield "pmc", u.rstrip("/") + "/pdf/"
    d = e["doi"]
    if d and not d.startswith("http") and not re.fullmatch(r"\d{4}\.\d{4,5}", d):
        yield "doi", f"https://doi.org/{d}"


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, done = [], 0
    ents = entries()
    for n, e in enumerate(ents, 1):
        title = clean_title(e["title"])
        got = None
        have = [f for f in os.listdir(OUT) if f.startswith(e["key"] + "__")]
        if have:
            print(f"[{n}/{len(ents)}] HAVE {have[0]}", flush=True)
            rows.append({"key": e["key"], "title": title, "eprint": e["eprint"],
                         "doi": e["doi"], "url": e["url"], "note": e["note"],
                         "file": have[0], "source": "cached",
                         "bytes": os.path.getsize(os.path.join(OUT, have[0]))})
            done += 1
            continue
        for label, url in candidates(e):
            try:
                blob, final, ctype = get(url)
            except urllib.error.HTTPError as ex:
                print(f"[{n}/{len(ents)}] {e['key']}: {label} HTTP {ex.code}", flush=True)
                continue
            except Exception as ex:
                print(f"[{n}/{len(ents)}] {e['key']}: {label} {type(ex).__name__}", flush=True)
                continue
            got = save(e["key"], title, blob, final)
            if got:
                break
        if not got and "github.com" not in e["url"]:
            aid, atitle = arxiv_title_search(title)
            time.sleep(ARXIV_DELAY)
            if aid:
                try:
                    blob, final, _ = get(f"https://arxiv.org/pdf/{aid}")
                    got = save(e["key"], title, blob, final)
                    if got:
                        got["title_match"] = atitle
                except Exception as ex:
                    print(f"[{n}/{len(ents)}] {e['key']}: arxiv-title {type(ex).__name__}", flush=True)
        if got:
            done += 1
            print(f"[{n}/{len(ents)}] OK   {got['file']} ({got['bytes']//1024} KB)", flush=True)
        else:
            print(f"[{n}/{len(ents)}] MISS {e['key']} :: {title[:70]}", flush=True)
        rows.append({
            "key": e["key"], "title": title, "eprint": e["eprint"], "doi": e["doi"],
            "url": e["url"], "note": e["note"], "file": (got or {}).get("file", ""),
            "source": (got or {}).get("source", ""), "bytes": (got or {}).get("bytes", 0),
        })
    with open(os.path.join(OUT, "manifest.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    print(f"\nfetched {done}/{len(ents)}")


if __name__ == "__main__":
    sys.exit(main())
