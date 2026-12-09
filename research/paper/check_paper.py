"""Pre-compile checks for the paper: cite keys, labels, environments, draft markers.
Run from anywhere: python3 research/paper/check_paper.py   (exit 1 on any error)."""
import re, sys
from pathlib import Path

ROOT = Path(__file__).parent
tex = {p: re.sub(r"(?<!\\)%.*", "", p.read_text()) for p in [ROOT / "main.tex", *sorted((ROOT / "sections").glob("*.tex"))]}
bib = set(re.findall(r"^@\w+\{([^,\s]+),", (ROOT / "refs.bib").read_text(), re.M))
errors = []

cited = {k.strip() for t in tex.values() for g in re.findall(r"\\cite\{([^}]*)\}", t) for k in g.split(",")}
errors += [f"cite key not in refs.bib: {k}" for k in sorted(cited - bib)]

labels = [l for t in tex.values() for l in re.findall(r"\\label\{([^}]*)\}", t)]
errors += [f"duplicate label: {l}" for l in sorted({l for l in labels if labels.count(l) > 1})]
refs = {r for t in tex.values() for r in re.findall(r"\\(?:ref|eqref)\{([^}]*)\}", t)}
errors += [f"ref without label: {r}" for r in sorted(refs - set(labels))]

for p, t in tex.items():
    stack = []
    for kind, env in re.findall(r"\\(begin|end)\{([^}]*)\}", t):
        if kind == "begin":
            stack.append(env)
        elif not stack or stack.pop() != env:
            errors.append(f"{p.name}: \\end{{{env}}} does not match")
    errors += [f"{p.name}: \\begin{{{e}}} never closed" for e in stack]
    if t.count("{") != t.count("}"):
        errors.append(f"{p.name}: {t.count('{')} '{{' against {t.count('}')} '}}'")

markers = {p.name: (t.count("\\tbd"), t.count("\\todo{")) for p, t in tex.items()}
print(f"{len(cited)} cited keys, {len(bib)} in refs.bib, {len(labels)} labels")
print("draft markers (tbd, todo):", {k: v for k, v in markers.items() if any(v)})
print("\n".join(errors) or "no errors")
sys.exit(1 if errors else 0)
