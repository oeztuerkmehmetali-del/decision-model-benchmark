"""Case-folder layout for 1_screening. Maps internal relative paths to the case-folder layout
and puts ../shared (jevlib.py) on sys.path."""
import gzip, json, os, sys

CASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CASE, "..", "shared"))
sys.path.insert(0, os.path.join(CASE, "code"))

_MAP = [
    ("data/processed/questions.json", "input/questions.json"),
    ("data/processed/", "input/"),
    ("data/raw/synergy/", "input/synergy/"),
    ("runs/jev/", "jev/"),
    ("runs/d3u/", "d3u/"),
    ("runs/asreview/", "baseline/"),
    ("results/jev/", "jev/"),
    ("results/", "compare/"),
]


def P(rel):
    rel = rel.replace(os.sep, "/")
    for a, b in _MAP:
        if rel.startswith(a):
            return os.path.join(CASE, b + rel[len(a):])
    raise KeyError(f"no layout rule for {rel}")


def load_questions():
    """questions.json (review -> {criteria, clauses, records}) reassembled from per-review slices."""
    full = P("data/processed/questions.json")
    if os.path.exists(full):
        return json.load(open(full))
    out = {}
    for rev in json.load(open(P("data/processed/reviews_union.json"))):
        with gzip.open(os.path.join(CASE, "input", "questions", rev + ".json.gz"), "rt", encoding="utf-8") as f:
            out.update(json.load(f))
    return out
