"""Compare pyminisearch with MiniSearch, the JavaScript library it ports.

These tests run ``tests/js/compat.mjs`` with Node.js. They are skipped when
Node.js or the npm package are missing; install them with::

    cd tests/js && npm install

Set ``PYMINISEARCH_REQUIRE_JS=1`` to make a missing setup an error (CI does).
"""

import json
import math
import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from pyminisearch import WILDCARD, MiniSearch

JS_DIR = Path(__file__).parent / "js"
NODE = shutil.which("node")
HAVE_JS = NODE is not None and (JS_DIR / "node_modules" / "minisearch").is_dir()

if not HAVE_JS:
    if os.environ.get("PYMINISEARCH_REQUIRE_JS"):
        raise RuntimeError("Node.js and tests/js/node_modules/minisearch are required")
    pytestmark = pytest.mark.skip(reason="Node.js or the minisearch npm package is not installed")


def run_js(scenario):
    proc = subprocess.run(
        [NODE, str(JS_DIR / "compat.mjs")],
        input=json.dumps(scenario),
        capture_output=True,
        text=True,
        cwd=JS_DIR,
        check=True,
    )
    return json.loads(proc.stdout)


# -- a reproducible corpus with some awkward text -----------------------------------------

WORDS = (
    "search engine index query fuzzy prefix term document field score rank boost "
    "python javascript rust browser server static site docs guide tutorial api "
    "summer summit sum sun sunny zen zenith art artist archery motorcycle maintenance "
    "café naïve résumé über straße 東京 اردو don't e-mail co-op 2024 v1.2 C++ #tag"
).split()


def make_documents(count, seed=7):
    rng = random.Random(seed)
    docs = []
    for i in range(count):
        title = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 5))).title()
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, 30)))
        if rng.random() < 0.3:
            text += rng.choice([".", "!", "...", " — end", ", (note)"])
        doc = {"id": f"doc-{i}" if i % 3 else i, "title": title, "text": text, "rank": rng.randint(1, 5)}
        if rng.random() < 0.15:
            del doc["title"]  # a missing field
        if rng.random() < 0.1:
            doc["text"] = ""
        docs.append(doc)
    return docs


OPTIONS = {"fields": ["title", "text"], "store_fields": ["title", "rank"]}

QUERIES = [
    ("zen art", {}),
    ("SEARCH engine", {}),
    ("sum", {"prefix": True}),
    ("sum", {"fuzzy": 1}),
    ("sum", {"prefix": True, "fuzzy": 1}),
    ("serch engin", {"fuzzy": 0.2}),
    ("motorcycle archery", {"combine_with": "AND"}),
    ("python", {"combine_with": "and_not"}),
    ("python rust", {"combine_with": "and_not"}),
    ("docs guide", {"fields": ["title"]}),
    ("docs guide", {"boost": {"title": 3}}),
    ("art", {"prefix": True, "weights": {"prefix": 0.9, "fuzzy": 0.1}}),
    ("index", {"bm25": {"k": 1.5, "b": 0.5, "d": 0.2}}),
    ("tutorial api", {"prefix": "last"}),
    ("café über", {}),
    ("東京", {}),
    ("don't e-mail", {}),
    ("zen", {"boost_document_field": "rank"}),
    ("art", {"filter_eq": ["rank", 3]}),
    ("zenith artist", {"fuzzy": 2, "max_fuzzy": 1}),
    ({"combine_with": "and", "queries": ["python", {"queries": ["rust", "javascript"], "prefix": True}]}, {}),
    ({"combine_with": "and_not", "queries": ["*WILDCARD*", "python"]}, {}),
    ("*WILDCARD*", {}),
    ("*WILDCARD*", {"boost_document_field": "rank"}),
]

SUGGESTIONS = [("zen ar", {}), ("sea", {}), ("serch eng", {"fuzzy": 0.2}), ("python ja", {"combine_with": "or"})]


def to_python_query(query):
    if query == "*WILDCARD*":
        return WILDCARD
    if isinstance(query, dict):
        return {**query, "queries": [to_python_query(q) for q in query["queries"]]}
    return query


def to_python_options(options):
    out = dict(options)
    if out.get("prefix") == "last":
        out["prefix"] = lambda term, i, terms: i == len(terms) - 1
    if "boost_document_field" in out:
        name = out.pop("boost_document_field")
        out["boost_document"] = lambda id_, term, stored: stored[name] if stored else 1
    if "filter_eq" in out:
        name, value = out.pop("filter_eq")
        out["filter"] = lambda result: result.get(name) == value
    return out


def python_results(ms):
    return [ms.search(to_python_query(q), **to_python_options(o)) for q, o in QUERIES]


def python_suggestions(ms):
    return [ms.auto_suggest(q, **to_python_options(o)) for q, o in SUGGESTIONS]


def scenario(**extra):
    return {
        "options": OPTIONS,
        "queries": [{"query": q, "options": o} for q, o in QUERIES],
        "suggestions": [{"query": q, "options": o} for q, o in SUGGESTIONS],
        **extra,
    }


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def assert_same_results(py_lists, js_lists):
    assert len(py_lists) == len(js_lists)
    for n, (py, js) in enumerate(zip(py_lists, js_lists)):
        label = QUERIES[n] if n < len(QUERIES) else n
        assert [r["id"] for r in py] == [r["id"] for r in js] or _same_up_to_ties(py, js), label
        js_by_id = {r["id"]: r for r in js}
        for r in py:
            other = js_by_id[r["id"]]
            assert close(r["score"], other["score"]), (label, r["id"], r["score"], other["score"])
            assert sorted(r["terms"]) == sorted(other["terms"]), label
            assert r["query_terms"] == other["query_terms"], label
            assert r["match"] == other["match"], label


def _same_up_to_ties(py, js):
    """Results with equal scores may come in a different order; everything else must match."""
    if len(py) != len(js):
        return False
    for a, b in zip(py, js):
        if not close(a["score"], b["score"]):
            return False
    return {r["id"] for r in py} == {r["id"] for r in js}


def assert_same_suggestions(py, js):
    for n, (a, b) in enumerate(zip(py, js)):
        assert [s["suggestion"] for s in a] == [s["suggestion"] for s in b] or _same_up_to_ties(
            [{"id": s["suggestion"], "score": s["score"]} for s in a],
            [{"id": s["suggestion"], "score": s["score"]} for s in b],
        ), SUGGESTIONS[n]
        js_by = {s["suggestion"]: s for s in b}
        for s in a:
            assert close(s["score"], js_by[s["suggestion"]]["score"]), SUGGESTIONS[n]


def normalized_index(index_json):
    data = json.loads(index_json)
    data["index"] = sorted(data["index"], key=lambda entry: entry[0])
    return json.loads(json.dumps(data), parse_float=lambda s: round(float(s), 9))


# -- tests -------------------------------------------------------------------------------------


def test_default_tokenizer_matches():
    samples = [
        "Hello, world! It's a\u00a0test—ok.\nnew [x] a\\b ^c $5 +1 =2 <3 |4 ~5 `6",
        "«quoted» ‘single’ “double” ¿qué? ¡sí! 東京、大阪。 اردو، جملہ۔ ...",
        "tabs\tand\u2003em\u2028line\u2029para_underscore-hyphen@at#hash%pct&amp*star",
        "",
        "...",
    ]
    js = run_js({"options": OPTIONS, "tokenize": samples})["tokens"]
    py = [MiniSearch.get_default("tokenize")(s) for s in samples]
    assert py == js


def test_same_documents_give_the_same_index_and_results():
    docs = make_documents(200)
    py = MiniSearch(**OPTIONS)
    py.add_all(docs)
    js = run_js(scenario(operations=[{"op": "add_all", "documents": docs}]))
    assert py.document_count == js["document_count"]
    assert py.term_count == js["term_count"]
    assert normalized_index(py.to_json()) == normalized_index(js["index_json"])
    assert_same_results(python_results(py), js["results"])
    assert_same_suggestions(python_suggestions(py), js["suggestions"])


def test_index_built_in_python_loads_in_javascript():
    docs = make_documents(150, seed=11)
    built = MiniSearch(**OPTIONS)
    built.add_all(docs)
    saved = built.to_json()
    js = run_js(scenario(index_json=saved))
    py = MiniSearch.load_json(saved, **OPTIONS)
    assert js["document_count"] == py.document_count == built.document_count
    assert js["term_count"] == py.term_count
    assert_same_results(python_results(py), js["results"])
    assert_same_suggestions(python_suggestions(py), js["suggestions"])
    # Loading changes no score: compare with the index that was built directly.
    assert_same_results(python_results(built), js["results"])


def test_index_built_in_javascript_loads_in_python():
    docs = make_documents(150, seed=23)
    saved = run_js({"options": OPTIONS, "operations": [{"op": "add_all", "documents": docs}]})["index_json"]
    js = run_js(scenario(index_json=saved))
    py = MiniSearch.load_json(saved, **OPTIONS)
    assert py.document_count == js["document_count"]
    assert py.term_count == js["term_count"]
    assert_same_results(python_results(py), js["results"])
    assert_same_suggestions(python_suggestions(py), js["suggestions"])
    assert normalized_index(py.to_json()) == normalized_index(saved)


def test_remove_discard_replace_and_vacuum_match():
    docs = make_documents(120, seed=5)
    replacement = dict(docs[10], text="brand new zen text about summer archery")
    operations = [
        {"op": "add_all", "documents": docs},
        {"op": "remove", "document": docs[0]},
        {"op": "remove", "document": docs[1]},
        {"op": "discard", "id": docs[2]["id"]},
        {"op": "discard", "id": docs[3]["id"]},
        {"op": "replace", "document": replacement},
    ]
    py = MiniSearch(**OPTIONS, auto_vacuum=False)
    py.add_all(docs)
    py.remove(docs[0])
    py.remove(docs[1])
    py.discard(docs[2]["id"])
    py.discard(docs[3]["id"])
    py.replace(replacement)

    js = run_js(scenario(operations=operations))
    assert py.document_count == js["document_count"]
    assert_same_results(python_results(py), js["results"])

    py.vacuum()
    js = run_js(scenario(operations=operations + [{"op": "vacuum"}]))
    assert py.term_count == js["term_count"]
    assert normalized_index(py.to_json()) == normalized_index(js["index_json"])
    assert_same_results(python_results(py), js["results"])
