# pyminisearch

[![PyPI](https://img.shields.io/pypi/v/pyminisearch.svg)](https://pypi.org/project/pyminisearch/)
[![Python versions](https://img.shields.io/pypi/pyversions/pyminisearch.svg)](https://pypi.org/project/pyminisearch/)
[![CI](https://github.com/Abdulmoueed6Alvi/pyminisearch/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdulmoueed6Alvi/pyminisearch/actions/workflows/ci.yml)
[![license](https://img.shields.io/pypi/l/pyminisearch.svg)](#license)

Tiny in-memory full-text search for Python, with prefix search, fuzzy matching, boosting and BM25+ ranking.
A faithful port of [MiniSearch](https://github.com/lucaong/minisearch), and its indexes are interchangeable with it:
build an index in Python, search it in the browser.

```python
from pyminisearch import MiniSearch

search = MiniSearch(fields=["title", "text"], store_fields=["title"])
search.add_all([
    {"id": 1, "title": "Moby Dick", "text": "Call me Ishmael. Some years ago..."},
    {"id": 2, "title": "Zen and the Art of Motorcycle Maintenance", "text": "I can see by my watch..."},
    {"id": 3, "title": "Neuromancer", "text": "The sky above the port was the color of television..."},
    {"id": 4, "title": "Zen and the Art of Archery", "text": "At first sight it must seem intolerably degrading..."},
])

search.search("zen art motorcycle")        # [{'id': 2, 'title': 'Zen and the Art of Motorcycle...', 'score': 9.93, ...}, {'id': 4, ...}]
search.search("moto", prefix=True)         # search as you type
search.search("ismael", fuzzy=0.2)         # typos are fine: finds "Ishmael"
search.auto_suggest("zen ar")              # [{'suggestion': 'zen archery art', ...}, {'suggestion': 'zen art', ...}]
```

## Why

MiniSearch is the go-to search library in JavaScript (millions of npm downloads a week). Python has heavyweight
engines (Elasticsearch, Whoosh, Tantivy bindings) and bare scoring helpers (`rank-bm25`), but nothing small that
gives you a ready index with prefix search, fuzzy search, field boosting and auto-suggest in pure Python.

`pyminisearch` fills that gap:

- **Pure Python, no dependencies.** Python 3.9 or newer.
- **Same results as MiniSearch.** The test suite runs every query in MiniSearch (Node.js) too and compares every
  score.
- **Same index format.** `to_json()` writes what MiniSearch's `JSON.stringify(index)` writes, and `load_json()` reads
  it. Build a search index for a static site, a docs site or an Electron app in Python, and load it in the browser
  with `MiniSearch.loadJSON` without indexing again.

## Install

```sh
pip install pyminisearch
```

## Usage

### Indexing

```python
search = MiniSearch(
    fields=["title", "text"],           # fields to index
    store_fields=["title", "category"], # fields returned with each result
    id_field="id",                      # default
)
search.add({"id": 1, "title": "...", "text": "...", "category": "fiction"})
search.add_all(documents)
```

Documents can be dicts or any objects with attributes (dataclasses, Pydantic models). Fields that are missing or
`None` are skipped. Numbers, booleans and lists are turned into text the way JavaScript would, so `1984` is found by
the query `"1984"`.

### Search options

Every option can be passed to `search()`, or set once with `MiniSearch(..., search_options={...})`.

```python
search.search("zen art")                                  # documents with "zen" OR "art", best first
search.search("zen art", combine_with="and")              # both words
search.search("zen", fields=["title"])                    # only in these fields
search.search("zen", boost={"title": 2})                  # a title match counts twice
search.search("moto", prefix=True)                        # "moto" matches "motorcycle"
search.search("ismael", fuzzy=0.2)                        # up to 20% of the word length in typos
search.search("ismael", fuzzy=2)                          # up to 2 edits
search.search("zen", filter=lambda r: r["category"] == "fiction")
search.search("zen", boost_document=lambda id, term, stored: 2 if stored["category"] == "fiction" else 1)
search.search("zen art", prefix=lambda term, i, terms: i == len(terms) - 1)  # only the last word
```

| Option | Default | Meaning |
|---|---|---|
| `fields` | all | Fields to search in |
| `combine_with` | `"or"` | `"or"`, `"and"` or `"and_not"` |
| `prefix` | `False` | `True`, or `fn(term, i, terms)` |
| `fuzzy` | `False` | `True` (= 0.2), a fraction of the term length, a number of edits, or `fn(term, i, terms)` |
| `max_fuzzy` | `6` | Cap for fractional `fuzzy` |
| `boost` | `{}` | Field weights, for example `{"title": 2}` |
| `boost_term` | none | `fn(term, i, terms)` returning a weight for each query term |
| `boost_document` | none | `fn(id, term, stored_fields)` returning a weight; `0` drops the document |
| `weights` | `{"prefix": 0.375, "fuzzy": 0.45}` | How much prefix and fuzzy matches count compared to exact ones |
| `filter` | none | `fn(result)` returning `True` to keep a result |
| `tokenize`, `process_term` | as indexing | Change how the query is split and normalized |
| `bm25` | `{"k": 1.2, "b": 0.7, "d": 0.5}` | BM25+ parameters |

Each result is a dict with `id`, `score`, `terms` (the matched words in the documents), `query_terms` (the query
words that matched), `match` (which fields each word was found in) and the stored fields.

### Combined queries and the wildcard

```python
from pyminisearch import WILDCARD

search.search({
    "combine_with": "and",
    "queries": [
        {"combine_with": "or", "queries": ["zen", "archery"]},
        {"queries": ["motorcycle"], "prefix": True},
    ],
})

search.search(WILDCARD)                                             # every document
search.search({"combine_with": "and_not", "queries": [WILDCARD, "zen"]})  # everything without "zen"
```

### Auto-suggest

```python
search.auto_suggest("zen ar")
# [{'suggestion': 'zen archery art', 'terms': ['zen', 'archery', 'art'], 'score': 7.2},
#  {'suggestion': 'zen art', 'terms': ['zen', 'art'], 'score': 2.4}]
```

By default all words must match and the last one is a prefix. Any search option can be passed, for example
`fuzzy=0.2`.

### Custom text processing

```python
STOP_WORDS = {"and", "or", "the", "of"}

search = MiniSearch(
    fields=["title", "tags"],
    # Split tags on commas and everything else on spaces.
    tokenize=lambda text, field: text.split(",") if field == "tags" else text.split(),
    # Lowercase, drop stop words, add a synonym.
    process_term=lambda term, field=None: (
        None if term.lower() in STOP_WORDS
        else ["lbs", "pounds"] if term.lower() == "lbs"
        else term.lower()
    ),
)
```

`field` is `None` when the query is processed. Functions that take only the text work too. A custom
`extract_field(document, name)` handles nested data, and `stringify_field(value, name)` controls how values become
text.

### Updating the index

```python
search.remove(document)       # needs the document exactly as it was added
search.discard(2)             # by ID only; cleaned up lazily
search.replace(new_version)   # discard + add
search.vacuum()               # clean up after many discards (runs automatically by default)
search.remove_all()

search.has(2); 2 in search    # True / False
len(search)                   # number of documents
search.get_stored_fields(1)   # {'title': 'Moby Dick'}
```

### Saving, loading, and sharing with JavaScript

```python
json_text = search.to_json()
again = MiniSearch.load_json(json_text, fields=["title", "text"], store_fields=["title"])
```

Pass the same options you used to build the index. The JSON is MiniSearch's own format, so in the browser:

```js
import MiniSearch from 'minisearch'
const search = MiniSearch.loadJSON(jsonText, { fields: ['title', 'text'], storeFields: ['title'] })
search.search('zen', { prefix: true, fuzzy: 0.2 })
```

[`examples/static_site`](examples/static_site) builds an index for a set of pages in Python and searches it from a
plain HTML page.

## From MiniSearch to pyminisearch

| MiniSearch (JS) | pyminisearch |
|---|---|
| `new MiniSearch({ fields, storeFields, idField })` | `MiniSearch(fields=..., store_fields=..., id_field=...)` |
| `search(q, { combineWith: 'AND', boostDocument })` | `search(q, combine_with="and", boost_document=...)` |
| `addAll`, `removeAll`, `discardAll`, `autoSuggest` | `add_all`, `remove_all`, `discard_all`, `auto_suggest` |
| `result.queryTerms` | `result["query_terms"]` |
| `MiniSearch.wildcard` | `WILDCARD` |
| `JSON.stringify(ms)` / `MiniSearch.loadJSON` | `to_json()` / `MiniSearch.load_json` |
| `vacuum()` returns a Promise | `vacuum()` runs right away |

The async methods (`addAllAsync`, `loadJSONAsync`) are not needed in Python and are left out.

## How it works

Terms live in a radix tree, the same structure MiniSearch uses, so a prefix search walks one branch and a fuzzy
search computes Levenshtein distances row by row while walking the tree, skipping branches that are already too far
away. Each term points to the documents and fields it appears in, with counts. Scores use BM25+ per field, multiplied
by field, term and document boosts, and by a weight that shrinks as a prefix or fuzzy match gets further from the
query. The default tokenizer splits on spaces and all Unicode punctuation, exactly like MiniSearch's
`/[\n\r\p{Z}\p{P}]+/u`.

## Limitations

- The index lives in memory. It suits up to a few hundred thousand short documents, not a database.
- Fuzzy distances count Unicode code points, while JavaScript counts UTF-16 units. They differ only for characters
  outside the Basic Multilingual Plane, such as emoji.
- Stored fields and IDs must be JSON values for `to_json()`.

## Contributing

Bug reports with a small example are very welcome. Run the checks with:

```sh
pip install -e ".[dev]"
(cd tests/js && npm install)   # optional: compares results with MiniSearch
pytest && ruff check . && ruff format --check . && mypy
```

## License

MIT. pyminisearch is a port of [MiniSearch](https://github.com/lucaong/minisearch) by Luca Ongaro, also MIT; see
[LICENSE](LICENSE).
