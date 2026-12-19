# Changelog

## 0.1.0 (2026-12-19)

First release, a port of MiniSearch 7.2.0.

- Full-text search over documents with BM25+ ranking, field boosting, term and document boosting.
- Prefix search, fuzzy search (Levenshtein) and auto-suggest.
- `and`, `or` and `and_not` combinations, nested queries, the wildcard query and result filters.
- Add, remove, discard, replace and vacuum.
- `to_json` / `load_json` in MiniSearch's own format (serialization version 2, version 1 can be loaded):
  an index built in Python loads in the browser with `MiniSearch.loadJSON`, and the other way round.
- Tests that run the same queries in MiniSearch (JavaScript) and compare every score.
