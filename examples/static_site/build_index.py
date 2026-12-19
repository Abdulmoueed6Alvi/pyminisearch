"""Build a search index in Python and use it in the browser with MiniSearch.

Run this script, then open index.html through any static server, for example:

    python build_index.py
    python -m http.server 8000

and visit http://localhost:8000. The page loads search-index.json with
MiniSearch.loadJSON, so the browser never has to index the pages itself.
"""

import json
from pathlib import Path

from pyminisearch import MiniSearch

HERE = Path(__file__).parent

# In a real site these would come from your Markdown files or your CMS.
pages = [
    {"id": "/install", "title": "Installation", "body": "Install the package with pip and import it."},
    {"id": "/quickstart", "title": "Quick start", "body": "Create an index, add documents and search them."},
    {"id": "/fuzzy", "title": "Fuzzy search", "body": "Find words even when the query has typos."},
    {"id": "/prefix", "title": "Prefix search", "body": "Search as you type with prefix matching."},
    {"id": "/ranking", "title": "Ranking", "body": "Results are ranked with BM25+ and field boosting."},
]

# These options must be the same in index.html.
OPTIONS = {"fields": ["title", "body"], "store_fields": ["title"]}

search = MiniSearch(**OPTIONS)
search.add_all(pages)
(HERE / "search-index.json").write_text(search.to_json(), encoding="utf-8")
print(f"Wrote search-index.json: {search.document_count} pages, {search.term_count} terms")
print(
    "Options for MiniSearch.loadJSON:",
    json.dumps({"fields": OPTIONS["fields"], "storeFields": OPTIONS["store_fields"]}),
)
