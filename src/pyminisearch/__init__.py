"""pyminisearch: tiny in-memory full-text search for Python, compatible with MiniSearch.

>>> from pyminisearch import MiniSearch
>>> ms = MiniSearch(fields=["title", "text"], store_fields=["title"])
>>> ms.add_all([
...     {"id": 1, "title": "Moby Dick", "text": "Call me Ishmael."},
...     {"id": 2, "title": "Zen and the Art of Motorcycle Maintenance", "text": "I can see by my watch..."},
... ])
>>> [r["title"] for r in ms.search("zen art motorcycle")]
['Zen and the Art of Motorcycle Maintenance']
"""

from ._minisearch import (
    DEFAULT_BM25,
    SERIALIZATION_VERSION,
    WILDCARD,
    MiniSearch,
    SearchResult,
    Suggestion,
    default_extract_field,
    default_process_term,
    default_stringify_field,
    default_tokenize,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BM25",
    "SERIALIZATION_VERSION",
    "WILDCARD",
    "MiniSearch",
    "SearchResult",
    "Suggestion",
    "default_extract_field",
    "default_process_term",
    "default_stringify_field",
    "default_tokenize",
    "__version__",
]
