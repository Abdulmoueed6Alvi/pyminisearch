"""The MiniSearch class: a port of the MiniSearch JavaScript library."""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

from ._tree import TermTree
from ._unicode_data import SEPARATOR_CLASS

__all__ = ["MiniSearch", "WILDCARD", "SearchResult", "Suggestion"]

_log = logging.getLogger("pyminisearch")

SearchResult = Dict[str, Any]
"""A search result: ``id``, ``score``, ``terms``, ``query_terms``, ``match`` and any stored fields."""

Suggestion = Dict[str, Any]
"""An auto-suggestion: ``suggestion``, ``terms`` and ``score``."""


class _Wildcard:
    __slots__ = ()

    def __repr__(self) -> str:
        return "MiniSearch.WILDCARD"


WILDCARD = _Wildcard()
"""Query that matches every document (MiniSearch.wildcard in JavaScript)."""

SERIALIZATION_VERSION = 2

_SPACE_OR_PUNCTUATION = re.compile("[" + SEPARATOR_CLASS + "]+")

_OR, _AND, _AND_NOT = "or", "and", "and_not"

_SEARCH_OPTION_NAMES = frozenset(
    {
        "fields",
        "filter",
        "boost",
        "boost_term",
        "weights",
        "boost_document",
        "prefix",
        "fuzzy",
        "max_fuzzy",
        "combine_with",
        "tokenize",
        "process_term",
        "bm25",
    }
)

DEFAULT_BM25 = {"k": 1.2, "b": 0.7, "d": 0.5}

_DEFAULT_SEARCH_OPTIONS: Dict[str, Any] = {
    "combine_with": _OR,
    "prefix": False,
    "fuzzy": False,
    "max_fuzzy": 6,
    "boost": {},
    "weights": {"fuzzy": 0.45, "prefix": 0.375},
    "bm25": DEFAULT_BM25,
}


def _last_term_prefix(term: str, i: int, terms: List[str]) -> bool:
    return i == len(terms) - 1


_DEFAULT_AUTO_SUGGEST_OPTIONS: Dict[str, Any] = {
    "combine_with": _AND,
    "prefix": _last_term_prefix,
}

_DEFAULT_VACUUM = {"batch_size": 1000, "batch_wait": 10}
_DEFAULT_VACUUM_CONDITIONS: Dict[str, float] = {"min_dirt_factor": 0.1, "min_dirt_count": 20}
_DEFAULT_AUTO_VACUUM = {**_DEFAULT_VACUUM, **_DEFAULT_VACUUM_CONDITIONS}


# -- defaults that mirror MiniSearch --------------------------------------------


def _js_string(value: Any) -> str:
    """Turn a field value into text the way JavaScript's ``toString`` would."""
    if isinstance(value, str):
        return value
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, float) and value.is_integer() and math.isfinite(value):
        return str(int(value))
    if isinstance(value, (list, tuple)):
        return ",".join("" if v is None else _js_string(v) for v in value)
    return str(value)


def default_extract_field(document: Any, field_name: str) -> Any:
    """Read ``field_name`` from a mapping (``doc[name]``) or an object (``doc.name``)."""
    if isinstance(document, Mapping):
        return document.get(field_name)
    return getattr(document, field_name, None)


def default_stringify_field(value: Any, field_name: Optional[str] = None) -> str:
    return _js_string(value)


def default_tokenize(text: str, field_name: Optional[str] = None) -> List[str]:
    """Split on spaces, newlines and Unicode punctuation, like MiniSearch."""
    return _SPACE_OR_PUNCTUATION.split(text)


def default_process_term(term: str, field_name: Optional[str] = None) -> Optional[str]:
    return term.lower()


def _default_logger(level: str, message: str, code: Optional[str] = None) -> None:
    getattr(_log, "warning" if level == "warn" else level, _log.warning)(message)


_DEFAULTS: Dict[str, Any] = {
    "id_field": "id",
    "extract_field": default_extract_field,
    "stringify_field": default_stringify_field,
    "tokenize": default_tokenize,
    "process_term": default_process_term,
    "store_fields": [],
    "logger": _default_logger,
    "auto_vacuum": True,
}


# -- small helpers -----------------------------------------------------------


def _js_len(text: str) -> int:
    """Length in UTF-16 code units, as JavaScript's ``String.length`` counts."""
    return len(text) + sum(1 for ch in text if ord(ch) > 0xFFFF)


def _js_round(x: float) -> int:
    return math.floor(x + 0.5)


def _positional_arity(fn: Callable[..., Any]) -> int:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 2
    count = 0
    for p in sig.parameters.values():
        if p.kind == p.VAR_POSITIONAL:
            return 99
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            count += 1
    return count


def _adapt(fn: Callable[..., Any], wanted: int) -> Callable[..., Any]:
    """Call ``fn`` with only as many arguments as it accepts.

    JavaScript ignores extra arguments; Python does not. This lets users pass
    ``lambda text: ...`` where MiniSearch would also send a field name.
    """
    arity = _positional_arity(fn)
    if arity >= wanted:
        return fn
    if arity == 0:
        return lambda *args: fn()
    return lambda *args: fn(*args[:arity])


def _is_array_index(key: str) -> bool:
    return key.isdigit() and key.isascii() and (key == "0" or key[0] != "0") and int(key) < 4294967295


def _js_object_keys(obj: Dict[str, Any]) -> List[str]:
    """Key order of JavaScript's ``Object.keys``: integer-like keys first, ascending."""
    numeric = sorted((k for k in obj if _is_array_index(k)), key=int)
    return numeric + [k for k in obj if not _is_array_index(k)]


def _check_search_options(options: Mapping[str, Any], where: str) -> None:
    unknown = set(options) - _SEARCH_OPTION_NAMES
    if unknown:
        raise TypeError(f"MiniSearch: unknown {where} option(s): {', '.join(sorted(unknown))}")


def _bm25_score(
    term_freq: float,
    matching_count: int,
    total_count: int,
    field_length: float,
    avg_field_length: float,
    params: Mapping[str, float],
) -> float:
    k, b, d = params["k"], params["b"], params["d"]
    inv_doc_freq = math.log(1 + (total_count - matching_count + 0.5) / (matching_count + 0.5))
    # JavaScript divides by zero to Infinity; keep the same result instead of raising.
    length_ratio = field_length / avg_field_length if avg_field_length else math.inf
    return inv_doc_freq * (d + term_freq * (k + 1) / (term_freq + k * (1 - b + b * length_ratio)))


def _assign_unique_terms(target: List[str], source: Iterable[str]) -> None:
    for term in source:
        if term not in target:
            target.append(term)


def _combine_or(a: Dict[int, Dict[str, Any]], b: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    for doc_id, other in b.items():
        existing = a.get(doc_id)
        if existing is None:
            a[doc_id] = other
        else:
            existing["score"] = existing["score"] + other["score"]
            existing["match"].update(other["match"])
            _assign_unique_terms(existing["terms"], other["terms"])
    return a


def _combine_and(a: Dict[int, Dict[str, Any]], b: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    combined: Dict[int, Dict[str, Any]] = {}
    for doc_id, other in b.items():
        existing = a.get(doc_id)
        if existing is None:
            continue
        _assign_unique_terms(existing["terms"], other["terms"])
        existing["match"].update(other["match"])
        combined[doc_id] = {
            "score": existing["score"] + other["score"],
            "terms": existing["terms"],
            "match": existing["match"],
        }
    return combined


def _combine_and_not(a: Dict[int, Dict[str, Any]], b: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    for doc_id in b:
        a.pop(doc_id, None)
    return a


_COMBINATORS = {_OR: _combine_or, _AND: _combine_and, _AND_NOT: _combine_and_not}


def _set_at(values: List[Any], index: int, value: Any) -> None:
    if index >= len(values):
        values.extend([None] * (index + 1 - len(values)))
    values[index] = value


def _get_at(values: List[Any], index: int) -> Any:
    return values[index] if index < len(values) else None


# -- the index -----------------------------------------------------------------


class MiniSearch:
    """In-memory full-text search with prefix search, fuzzy match, boosting and BM25+ ranking.

    A Python port of the MiniSearch JavaScript library. Indexes saved with
    :meth:`to_json` can be loaded by MiniSearch in a browser with
    ``MiniSearch.loadJSON``, and the other way round with :meth:`load_json`.

    Args:
        fields: Names of the document fields to index.
        id_field: Name of the field that uniquely identifies a document. Default ``"id"``.
        store_fields: Fields copied into search results. Default none.
        extract_field: ``fn(document, field_name)`` returning a field's value.
            By default reads ``document[field_name]`` for mappings and
            ``document.field_name`` for other objects.
        stringify_field: ``fn(value, field_name)`` turning a value into text.
        tokenize: ``fn(text, field_name)`` splitting text into terms.
            ``field_name`` is ``None`` when tokenizing a query.
        process_term: ``fn(term, field_name)`` normalizing a term. Return a
            string, a list of strings, or a falsy value to skip the term.
            Default lowercases.
        search_options: Default options for :meth:`search`.
        auto_suggest_options: Default options for :meth:`auto_suggest`.
        logger: ``fn(level, message, code)``. Default logs to the ``pyminisearch`` logger.
        auto_vacuum: ``True`` (default), ``False``, or a dict with
            ``min_dirt_count`` and ``min_dirt_factor``.
    """

    WILDCARD = WILDCARD

    def __init__(
        self,
        fields: Sequence[str],
        *,
        id_field: str = "id",
        store_fields: Optional[Sequence[str]] = None,
        extract_field: Optional[Callable[[Any, str], Any]] = None,
        stringify_field: Optional[Callable[[Any, str], str]] = None,
        tokenize: Optional[Callable[..., List[str]]] = None,
        process_term: Optional[Callable[..., Any]] = None,
        search_options: Optional[Mapping[str, Any]] = None,
        auto_suggest_options: Optional[Mapping[str, Any]] = None,
        logger: Optional[Callable[..., None]] = None,
        auto_vacuum: Union[bool, Mapping[str, Any]] = True,
    ) -> None:
        if fields is None:
            raise ValueError('MiniSearch: option "fields" must be provided')
        if isinstance(fields, str):
            raise TypeError('MiniSearch: "fields" must be a list of field names, not a string')
        search_options = dict(search_options or {})
        auto_suggest_options = dict(auto_suggest_options or {})
        _check_search_options(search_options, "search")
        _check_search_options(auto_suggest_options, "auto suggest")

        self._fields: List[str] = list(fields)
        self._id_field = id_field
        self._store_fields: List[str] = list(store_fields or [])
        self._extract_field = _adapt(extract_field or default_extract_field, 2)
        self._stringify_field = _adapt(stringify_field or default_stringify_field, 2)
        self._tokenize = _adapt(tokenize or default_tokenize, 2)
        self._process_term = _adapt(process_term or default_process_term, 2)
        self._logger = _adapt(logger or _default_logger, 3)
        if auto_vacuum is True:
            self._auto_vacuum: Optional[Dict[str, Any]] = dict(_DEFAULT_AUTO_VACUUM)
        elif auto_vacuum is False or auto_vacuum is None:
            self._auto_vacuum = None
        else:
            self._auto_vacuum = {**_DEFAULT_AUTO_VACUUM, **dict(auto_vacuum)}
        self._search_options: Dict[str, Any] = {**_DEFAULT_SEARCH_OPTIONS, **search_options}
        self._auto_suggest_options: Dict[str, Any] = {**_DEFAULT_AUTO_SUGGEST_OPTIONS, **auto_suggest_options}

        self._index: TermTree[Dict[int, Dict[int, int]]] = TermTree()
        self._document_count = 0
        self._document_ids: Dict[int, Any] = {}
        self._id_to_short_id: Dict[Any, int] = {}
        self._field_ids: Dict[str, int] = {name: i for i, name in enumerate(self._fields)}
        self._field_length: Dict[int, List[Optional[int]]] = {}
        self._avg_field_length: List[Optional[float]] = []
        self._next_id = 0
        self._stored_fields: Dict[int, Dict[str, Any]] = {}
        self._dirt_count = 0

    # -- adding and removing -----------------------------------------------

    def add(self, document: Any) -> None:
        """Add a document to the index. Raises ``ValueError`` on a missing or duplicate ID."""
        id_ = self._extract_field(document, self._id_field)
        if id_ is None:
            raise ValueError(f'MiniSearch: document does not have ID field "{self._id_field}"')
        if id_ in self._id_to_short_id:
            raise ValueError(f"MiniSearch: duplicate ID {id_}")
        short_id = self._add_document_id(id_)
        self._save_stored_fields(short_id, document)
        for field in self._fields:
            value = self._extract_field(document, field)
            if value is None:
                continue
            tokens = self._tokenize(self._stringify_field(value, field), field)
            field_id = self._field_ids[field]
            self._add_field_length(short_id, field_id, self._document_count - 1, len(set(tokens)))
            for token in tokens:
                processed = self._process_term(token, field)
                if isinstance(processed, (list, tuple)):
                    for term in processed:
                        self._add_term(field_id, short_id, term)
                elif processed:
                    self._add_term(field_id, short_id, processed)

    def add_all(self, documents: Iterable[Any]) -> None:
        """Add several documents."""
        for document in documents:
            self.add(document)

    def remove(self, document: Any) -> None:
        """Remove a document. It must have the same content it had when it was added.

        Use :meth:`discard` when you only have the ID or the document changed.
        """
        id_ = self._extract_field(document, self._id_field)
        if id_ is None:
            raise ValueError(f'MiniSearch: document does not have ID field "{self._id_field}"')
        short_id = self._id_to_short_id.get(id_)
        if short_id is None:
            raise KeyError(f"MiniSearch: cannot remove document with ID {id_}: it is not in the index")
        for field in self._fields:
            value = self._extract_field(document, field)
            if value is None:
                continue
            tokens = self._tokenize(self._stringify_field(value, field), field)
            field_id = self._field_ids[field]
            self._remove_field_length(short_id, field_id, self._document_count, len(set(tokens)))
            for token in tokens:
                processed = self._process_term(token, field)
                if isinstance(processed, (list, tuple)):
                    for term in processed:
                        self._remove_term(field_id, short_id, term)
                elif processed:
                    self._remove_term(field_id, short_id, processed)
        self._stored_fields.pop(short_id, None)
        self._document_ids.pop(short_id, None)
        self._id_to_short_id.pop(id_, None)
        self._field_length.pop(short_id, None)
        self._document_count -= 1

    _NOTHING = object()

    def remove_all(self, documents: Any = _NOTHING) -> None:
        """Remove the given documents, or every document when called with no argument."""
        if documents is MiniSearch._NOTHING:
            self._index = TermTree()
            self._document_count = 0
            self._document_ids = {}
            self._id_to_short_id = {}
            self._field_length = {}
            self._avg_field_length = []
            self._stored_fields = {}
            self._next_id = 0
            return
        if documents is None:
            raise ValueError("Expected documents to be present. Omit the argument to remove all documents.")
        for document in documents:
            self.remove(document)

    def discard(self, id_: Any) -> None:
        """Remove a document by ID without needing its content.

        The index entries are cleaned up lazily, or all at once by :meth:`vacuum`.
        """
        short_id = self._id_to_short_id.get(id_)
        if short_id is None:
            raise KeyError(f"MiniSearch: cannot discard document with ID {id_}: it is not in the index")
        del self._id_to_short_id[id_]
        self._document_ids.pop(short_id, None)
        self._stored_fields.pop(short_id, None)
        for field_id, length in enumerate(self._field_length.get(short_id, [])):
            if length is not None:
                self._remove_field_length(short_id, field_id, self._document_count, length)
        self._field_length.pop(short_id, None)
        self._document_count -= 1
        self._dirt_count += 1
        self._maybe_auto_vacuum()

    def discard_all(self, ids: Iterable[Any]) -> None:
        """Discard several documents by ID."""
        saved = self._auto_vacuum
        try:
            self._auto_vacuum = None
            for id_ in ids:
                self.discard(id_)
        finally:
            self._auto_vacuum = saved
        self._maybe_auto_vacuum()

    def replace(self, document: Any) -> None:
        """Replace the document that has the same ID with this new version."""
        self.discard(self._extract_field(document, self._id_field))
        self.add(document)

    # -- vacuuming -------------------------------------------------------------

    def vacuum(self, *, min_dirt_count: Optional[int] = None, min_dirt_factor: Optional[float] = None) -> None:
        """Remove references to discarded documents from the index.

        With no arguments it always runs. With conditions it runs only when
        both are met.
        """
        if min_dirt_count is None and min_dirt_factor is None:
            self._perform_vacuum()
            return
        if self._vacuum_conditions_met(min_dirt_count, min_dirt_factor):
            self._perform_vacuum()

    def _maybe_auto_vacuum(self) -> None:
        if self._auto_vacuum is None:
            return
        if self._vacuum_conditions_met(
            self._auto_vacuum.get("min_dirt_count"), self._auto_vacuum.get("min_dirt_factor")
        ):
            self._perform_vacuum()

    def _vacuum_conditions_met(self, min_dirt_count: Optional[int], min_dirt_factor: Optional[float]) -> bool:
        count = min_dirt_count or _DEFAULT_VACUUM_CONDITIONS["min_dirt_count"]
        factor = min_dirt_factor or _DEFAULT_VACUUM_CONDITIONS["min_dirt_factor"]
        return self.dirt_count >= count and self.dirt_factor >= factor

    def _perform_vacuum(self) -> None:
        initial = self._dirt_count
        for term, fields_data in self._index.items():
            for field_id, field_index in list(fields_data.items()):
                for short_id in list(field_index):
                    if short_id in self._document_ids:
                        continue
                    if len(field_index) <= 1:
                        fields_data.pop(field_id, None)
                    else:
                        del field_index[short_id]
            if not fields_data:
                self._index.delete(term)
        self._dirt_count -= initial

    @property
    def is_vacuuming(self) -> bool:
        """Always ``False``: vacuuming in Python runs synchronously."""
        return False

    @property
    def dirt_count(self) -> int:
        """Number of discarded documents whose index entries are not cleaned up yet."""
        return self._dirt_count

    @property
    def dirt_factor(self) -> float:
        """Share of the index taken by discarded documents, from 0 to 1."""
        return self._dirt_count / (1 + self._document_count + self._dirt_count)

    # -- inspecting ------------------------------------------------------------

    def has(self, id_: Any) -> bool:
        """``True`` if a document with this ID is in the index."""
        return id_ in self._id_to_short_id

    def __contains__(self, id_: Any) -> bool:
        return self.has(id_)

    def __len__(self) -> int:
        return self._document_count

    def get_stored_fields(self, id_: Any) -> Optional[Dict[str, Any]]:
        """The stored fields of a document, or ``None`` if it is not in the index."""
        short_id = self._id_to_short_id.get(id_)
        if short_id is None:
            return None
        return self._stored_fields.get(short_id)

    @property
    def document_count(self) -> int:
        """Number of documents in the index."""
        return self._document_count

    @property
    def term_count(self) -> int:
        """Number of distinct terms in the index."""
        return len(self._index)

    @staticmethod
    def get_default(option_name: str) -> Any:
        """The default value of a constructor option, such as ``"tokenize"``."""
        if option_name in _DEFAULTS:
            return _DEFAULTS[option_name]
        raise KeyError(f'MiniSearch: unknown option "{option_name}"')

    # -- searching -------------------------------------------------------------

    def search(self, query: Any, **options: Any) -> List[SearchResult]:
        """Search the index.

        ``query`` is a string, :data:`MiniSearch.WILDCARD`, or a dict
        ``{"queries": [...], "combine_with": "and", ...}`` combining sub-queries.

        Options (all optional): ``fields``, ``filter``, ``boost``,
        ``boost_term``, ``weights``, ``boost_document``, ``prefix``, ``fuzzy``,
        ``max_fuzzy``, ``combine_with``, ``tokenize``, ``process_term``, ``bm25``.

        Returns a list of result dicts sorted by score, highest first.
        """
        _check_search_options(options, "search")
        merged = {**self._search_options, **options}
        raw = self._execute_query(query, options)
        results: List[SearchResult] = []
        filter_fn = merged.get("filter")
        for doc_id, value in raw.items():
            quality = len(value["terms"]) or 1
            result: SearchResult = {
                "id": self._document_ids.get(doc_id),
                "score": value["score"] * quality,
                "terms": _js_object_keys(value["match"]),
                "query_terms": value["terms"],
                "match": value["match"],
            }
            stored = self._stored_fields.get(doc_id)
            if stored:
                result.update(stored)
            if filter_fn is None or filter_fn(result):
                results.append(result)
        if query is WILDCARD and merged.get("boost_document") is None:
            return results
        results.sort(key=lambda r: r["score"], reverse=True)
        return results

    def auto_suggest(self, query: str, **options: Any) -> List[Suggestion]:
        """Suggest complete queries for what the user has typed so far.

        By default it requires all terms to match and treats the last term as
        a prefix, so ``"zen ar"`` suggests ``"zen art"``.
        """
        _check_search_options(options, "auto suggest")
        merged = {**self._auto_suggest_options, **options}
        groups: Dict[str, Dict[str, Any]] = {}
        for result in self.search(query, **merged):
            phrase = " ".join(result["terms"])
            group = groups.get(phrase)
            if group is not None:
                group["score"] += result["score"]
                group["count"] += 1
            else:
                groups[phrase] = {"score": result["score"], "terms": result["terms"], "count": 1}
        suggestions = [
            {"suggestion": phrase, "terms": g["terms"], "score": g["score"] / g["count"]}
            for phrase, g in groups.items()
        ]
        suggestions.sort(key=lambda s: s["score"], reverse=True)
        return suggestions

    def _execute_query(self, query: Any, search_options: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
        if query is WILDCARD:
            return self._execute_wildcard_query(search_options)
        if isinstance(query, Mapping):
            if "queries" not in query:
                raise ValueError('MiniSearch: a combined query needs a "queries" list')
            query_options = {k: v for k, v in query.items() if k != "queries"}
            _check_search_options(query_options, "query")
            options = {**search_options, **query_options}
            results = [self._execute_query(sub, options) for sub in query["queries"]]
            return self._combine_results(results, options.get("combine_with"))
        if not isinstance(query, str):
            raise TypeError("MiniSearch: query must be a string, a dict with queries, or MiniSearch.WILDCARD")

        options = {
            "tokenize": self._tokenize,
            "process_term": self._process_term,
            **self._search_options,
            **search_options,
        }
        # As in MiniSearch, the field name is not known when tokenizing a query.
        tokenize = _adapt(options["tokenize"], 2)
        process_term = _adapt(options["process_term"], 2)
        terms: List[str] = []
        for token in tokenize(query, None):
            processed = process_term(token, None)
            if isinstance(processed, (list, tuple)):
                terms.extend(t for t in processed if t)
            elif processed:
                terms.append(processed)
        specs = [self._query_spec(options, term, i, terms) for i, term in enumerate(terms)]
        results = [self._execute_query_spec(spec, options) for spec in specs]
        return self._combine_results(results, options.get("combine_with"))

    @staticmethod
    def _query_spec(options: Mapping[str, Any], term: str, i: int, terms: List[str]) -> Dict[str, Any]:
        fuzzy = options.get("fuzzy")
        fuzzy = fuzzy(term, i, terms) if callable(fuzzy) else (fuzzy or False)
        prefix = options.get("prefix")
        prefix = prefix(term, i, terms) if callable(prefix) else (prefix is True)
        boost_term = options.get("boost_term")
        term_boost = boost_term(term, i, terms) if callable(boost_term) else 1
        return {"term": term, "fuzzy": fuzzy, "prefix": prefix, "term_boost": term_boost}

    def _execute_query_spec(self, spec: Dict[str, Any], search_options: Mapping[str, Any]) -> Dict[int, Dict[str, Any]]:
        options = {**self._search_options, **search_options}
        boost = options.get("boost") or {}
        boosts = {field: (boost.get(field) or 1) for field in (options.get("fields") or self._fields)}
        boost_document = options.get("boost_document")
        weights = {**_DEFAULT_SEARCH_OPTIONS["weights"], **(options.get("weights") or {})}
        bm25 = {**DEFAULT_BM25, **(options.get("bm25") or {})}
        max_fuzzy = options.get("max_fuzzy", 6)
        term = spec["term"]
        term_boost = spec["term_boost"]

        results = self._term_results(term, term, 1, term_boost, self._index.get(term), boosts, boost_document, bm25)

        prefix_matches = self._index.prefix_items(term) if spec["prefix"] else None
        fuzzy_matches = None
        if spec["fuzzy"]:
            fuzzy = 0.2 if spec["fuzzy"] is True else spec["fuzzy"]
            max_distance = min(max_fuzzy, _js_round(_js_len(term) * fuzzy)) if fuzzy < 1 else fuzzy
            if max_distance:
                fuzzy_matches = self._index.fuzzy_get(term, int(max_distance))

        if prefix_matches:
            term_length = _js_len(term)
            for matched, data in prefix_matches:
                matched_length = _js_len(matched)
                distance = matched_length - term_length
                if not distance:
                    continue
                if fuzzy_matches is not None:
                    fuzzy_matches.pop(matched, None)
                weight = weights["prefix"] * matched_length / (matched_length + 0.3 * distance)
                self._term_results(term, matched, weight, term_boost, data, boosts, boost_document, bm25, results)

        if fuzzy_matches:
            for matched, (data, distance) in fuzzy_matches.items():
                if not distance:
                    continue
                matched_length = _js_len(matched)
                weight = weights["fuzzy"] * matched_length / (matched_length + distance)
                self._term_results(term, matched, weight, term_boost, data, boosts, boost_document, bm25, results)

        return results

    def _execute_wildcard_query(self, search_options: Mapping[str, Any]) -> Dict[int, Dict[str, Any]]:
        options = {**self._search_options, **search_options}
        boost_document = options.get("boost_document")
        results: Dict[int, Dict[str, Any]] = {}
        for short_id, id_ in self._document_ids.items():
            score = boost_document(id_, "", self._stored_fields.get(short_id)) if boost_document else 1
            results[short_id] = {"score": score, "terms": [], "match": {}}
        return results

    @staticmethod
    def _combine_results(
        results: List[Dict[int, Dict[str, Any]]], combine_with: Optional[str]
    ) -> Dict[int, Dict[str, Any]]:
        if not results:
            return {}
        operator = (combine_with or _OR).lower()
        combinator = _COMBINATORS.get(operator)
        if combinator is None:
            raise ValueError(f"Invalid combination operator: {combine_with}")
        combined = results[0]
        for other in results[1:]:
            combined = combinator(combined, other)
        return combined

    def _term_results(
        self,
        source_term: str,
        derived_term: str,
        term_weight: float,
        term_boost: float,
        field_term_data: Optional[Dict[int, Dict[int, int]]],
        field_boosts: Dict[str, float],
        boost_document: Optional[Callable[..., float]],
        bm25: Mapping[str, float],
        results: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        if results is None:
            results = {}
        if field_term_data is None:
            return results
        for field, field_boost in field_boosts.items():
            field_id = self._field_ids.get(field)
            if field_id is None:
                continue
            term_freqs = field_term_data.get(field_id)
            if term_freqs is None:
                continue
            matching_fields = len(term_freqs)
            avg_field_length = _get_at(self._avg_field_length, field_id)
            for doc_id in list(term_freqs):
                if doc_id not in self._document_ids:
                    self._remove_term(field_id, doc_id, derived_term)
                    matching_fields -= 1
                    continue
                doc_boost = (
                    boost_document(self._document_ids[doc_id], derived_term, self._stored_fields.get(doc_id))
                    if boost_document
                    else 1
                )
                if not doc_boost:
                    continue
                term_freq = term_freqs[doc_id]
                field_length = _get_at(self._field_length[doc_id], field_id)
                raw = _bm25_score(
                    term_freq, matching_fields, self._document_count, field_length, avg_field_length, bm25
                )
                weighted = term_weight * term_boost * field_boost * doc_boost * raw
                result = results.get(doc_id)
                if result is not None:
                    result["score"] += weighted
                    if source_term not in result["terms"]:
                        result["terms"].append(source_term)
                    match = result["match"].get(derived_term)
                    if match is not None:
                        match.append(field)
                    else:
                        result["match"][derived_term] = [field]
                else:
                    results[doc_id] = {"score": weighted, "terms": [source_term], "match": {derived_term: [field]}}
        return results

    # -- index internals -------------------------------------------------------

    def _add_term(self, field_id: int, short_id: int, term: str) -> None:
        index_data = self._index.fetch(term, dict)
        field_index = index_data.get(field_id)
        if field_index is None:
            index_data[field_id] = {short_id: 1}
        else:
            field_index[short_id] = field_index.get(short_id, 0) + 1

    def _remove_term(self, field_id: int, short_id: int, term: str) -> None:
        index_data = self._index.get(term)
        if index_data is None:
            self._warn_document_changed(short_id, field_id, term)
            return
        field_index = index_data.get(field_id)
        if field_index is None or short_id not in field_index:
            self._warn_document_changed(short_id, field_id, term)
        elif field_index[short_id] <= 1:
            if len(field_index) <= 1:
                del index_data[field_id]
            else:
                del field_index[short_id]
        else:
            field_index[short_id] -= 1
        if not index_data:
            self._index.delete(term)

    def _warn_document_changed(self, short_id: int, field_id: int, term: str) -> None:
        for name, fid in self._field_ids.items():
            if fid == field_id:
                self._logger(
                    "warn",
                    f"MiniSearch: document with ID {self._document_ids.get(short_id)} has changed before removal: "
                    f'term "{term}" was not present in field "{name}". '
                    "Removing a document after it has changed can corrupt the index!",
                    "version_conflict",
                )
                return

    def _add_document_id(self, id_: Any) -> int:
        short_id = self._next_id
        self._id_to_short_id[id_] = short_id
        self._document_ids[short_id] = id_
        self._document_count += 1
        self._next_id += 1
        return short_id

    def _add_field_length(self, short_id: int, field_id: int, count: int, length: int) -> None:
        lengths = self._field_length.get(short_id)
        if lengths is None:
            lengths = self._field_length[short_id] = []
        _set_at(lengths, field_id, length)
        average = _get_at(self._avg_field_length, field_id) or 0
        total = (average * count) + length
        _set_at(self._avg_field_length, field_id, total / (count + 1))

    def _remove_field_length(self, short_id: int, field_id: int, count: int, length: int) -> None:
        if count == 1:
            _set_at(self._avg_field_length, field_id, 0)
            return
        total = ((_get_at(self._avg_field_length, field_id) or 0) * count) - length
        _set_at(self._avg_field_length, field_id, total / (count - 1))

    def _save_stored_fields(self, short_id: int, document: Any) -> None:
        if not self._store_fields:
            return
        stored = self._stored_fields.get(short_id)
        if stored is None:
            stored = self._stored_fields[short_id] = {}
        for name in self._store_fields:
            value = self._extract_field(document, name)
            if value is not None:
                stored[name] = value

    # -- saving and loading ------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """The index as plain data, in the same layout as MiniSearch's ``toJSON``."""
        index = []
        for term, field_index in self._index.items():
            data = {str(fid): {str(doc): freq for doc, freq in freqs.items()} for fid, freqs in field_index.items()}
            index.append([term, data])
        return {
            "documentCount": self._document_count,
            "nextId": self._next_id,
            "documentIds": {str(k): v for k, v in self._document_ids.items()},
            "fieldIds": dict(self._field_ids),
            "fieldLength": {str(k): list(v) for k, v in self._field_length.items()},
            "averageFieldLength": list(self._avg_field_length),
            "storedFields": {str(k): v for k, v in self._stored_fields.items()},
            "dirtCount": self._dirt_count,
            "index": index,
            "serializationVersion": SERIALIZATION_VERSION,
        }

    def to_json(self, **json_kwargs: Any) -> str:
        """The index as a JSON string that MiniSearch's ``loadJSON`` can read.

        Extra keyword arguments go to :func:`json.dumps`. Stored fields and IDs
        must be JSON serializable.
        """
        json_kwargs.setdefault("ensure_ascii", False)
        json_kwargs.setdefault("separators", (",", ":"))
        return json.dumps(self.to_dict(), **json_kwargs)

    @classmethod
    def load_json(cls, data: Union[str, bytes], **options: Any) -> MiniSearch:
        """Load an index saved by :meth:`to_json` or by MiniSearch's ``JSON.stringify``.

        Pass the same options (``fields``, ``store_fields``, ``tokenize`` and so
        on) that were used to build the index.
        """
        return cls.load_dict(json.loads(data), **options)

    @classmethod
    def load_dict(cls, data: Mapping[str, Any], **options: Any) -> MiniSearch:
        """Load an index from the plain data returned by :meth:`to_dict`."""
        if "fields" not in options:
            raise ValueError("MiniSearch: load_json should be given the same options used when serializing the index")
        version = data.get("serializationVersion")
        if version not in (1, 2):
            raise ValueError("MiniSearch: cannot deserialize an index created with an incompatible version")
        ms = cls(**options)
        ms._document_count = data["documentCount"]
        ms._next_id = data["nextId"]
        ms._field_ids = dict(data["fieldIds"])
        ms._avg_field_length = list(data["averageFieldLength"])
        ms._dirt_count = data.get("dirtCount") or 0
        ms._document_ids = {int(k): v for k, v in data["documentIds"].items()}
        ms._field_length = {int(k): list(v) for k, v in data["fieldLength"].items()}
        ms._stored_fields = {int(k): v for k, v in data["storedFields"].items()}
        ms._id_to_short_id = {}
        for short_id, id_ in ms._document_ids.items():
            ms._id_to_short_id[id_] = short_id
        ms._index = TermTree()
        for term, field_data in data["index"]:
            entry: Dict[int, Dict[int, int]] = {}
            for fid, freqs in field_data.items():
                if version == 1:
                    freqs = freqs["ds"]
                entry[int(fid)] = {int(doc): freq for doc, freq in freqs.items()}
            ms._index.set(term, entry)
        return ms

    def __repr__(self) -> str:
        return f"<MiniSearch fields={self._fields!r} documents={self._document_count} terms={self.term_count}>"
