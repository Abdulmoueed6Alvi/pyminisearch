import json
from dataclasses import dataclass

import pytest

from pyminisearch import WILDCARD, MiniSearch

DOCUMENTS = [
    {
        "id": 1,
        "title": "Moby Dick",
        "text": "Call me Ishmael. Some years ago, never mind how long precisely...",
        "category": "fiction",
        "year": 1851,
    },
    {
        "id": 2,
        "title": "Zen and the Art of Motorcycle Maintenance",
        "text": "I can see by my watch, without taking my hand from the left grip of the cycle...",
        "category": "fiction",
        "year": 1974,
    },
    {
        "id": 3,
        "title": "Neuromancer",
        "text": "The sky above the port was the color of television, tuned to a dead channel.",
        "category": "fiction",
        "year": 1984,
    },
    {
        "id": 4,
        "title": "Zen and the Art of Archery",
        "text": "At first sight it must seem intolerably degrading for Zen...",
        "category": "non-fiction",
        "year": 1948,
    },
]


@pytest.fixture
def ms():
    index = MiniSearch(fields=["title", "text"], store_fields=["title", "category"])
    index.add_all(DOCUMENTS)
    return index


def ids(results):
    return [r["id"] for r in results]


# -- construction and adding ------------------------------------------------------


def test_fields_are_required():
    with pytest.raises(ValueError):
        MiniSearch(fields=None)
    with pytest.raises(TypeError):
        MiniSearch(fields="title")


def test_unknown_search_option_is_an_error(ms):
    with pytest.raises(TypeError, match="unknown search option"):
        ms.search("zen", prefx=True)
    with pytest.raises(TypeError):
        MiniSearch(fields=["a"], search_options={"fuzzyness": 1})


def test_add_counts_documents_and_terms(ms):
    assert ms.document_count == 4
    assert len(ms) == 4
    assert ms.term_count > 0
    assert ms.has(2) and 2 in ms
    assert not ms.has(99)


def test_missing_and_duplicate_ids():
    index = MiniSearch(fields=["text"])
    with pytest.raises(ValueError, match="ID field"):
        index.add({"text": "no id"})
    index.add({"id": "a", "text": "x"})
    with pytest.raises(ValueError, match="duplicate ID"):
        index.add({"id": "a", "text": "y"})


def test_custom_id_field_and_objects_with_attributes():
    @dataclass
    class Book:
        isbn: str
        title: str

    index = MiniSearch(fields=["title"], id_field="isbn", store_fields=["title"])
    index.add(Book("123", "Dune"))
    assert index.search("dune")[0]["id"] == "123"
    assert index.search("dune")[0]["title"] == "Dune"


def test_missing_fields_are_skipped():
    index = MiniSearch(fields=["title", "text"])
    index.add({"id": 1, "title": "only a title"})
    index.add({"id": 2, "text": "only text", "title": None})
    assert set(ids(index.search("only"))) == {1, 2}


def test_non_string_values_are_indexed_like_javascript():
    index = MiniSearch(fields=["year", "tags", "flag", "rating"])
    index.add({"id": 1, "year": 1984, "tags": ["sci", "fi"], "flag": True, "rating": 4.0})
    assert ids(index.search("1984")) == [1]
    assert ids(index.search("fi")) == [1]
    assert ids(index.search("true")) == [1]
    assert ids(index.search("4")) == [1]


# -- searching -----------------------------------------------------------------------


def test_search_ranks_better_matches_first(ms):
    results = ms.search("zen art motorcycle")
    assert ids(results) == [2, 4]
    assert results[0]["score"] > results[1]["score"]
    assert results[0]["terms"] == ["zen", "art", "motorcycle"]
    assert results[0]["query_terms"] == ["zen", "art", "motorcycle"]
    assert results[0]["match"] == {"zen": ["title"], "art": ["title"], "motorcycle": ["title"]}
    assert results[0]["title"] == "Zen and the Art of Motorcycle Maintenance"
    assert results[0]["category"] == "fiction"


def test_no_results(ms):
    assert ms.search("xylophone") == []
    assert ms.search("") == []


def test_search_in_some_fields_only(ms):
    assert set(ids(ms.search("zen", fields=["title"]))) == {2, 4}
    assert ids(ms.search("ishmael", fields=["title"])) == []


def test_field_boost_changes_order(ms):
    plain = ms.search("zen")
    boosted = ms.search("zen", boost={"text": 10})
    assert boosted[0]["id"] == 4
    assert {r["id"] for r in plain} == {2, 4}


def test_prefix_search(ms):
    assert ids(ms.search("moto")) == []
    results = ms.search("moto", prefix=True)
    assert ids(results) == [2]
    assert results[0]["terms"] == ["motorcycle"]
    assert results[0]["query_terms"] == ["moto"]


def test_prefix_as_a_function(ms):
    results = ms.search("zen moto", prefix=lambda term, i, terms: i == len(terms) - 1)
    by_id = {r["id"]: r for r in results}
    assert set(by_id) == {2, 4}
    assert "motorcycle" in by_id[2]["match"]
    # Only the last term is a prefix: "zen" must not expand.
    assert ms.search("ze moto", prefix=lambda term, i, terms: i == len(terms) - 1)[0]["id"] == 2
    assert ids(ms.search("moto zen", prefix=lambda term, i, terms: i == len(terms) - 1)) in ([2, 4], [4, 2])


def test_fuzzy_search(ms):
    assert ids(ms.search("ismael")) == []
    assert ids(ms.search("ismael", fuzzy=0.2)) == [1]
    assert ids(ms.search("ismael", fuzzy=1)) == [1]
    assert ids(ms.search("ismael", fuzzy=True)) == [1]
    assert ids(ms.search("ismal", fuzzy=1)) == []
    assert ids(ms.search("ismal", fuzzy=2)) == [1]


def test_max_fuzzy_caps_fractional_fuzziness(ms):
    assert ids(ms.search("neuromancxxx", fuzzy=0.5)) == [3]
    assert ids(ms.search("neuromancxxx", fuzzy=0.5, max_fuzzy=1)) == []


def test_exact_matches_beat_prefix_and_fuzzy(ms):
    index = MiniSearch(fields=["text"])
    index.add_all([{"id": 1, "text": "sum"}, {"id": 2, "text": "summer"}, {"id": 3, "text": "sun"}])
    results = index.search("sum", prefix=True, fuzzy=1)
    # Same order as MiniSearch 7.2: the short fuzzy match "sun" edges out "summer".
    assert ids(results) == [1, 3, 2]


def test_weights(ms):
    index = MiniSearch(fields=["text"])
    index.add_all([{"id": 1, "text": "summer"}, {"id": 2, "text": "sun"}])
    default = ids(index.search("sum", prefix=True, fuzzy=1))
    assert default == [2, 1]
    flipped = ids(index.search("sum", prefix=True, fuzzy=1, weights={"prefix": 0.9, "fuzzy": 0.1}))
    assert flipped == [1, 2]


def test_combine_with(ms):
    assert set(ids(ms.search("zen motorcycle"))) == {2, 4}
    assert ids(ms.search("zen motorcycle", combine_with="AND")) == [2]
    assert ids(ms.search("zen motorcycle", combine_with="and_not")) == [4]
    with pytest.raises(ValueError, match="Invalid combination operator"):
        ms.search("zen", combine_with="xor")


def test_combined_queries(ms):
    query = {
        "combine_with": "and",
        "queries": [
            {"combine_with": "or", "queries": ["zen", "neuromancer"]},
            {"queries": ["fiction"], "fields": ["text"], "prefix": True},
        ],
    }
    # No document text starts with "fiction", so nothing matches both parts.
    assert ms.search(query) == []
    query["queries"][1] = "sky"
    assert ids(ms.search(query)) == [3]
    with pytest.raises(ValueError):
        ms.search({"combine_with": "and"})


def test_filter(ms):
    results = ms.search("zen art", filter=lambda r: r["category"] == "non-fiction")
    assert ids(results) == [4]


def test_boost_term(ms):
    results = ms.search("motorcycle archery", boost_term=lambda term, i, terms: 5 if term == "archery" else 1)
    assert results[0]["id"] == 4


def test_boost_document(ms):
    years = {d["id"]: d["year"] for d in DOCUMENTS}
    results = ms.search("zen", boost_document=lambda id_, term, stored: 10 if years[id_] > 1960 else 1)
    assert results[0]["id"] == 2
    skipped = ms.search("zen", boost_document=lambda id_, term, stored: 0 if id_ == 2 else 1)
    assert ids(skipped) == [4]


def test_bm25_parameters_are_used(ms):
    a = ms.search("zen")[0]["score"]
    b = ms.search("zen", bm25={"k": 2.0, "b": 0.5, "d": 0.1})[0]["score"]
    assert a != b


def test_wildcard(ms):
    results = ms.search(WILDCARD)
    assert ids(results) == [1, 2, 3, 4]
    assert all(r["score"] == 1 for r in results)
    assert ms.search(MiniSearch.WILDCARD, filter=lambda r: r["category"] == "non-fiction")[0]["id"] == 4
    boosted = ms.search(WILDCARD, boost_document=lambda id_, term, stored: id_)
    assert ids(boosted) == [4, 3, 2, 1]


def test_wildcard_in_combined_query(ms):
    query = {"combine_with": "and_not", "queries": [WILDCARD, "zen"]}
    assert ids(ms.search(query)) == [1, 3]


def test_default_search_options():
    index = MiniSearch(fields=["text"], search_options={"prefix": True, "fuzzy": 0.2, "combine_with": "and"})
    index.add_all([{"id": 1, "text": "motorcycle maintenance"}, {"id": 2, "text": "maintenance"}])
    assert ids(index.search("moto maint")) == [1]
    assert set(ids(index.search("moto maint", combine_with="or"))) == {1, 2}


def test_search_tokenize_and_process_term_options(ms):
    results = ms.search("ZEN|ART", tokenize=lambda text: text.split("|"), process_term=lambda t: t.lower())
    assert set(ids(results)) == {2, 4}


# -- custom text processing ---------------------------------------------------------------


def test_custom_tokenizer_with_and_without_field_name():
    index = MiniSearch(
        fields=["tags", "text"], tokenize=lambda text, field: text.split(",") if field == "tags" else text.split()
    )
    index.add({"id": 1, "tags": "new york,paris", "text": "a city"})
    assert ids(index.search("new york", tokenize=lambda t: [t])) == [1]

    one_arg = MiniSearch(fields=["text"], tokenize=lambda text: text.split("-"))
    one_arg.add({"id": 1, "text": "short-term"})
    assert ids(one_arg.search("term")) == [1]


def test_process_term_can_expand_or_drop_terms():
    stop_words = {"and", "the", "of"}

    def process(term, field=None):
        term = term.lower()
        if term in stop_words:
            return None
        if term == "lbs":
            return ["lbs", "pounds"]
        return term

    index = MiniSearch(fields=["text"], process_term=process)
    index.add_all([{"id": 1, "text": "The weight of 5 lbs"}, {"id": 2, "text": "Pounds and the rest"}])
    assert "the" not in index._index
    assert set(ids(index.search("pounds"))) == {1, 2}
    assert index.search("the") == []


def test_custom_extract_field_for_nested_values():
    def extract(doc, name):
        value = doc
        for part in name.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        return value

    index = MiniSearch(fields=["title", "author.name"], extract_field=extract, store_fields=["author.name"])
    index.add({"id": 1, "title": "Neuromancer", "author": {"name": "William Gibson"}})
    result = index.search("gibson")[0]
    assert result["id"] == 1
    assert result["author.name"] == "William Gibson"


def test_custom_stringify_field():
    index = MiniSearch(fields=["tags"], stringify_field=lambda value, field: " ".join(value))
    index.add({"id": 1, "tags": ["red", "green"]})
    assert ids(index.search("green")) == [1]


def test_unicode_text():
    index = MiniSearch(fields=["text"])
    index.add_all(
        [
            {"id": 1, "text": "Über café—naïve résumé"},
            {"id": 2, "text": "یہ اردو کا جملہ ہے۔"},
            {"id": 3, "text": "東京タワー、大阪城"},
        ]
    )
    assert ids(index.search("über")) == [1]
    assert ids(index.search("résumé")) == [1]
    assert ids(index.search("اردو")) == [2]
    assert ids(index.search("大阪城")) == [3]


# -- auto suggest ---------------------------------------------------------------------------


def test_auto_suggest(ms):
    suggestions = ms.auto_suggest("zen ar")
    assert [s["suggestion"] for s in suggestions] == ["zen archery art", "zen art"]
    assert suggestions[0]["terms"] == ["zen", "archery", "art"]
    assert suggestions[0]["score"] > suggestions[1]["score"]


def test_auto_suggest_fuzzy_and_defaults():
    index = MiniSearch(fields=["title"], auto_suggest_options={"fuzzy": 0.2})
    index.add_all(DOCUMENTS)
    assert index.auto_suggest("neromancer")[0]["suggestion"] == "neuromancer"
    assert index.auto_suggest("neromancer", fuzzy=False) == []


# -- removing --------------------------------------------------------------------------------


def test_remove(ms):
    ms.remove(DOCUMENTS[1])
    assert ms.document_count == 3
    assert not ms.has(2)
    assert ids(ms.search("zen")) == [4]
    assert "motorcycle" not in ms._index
    with pytest.raises(KeyError):
        ms.remove(DOCUMENTS[1])


def test_remove_changed_document_warns():
    warnings = []
    index = MiniSearch(fields=["text"], logger=lambda level, msg, code=None: warnings.append((level, code)))
    index.add({"id": 1, "text": "hello world"})
    index.remove({"id": 1, "text": "hello there"})
    assert ("warn", "version_conflict") in warnings


def test_remove_all(ms):
    ms.remove_all([DOCUMENTS[0], DOCUMENTS[2]])
    assert ms.document_count == 2
    ms.remove_all()
    assert ms.document_count == 0 and ms.term_count == 0
    assert ms.search("zen") == []
    with pytest.raises(ValueError):
        ms.remove_all(None)
    ms.add(DOCUMENTS[0])
    assert ids(ms.search("ishmael")) == [1]


def test_discard_and_lazy_cleanup(ms):
    ms.discard(2)
    assert ms.document_count == 3
    assert ms.dirt_count == 1
    assert ms.get_stored_fields(2) is None
    assert ids(ms.search("zen")) == [4]
    # The search removed the stale "motorcycle" entry on the way.
    ms.search("motorcycle")
    assert "motorcycle" not in ms._index
    with pytest.raises(KeyError):
        ms.discard(2)


def test_discard_then_add_same_id(ms):
    ms.discard(2)
    ms.add({"id": 2, "title": "A new book", "text": "different words"})
    assert ids(ms.search("motorcycle")) == []
    assert ids(ms.search("different")) == [2]


def test_replace(ms):
    ms.replace({"id": 3, "title": "Count Zero", "text": "They set a slamhound on Turner's trail in New Delhi."})
    assert ids(ms.search("neuromancer")) == []
    assert ids(ms.search("slamhound")) == [3]
    assert ms.get_stored_fields(3) == {"title": "Count Zero"}


def test_vacuum_cleans_discarded_documents():
    index = MiniSearch(fields=["text"], auto_vacuum=False)
    index.add_all([{"id": i, "text": f"word{i} shared"} for i in range(10)])
    index.discard_all([0, 1, 2])
    assert index.dirt_count == 3
    assert "word0" in index._index
    index.vacuum()
    assert index.dirt_count == 0
    assert "word0" not in index._index
    assert len(index._index.get("shared")[0]) == 7


def test_vacuum_conditions():
    index = MiniSearch(fields=["text"], auto_vacuum=False)
    index.add_all([{"id": i, "text": f"word{i}"} for i in range(10)])
    index.discard(0)
    index.vacuum(min_dirt_count=5)
    assert index.dirt_count == 1
    index.vacuum(min_dirt_count=1, min_dirt_factor=0.01)
    assert index.dirt_count == 0


def test_auto_vacuum_runs_after_enough_discards():
    index = MiniSearch(fields=["text"], auto_vacuum={"min_dirt_count": 3, "min_dirt_factor": 0.1})
    index.add_all([{"id": i, "text": f"word{i}"} for i in range(10)])
    index.discard(0)
    index.discard(1)
    assert index.dirt_count == 2
    index.discard(2)
    assert index.dirt_count == 0
    assert not index.is_vacuuming


def test_stored_fields(ms):
    assert ms.get_stored_fields(1) == {"title": "Moby Dick", "category": "fiction"}
    assert ms.get_stored_fields(42) is None


def test_get_default():
    assert MiniSearch.get_default("id_field") == "id"
    assert MiniSearch.get_default("tokenize")("a b") == ["a", "b"]
    with pytest.raises(KeyError):
        MiniSearch.get_default("nope")


# -- saving and loading -----------------------------------------------------------------------


def test_json_round_trip(ms):
    data = ms.to_json()
    loaded = MiniSearch.load_json(data, fields=["title", "text"], store_fields=["title", "category"])
    assert loaded.document_count == ms.document_count
    assert loaded.term_count == ms.term_count
    for query, options in [("zen art", {}), ("moto", {"prefix": True}), ("ismael", {"fuzzy": 0.2})]:
        assert loaded.search(query, **options) == ms.search(query, **options)

    # A loaded tree may list matched terms in another order (MiniSearch does the same),
    # so compare suggestions by their terms and scores.
    def suggestions(index):
        return sorted((tuple(sorted(s["terms"])), round(s["score"], 9)) for s in index.auto_suggest("zen ar"))

    assert suggestions(loaded) == suggestions(ms)
    loaded.add({"id": 5, "title": "New", "text": "fresh"})
    assert ids(loaded.search("fresh")) == [5]
    loaded.discard(1)
    assert ids(loaded.search("ishmael")) == []


def test_json_layout_matches_minisearch(ms):
    data = json.loads(ms.to_json())
    assert set(data) == {
        "documentCount",
        "nextId",
        "documentIds",
        "fieldIds",
        "fieldLength",
        "averageFieldLength",
        "storedFields",
        "dirtCount",
        "index",
        "serializationVersion",
    }
    assert data["serializationVersion"] == 2
    assert data["documentIds"]["0"] == 1
    assert data["fieldIds"] == {"title": 0, "text": 1}


def test_load_needs_options_and_a_known_version(ms):
    data = ms.to_json()
    with pytest.raises(ValueError, match="same options"):
        MiniSearch.load_json(data)
    bad = json.loads(data)
    bad["serializationVersion"] = 99
    with pytest.raises(ValueError, match="incompatible version"):
        MiniSearch.load_dict(bad, fields=["title", "text"])


def test_load_serialization_version_1():
    v1 = {
        "documentCount": 1,
        "nextId": 1,
        "documentIds": {"0": "a"},
        "fieldIds": {"text": 0},
        "fieldLength": {"0": [2]},
        "averageFieldLength": [2],
        "storedFields": {},
        "index": [["hello", {"0": {"ds": {"0": 1}}}], ["world", {"0": {"ds": {"0": 1}}}]],
        "serializationVersion": 1,
    }
    loaded = MiniSearch.load_dict(v1, fields=["text"])
    assert ids(loaded.search("world")) == ["a"]


def test_repr(ms):
    assert "documents=4" in repr(ms)
