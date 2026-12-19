import random

from pyminisearch._tree import TermTree


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


WORDS = [
    "team",
    "tea",
    "teapot",
    "ten",
    "tent",
    "test",
    "tester",
    "testing",
    "toast",
    "to",
    "a",
    "ab",
    "abc",
    "abd",
    "summer",
    "summit",
    "sum",
    "zen",
    "zenith",
    "über",
    "ubiquity",
]


def build(words):
    tree = TermTree()
    for i, w in enumerate(words):
        tree.set(w, i)
    return tree


def test_get_set_contains_and_len():
    tree = build(WORDS)
    assert len(tree) == len(WORDS)
    assert tree.get("tea") == 1
    assert "teapot" in tree
    assert "teap" not in tree
    assert tree.get("nope") is None


def test_fetch_creates_once():
    tree = TermTree()
    first = tree.fetch("x", dict)
    first["a"] = 1
    assert tree.fetch("x", dict) == {"a": 1}


def test_prefix_items_match_brute_force():
    tree = build(WORDS)
    for prefix in ["", "t", "te", "tea", "teap", "tes", "testi", "zz", "su", "summ", "ü", "a", "abc"]:
        expected = sorted(w for w in WORDS if w.startswith(prefix))
        assert sorted(t for t, _ in tree.prefix_items(prefix)) == expected, prefix


def test_fuzzy_matches_brute_force():
    tree = build(WORDS)
    for query in ["tea", "tst", "summar", "zenit", "uber", "xyz", "a", "testng"]:
        for distance in range(0, 4):
            expected = {w: levenshtein(query, w) for w in WORDS if levenshtein(query, w) <= distance}
            got = {t: d for t, (_, d) in tree.fuzzy_get(query, distance).items()}
            assert got == expected, (query, distance)


def test_delete_keeps_tree_consistent():
    tree = build(WORDS)
    for word in ["tea", "team", "a", "testing", "zenith", "missing"]:
        tree.delete(word)
    remaining = [w for w in WORDS if w not in {"tea", "team", "a", "testing", "zenith"}]
    assert sorted(tree) == sorted(remaining)
    assert sorted(t for t, _ in tree.prefix_items("te")) == sorted(w for w in remaining if w.startswith("te"))
    assert "tea" not in {t for t, _ in tree.fuzzy_get("tea", 0)}
    tree.set("tea", 99)
    assert tree.fuzzy_get("tea", 0) == {"tea": (99, 0)}


def test_random_operations_against_a_set():
    rng = random.Random(1234)
    alphabet = "abcde"
    tree = TermTree()
    model = {}
    for step in range(3000):
        word = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6)))
        if rng.random() < 0.6:
            tree.set(word, step)
            model[word] = step
        else:
            tree.delete(word)
            model.pop(word, None)
        if step % 250 == 0:
            prefix = word[: rng.randint(0, len(word))]
            assert sorted(tree.prefix_items(prefix)) == sorted((w, v) for w, v in model.items() if w.startswith(prefix))
            expected = {w: levenshtein(word, w) for w in model if levenshtein(word, w) <= 2}
            assert {t: d for t, (_, d) in tree.fuzzy_get(word, 2).items()} == expected
    assert dict(tree.items()) == model
