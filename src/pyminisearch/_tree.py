"""A radix tree of index terms, used for prefix and fuzzy lookups.

Values live in a plain dict for fast exact lookups. The tree keeps only the
shape of the keys: each node is a dict from an edge label to the child node,
and the empty string marks that a term ends at that node. Edges are compressed
(a chain of single-child nodes is one edge), the same layout MiniSearch's
``SearchableMap`` uses, which keeps memory low for large vocabularies.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Generic, Iterator, List, Optional, Tuple, TypeVar

V = TypeVar("V")

_LEAF = ""

Node = Dict[str, Any]


def _common_prefix_length(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _child_starting_with(node: Node, char: str) -> Optional[str]:
    for key in node:
        if key and key[0] == char:
            return key
    return None


class TermTree(Generic[V]):
    """Map of terms to values with prefix and fuzzy (Levenshtein) search."""

    __slots__ = ("_values", "_root")

    def __init__(self) -> None:
        self._values: Dict[str, V] = {}
        self._root: Node = {}

    # -- plain mapping behaviour -------------------------------------------

    def __len__(self) -> int:
        return len(self._values)

    def __contains__(self, term: object) -> bool:
        return term in self._values

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def get(self, term: str) -> Optional[V]:
        return self._values.get(term)

    def items(self) -> List[Tuple[str, V]]:
        """All ``(term, value)`` pairs, in the same order MiniSearch iterates its tree."""
        found: List[Tuple[str, V]] = []
        self._collect(self._root, "", found)
        return found

    def fetch(self, term: str, factory: Callable[[], V]) -> V:
        """Return the value for ``term``, creating it with ``factory`` if missing."""
        value = self._values.get(term)
        if value is None:
            value = factory()
            self.set(term, value)
        return value

    def set(self, term: str, value: V) -> None:
        if term not in self._values:
            self._insert(term)
        self._values[term] = value

    def delete(self, term: str) -> None:
        if term not in self._values:
            return
        del self._values[term]
        self._remove(term)

    # -- tree maintenance ----------------------------------------------------

    def _insert(self, term: str) -> None:
        node = self._root
        rest = term
        while True:
            if not rest:
                node[_LEAF] = True
                return
            key = _child_starting_with(node, rest[0])
            if key is None:
                node[rest] = {_LEAF: True}
                return
            shared = _common_prefix_length(key, rest)
            if shared == len(key):
                node = node[key]
                rest = rest[shared:]
                continue
            # Split the edge: "team" + insert "tea" -> "tea" -> {"": leaf, "m": ...}
            child = node.pop(key)
            middle: Node = {key[shared:]: child}
            node[key[:shared]] = middle
            node = middle
            rest = rest[shared:]

    def _remove(self, term: str) -> None:
        path: List[Tuple[Node, str]] = []
        node = self._root
        rest = term
        while rest:
            key = _child_starting_with(node, rest[0])
            if key is None or not rest.startswith(key):
                return  # not in the tree; nothing to do
            path.append((node, key))
            node = node[key]
            rest = rest[len(key) :]
        node.pop(_LEAF, None)
        if not path:
            return
        parent, key = path[-1]
        if not node:
            del parent[key]
            if len(path) >= 2:
                self._merge(path[-2][0], path[-2][1])
        else:
            self._merge(parent, key)

    @staticmethod
    def _merge(parent: Node, key: str) -> None:
        """Join ``parent[key]`` with its only child when it has nothing else."""
        node = parent[key]
        if _LEAF in node or len(node) != 1:
            return
        ((child_key, child),) = node.items()
        del parent[key]
        parent[key + child_key] = child

    # -- searches --------------------------------------------------------

    def prefix_items(self, prefix: str) -> List[Tuple[str, V]]:
        """All ``(term, value)`` pairs whose term starts with ``prefix``."""
        node = self._root
        rest = prefix
        walked = ""
        while rest:
            key = _child_starting_with(node, rest[0])
            if key is None:
                return []
            if rest.startswith(key):
                walked += key
                rest = rest[len(key) :]
                node = node[key]
            elif key.startswith(rest):
                walked += key
                node = node[key]
                rest = ""
            else:
                return []
        found: List[Tuple[str, V]] = []
        self._collect(node, walked, found)
        return found

    def _collect(self, node: Node, prefix: str, found: List[Tuple[str, V]]) -> None:
        # Depth first, newest key first: the order of MiniSearch's TreeIterator.
        for key in reversed(list(node)):
            if key == _LEAF:
                found.append((prefix, self._values[prefix]))
            else:
                self._collect(node[key], prefix + key, found)

    def fuzzy_get(self, query: str, max_distance: int) -> Dict[str, Tuple[V, int]]:
        """Terms within ``max_distance`` Levenshtein edits of ``query``.

        Returns a dict of term to ``(value, distance)``, in the order MiniSearch
        finds them.
        """
        results: Dict[str, Tuple[V, int]] = {}
        self._fuzzy(self._root, "", list(range(len(query) + 1)), query, max_distance, results)
        return results

    def _fuzzy(
        self,
        node: Node,
        prefix: str,
        row: List[int],
        query: str,
        max_distance: int,
        results: Dict[str, Tuple[V, int]],
    ) -> None:
        # ``row`` holds the edit distances between ``prefix`` and every prefix of ``query``.
        width = len(query) + 1
        for key in node:
            if key == _LEAF:
                if row[-1] <= max_distance:
                    results[prefix] = (self._values[prefix], row[-1])
                continue
            current = row
            pruned = False
            for char in key:
                previous = current
                current = [previous[0] + 1]
                smallest = current[0]
                for j in range(1, width):
                    cost = 0 if query[j - 1] == char else 1
                    value = min(current[j - 1] + 1, previous[j] + 1, previous[j - 1] + cost)
                    current.append(value)
                    if value < smallest:
                        smallest = value
                if smallest > max_distance:
                    pruned = True
                    break
            if not pruned:
                self._fuzzy(node[key], prefix + key, current, query, max_distance, results)
