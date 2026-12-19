"""Index a few books and search them: exact, prefix, fuzzy and auto-suggest."""

from pyminisearch import MiniSearch

books = [
    {"id": 1, "title": "Moby Dick", "text": "Call me Ishmael. Some years ago...", "year": 1851},
    {"id": 2, "title": "Zen and the Art of Motorcycle Maintenance", "text": "I can see by my watch...", "year": 1974},
    {"id": 3, "title": "Neuromancer", "text": "The sky above the port was the color of television...", "year": 1984},
    {
        "id": 4,
        "title": "Zen and the Art of Archery",
        "text": "At first sight it must seem intolerably degrading...",
        "year": 1948,
    },
]

search = MiniSearch(fields=["title", "text"], store_fields=["title", "year"])
search.add_all(books)

print("zen art motorcycle:")
for result in search.search("zen art motorcycle"):
    print(f"  {result['score']:.2f}  {result['title']} ({result['year']})")

print("prefix 'moto':", [r["title"] for r in search.search("moto", prefix=True)])
print("typo 'ismael':", [r["title"] for r in search.search("ismael", fuzzy=0.2)])
print("title only, boosted:", [r["title"] for r in search.search("zen", fields=["title"], boost={"title": 2})])
print("only before 1960:", [r["title"] for r in search.search("zen", filter=lambda r: r["year"] < 1960)])
print("suggest 'zen ar':", [s["suggestion"] for s in search.auto_suggest("zen ar")])
