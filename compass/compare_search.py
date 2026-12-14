"Compare retrieval modes on fixed examples without calling the chat model."
import asyncio
import json

from .catalog import Catalog, Encoder, index_snapshot
from .config import Settings
from .store import Store

CASES = (
    ("пельмени", lambda row: row["osm_id"] == 7215810555),
    ("хинкали и хачапури", lambda row: "грузинская" in (row["cuisine"] or "")),
    ("заведение с роллами", lambda row: "суши" in (row["cuisine"] or "")),
)


async def compare():
    store = Store(Settings().database_url)
    encoder = Encoder()
    await store.open()
    try:
        manifest = await index_snapshot(store, encoder)
        catalog = Catalog(store, encoder)
        report = {"places": manifest["place_count"], "indexed": manifest["indexed_count"], "cases": []}
        for query, relevant in CASES:
            result = {"query": query, "modes": {}}
            for mode in ("lexical", "semantic", "hybrid"):
                rows = await catalog.search(query, mode=mode)
                first = next((rank for rank, row in enumerate(rows, 1) if relevant(row)), None)
                result["modes"][mode] = {
                    "first_relevant_rank": first,
                    "top5": [row["name"] or row["kind"] for row in rows],
                }
            report["cases"].append(result)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        encoder.close()
        await store.pool.close()


if __name__ == "__main__":
    asyncio.run(compare())
