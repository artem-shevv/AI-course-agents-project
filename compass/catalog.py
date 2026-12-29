"Import the course snapshot and query PostgreSQL without holding a connection for inference."
import asyncio
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import re
from typing import Literal

from .addresses import house_key, street_parts, street_variants
from .config import EMBEDDING_DIM, EMBEDDING_MODEL, EMBEDDING_REVISION, FOOD, ROOT
from .store import Store

SOURCE = ROOT / "data" / "rostov_poi.json"
FOOD_LABELS = {"restaurant": "ресторан", "cafe": "кафе", "fast_food": "быстрое питание"}
CUISINES = {
    "russian": "русская", "georgian": "грузинская", "caucasian": "кавказская",
    "armenian": "армянская", "asian": "азиатская", "chinese": "китайская",
    "japanese": "японская", "italian": "итальянская", "coffee_shop": "кофейня",
    "pizza": "пицца", "sushi": "суши", "burger": "бургеры",
    "dumpling": "пельмени и вареники", "kebab": "кебаб и шашлык",
    "regional": "региональная", "european": "европейская", "vegan": "веганская",
}
SOURCE_TYPES = {"node": 0, "way": 1, "relation": 2}
COLUMNS = "id, osm_type, osm_id, kind, name, brand, street, housenumber, opening_hours, cuisine, description, lat, lon"
DISTANCE = """round(
    6371000 * acos(least(1.0, greatest(-1.0,
        sin(radians(lat)) * sin(radians(%s))
        + cos(radians(lat)) * cos(radians(%s)) * cos(radians(lon - %s))
    )))
)::integer"""
KINDS = (
    "pharmacy", "cafe", "restaurant", "fast_food", "supermarket", "convenience",
    "outpost", "bank", "school", "kindergarten", "playground", "park", "fuel",
)
SearchMode = Literal["lexical", "semantic", "hybrid"]
DEFAULT_FOOD_RADIUS_M = 1500
TEXT_FLOOR = 0.40
STRONG_TEXT = 0.70
DISH_HINTS = (
    (re.compile(r"\b(?:пельмен|пельмеш)"), "пельмени", ("пельмени и вареники",)),
    (re.compile(r"\bхинкал"), "хинкали", ("грузинская",)),
    (re.compile(r"\bхачапур"), "хачапури", ("грузинская",)),
    (re.compile(r"\bчахохбил"), "чахохбили", ("грузинская",)),
    (re.compile(r"\bролл"), "роллы", ("суши", "японская")),
    (re.compile(r"\bсуши"), "суши", ("суши", "японская")),
    (re.compile(r"\bсашими"), "сашими", ("суши", "японская")),
    (re.compile(r"\b(?:шаурм|шаверм|шарм[ауые]\b)"), "шаурма", ("кебаб и шашлык",)),
    (re.compile(r"\b(?:донер|денер)"), "донер", ("кебаб и шашлык",)),
)


def fold(value: str) -> str:
    return value.casefold().replace("ё", "е").strip()


def dish_rule(query: str) -> tuple[tuple[re.Pattern[str], ...], tuple[str, ...]]:
    text = fold(query)
    rules = [(pattern, hints) for pattern, _, hints in DISH_HINTS if pattern.search(text)]
    return tuple(pattern for pattern, _ in rules), tuple(dict.fromkeys(tag for _, hints in rules for tag in hints))


def dish_name(query: str) -> str:
    text = fold(query)
    return " и ".join(name for pattern, name, _ in DISH_HINTS if pattern.search(text))


def snapshot(raw: bytes) -> list[dict]:
    places = {}
    for item in json.loads(raw)["elements"]:
        tags = item.get("tags", {})
        osm_type, osm_id = item["type"], item["id"]
        center = item.get("center", item)
        lat, lon = center.get("lat"), center.get("lon")
        if osm_type not in SOURCE_TYPES or lat is None or lon is None:
            continue
        kind = next((tags[k] for k in ("amenity", "shop", "leisure", "tourism", "healthcare", "office") if tags.get(k)), None)
        street, house = tags.get("addr:street"), tags.get("addr:housenumber")
        if not kind and not (street and house):
            continue
        name = tags.get("name") or tags.get("name:ru")
        cuisine = tags.get("cuisine")
        translated = ", ".join(CUISINES.get(tag, tag.replace("_", " ")) for tag in cuisine.split(";")) if cuisine else ""
        brand = tags.get("brand") or tags.get("operator")
        description = (tags.get("description:ru") or tags.get("description") or "")[:500]
        place_id = osm_id * 3 + SOURCE_TYPES[osm_type]
        text_fields = (name, brand if brand != name else None, translated, description)
        places[place_id] = {
            "id": place_id, "osm_type": osm_type, "osm_id": osm_id, "kind": kind or "address",
            "name": name, "brand": brand, "street": street, "housenumber": house,
            "opening_hours": tags.get("opening_hours"), "cuisine": translated or None,
            "description": description or None,
            "search_text": fold(" ".join(field for field in text_fields if field)),
            "passage": ". ".join(field for field in (FOOD_LABELS.get(kind), *text_fields) if field),
            "lat": lat, "lon": lon,
        }
    return list(places.values())


class Encoder:
    def __init__(self):
        # The dedicated single worker serializes inference, including after client cancellation.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="e5")
        self.model = None

    def _encode(self, prefix: str, texts: list[str]) -> list[list[float]]:
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(
                EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu",
                model_kwargs={"use_safetensors": True},
            )
            self.model.max_seq_length = 128
        return self.model.encode(
            [f"{prefix}: {value}" for value in texts], batch_size=32,
            normalize_embeddings=True, show_progress_bar=False,
        ).tolist()

    async def encode(self, prefix: str, texts: list[str]) -> list[list[float]]:
        return await asyncio.get_running_loop().run_in_executor(self.worker, self._encode, prefix, texts)

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)


def vector(values: list[float]) -> str:
    if len(values) != EMBEDDING_DIM or not all(math.isfinite(value) for value in values):
        raise ValueError("Invalid E5 embedding")
    return json.dumps(values, separators=(",", ":"), allow_nan=False)


async def index_snapshot(store: Store, encoder: Encoder) -> dict:
    raw = await asyncio.to_thread(SOURCE.read_bytes)
    identity = f"v1:{EMBEDDING_MODEL}:{EMBEDDING_REVISION}:".encode()
    fingerprint = sha256(identity + raw).hexdigest()
    async with store.pool.connection() as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(512841)")
            row = await (await conn.execute("SELECT * FROM dataset WHERE singleton")).fetchone()
            if row and row["fingerprint"] == fingerprint:
                return row
            records = await asyncio.to_thread(snapshot, raw)
            food = [row for row in records if row["kind"] in FOOD and row["search_text"]]
            embeddings = {
                row["id"]: vector(value)
                for row, value in zip(food, await encoder.encode("passage", [row["passage"] for row in food]), strict=True)
            }
            await conn.execute("TRUNCATE places")
            async with conn.cursor().copy(
                f"COPY places ({COLUMNS}, search_text, embedding) FROM STDIN"
            ) as copy:
                for row in records:
                    await copy.write_row(tuple(row[key] for key in COLUMNS.split(", ")) +
                                         (row["search_text"], embeddings.get(row["id"])))
            return await (
                await conn.execute(
                    """INSERT INTO dataset VALUES (true, %s, %s, %s)
                    ON CONFLICT (singleton) DO UPDATE SET fingerprint=excluded.fingerprint,
                    place_count=excluded.place_count, indexed_count=excluded.indexed_count RETURNING *""",
                    (fingerprint, len(records), len(embeddings)),
                )
            ).fetchone()


def require_point(lat: float, lon: float):
    if not (47.05 <= lat <= 47.45 and 39.35 <= lon <= 40.05):
        raise ValueError("Координаты должны быть в Ростове-на-Дону и ближайших окрестностях.")


class Catalog:
    def __init__(self, store: Store, encoder: Encoder):
        self.store = store
        self.encoder = encoder

    @staticmethod
    def validate_kind(kind: str):
        if kind not in KINDS:
            raise ValueError(f"Допустимые категории: {', '.join(KINDS)}.")

    async def count(self, kind: str, street: str, only_24_7: bool) -> int:
        self.validate_kind(kind)
        row = await self.store.one(
            """SELECT count(*) AS total FROM places WHERE kind=%s AND
            (%s='' OR strpos(replace(lower(street), 'ё', 'е'), %s)>0)
            AND (NOT %s OR btrim(opening_hours)='24/7')""",
            (kind, fold(street), fold(street), only_24_7),
        )
        return row["total"]

    async def count_nearby(
        self, lat: float, lon: float, kind: str, radius_m: int, *, only_24_7: bool = False,
    ) -> int:
        require_point(lat, lon)
        self.validate_kind(kind)
        if not 50 <= radius_m <= 20000:
            raise ValueError("Радиус: от 50 до 20 000 метров.")
        row = await self.store.one(
            f"""SELECT count(*) AS total FROM (
                SELECT {DISTANCE} AS distance_m FROM places
                WHERE kind=%s AND (NOT %s OR btrim(opening_hours)='24/7')
            ) AS nearby WHERE distance_m<=%s""",
            (lat, lat, lon, kind, only_24_7, radius_m),
        )
        return row["total"]

    async def find(self, kind: str, street: str, brand: str, limit: int) -> list[dict]:
        self.validate_kind(kind)
        return await self.store.read(
            f"""SELECT {COLUMNS} FROM places WHERE kind=%s AND
            (%s='' OR strpos(replace(lower(street), 'ё', 'е'), %s)>0) AND
            (%s='' OR strpos(replace(lower(brand), 'ё', 'е'), %s)>0)
            ORDER BY id LIMIT %s""",
            (kind, fold(street), fold(street), fold(brand), fold(brand), max(1, min(12, limit))),
        )

    async def geocode(self, street: str, house: str) -> list[dict]:
        key, street_type = street_parts(street)
        number = house_key(house)
        if not key or not number:
            raise ValueError("Укажи название улицы и номер дома.")
        rows = await self.store.read(
            """SELECT street, housenumber, street_key, lat, lon, osm_type, osm_id FROM addresses
            WHERE street_key=ANY(%s) AND house_key=%s AND (%s='' OR street_type=%s)
            ORDER BY street_key=%s DESC, priority DESC, osm_type, osm_id LIMIT 60""",
            (street_variants(key), number, street_type, street_type, key),
        )
        if not rows and re.fullmatch(r"\d+[а-яa-z]?/\d+[а-яa-z]?", number):
            rows = await self.corner_address(key, street_type, number)
        exact = [row for row in rows if row["street_key"] == key] or rows
        points = []
        for row in exact:
            if any(math.hypot((row["lat"] - point["lat"]) * 111200,
                              (row["lon"] - point["lon"]) * 75500) < 70 for point in points):
                continue
            points.append({field: value for field, value in row.items() if field != "street_key"})
            if len(points) == 3:
                break
        return points

    async def corner_address(self, key: str, street_type: str, number: str) -> list[dict]:
        """Accept a reversed corner number only when both map records coincide."""
        main, cross = number.split("/")
        return await self.store.read(
            """SELECT a.street, %s::text AS housenumber, a.street_key, a.lat, a.lon, a.osm_type, a.osm_id
            FROM addresses a WHERE a.street_key=ANY(%s) AND a.house_key=%s
                AND (%s='' OR a.street_type=%s)
                AND EXISTS (
                    SELECT 1 FROM addresses b WHERE b.house_key=%s
                        AND b.street_key<>a.street_key
                        AND power((a.lat-b.lat)*111200, 2) + power((a.lon-b.lon)*75500, 2) <= 144
                )
            ORDER BY a.street_key=%s DESC, a.priority DESC, a.osm_type, a.osm_id LIMIT 60""",
            (number, street_variants(key), main, street_type, street_type, f"{cross}/{main}", key),
        )

    async def nearby(self, lat: float, lon: float, kind: str = "food", radius_m: int = 1000, limit: int = 5) -> list[dict]:
        require_point(lat, lon)
        if kind != "food":
            self.validate_kind(kind)
        if not 50 <= radius_m <= 20000:
            raise ValueError("Радиус: от 50 до 20 000 метров.")
        kinds = list(FOOD) if kind == "food" else [kind]
        return await self.store.read(
            f"""WITH matches AS (
                SELECT {COLUMNS}, {DISTANCE} AS distance_m FROM places WHERE kind=ANY(%s)
            ) SELECT * FROM matches WHERE distance_m<=%s ORDER BY distance_m, id LIMIT %s""",
            (lat, lat, lon, kinds, radius_m, max(1, min(8, limit))),
        )

    async def nearest(self, lat: float, lon: float, kind: str, shortlist: list[int] | None = None) -> list[dict]:
        require_point(lat, lon)
        if shortlist is not None:
            return await self.store.read(
                f"""SELECT {COLUMNS}, {DISTANCE} AS distance_m FROM places
                WHERE id=ANY(%s) ORDER BY distance_m, id LIMIT 1""", (lat, lat, lon, shortlist),
            )
        self.validate_kind(kind)
        return await self.store.read(
            f"""SELECT {COLUMNS}, {DISTANCE} AS distance_m FROM places
            WHERE kind=%s ORDER BY distance_m, id LIMIT 1""", (lat, lat, lon, kind),
        )

    async def details(self, place_id: int) -> list[dict]:
        return await self.store.read(f"SELECT {COLUMNS} FROM places WHERE id=%s", (place_id,))

    async def search(
        self, query: str, limit: int = 5, *, mode: SearchMode = "hybrid",
        lat: float | None = None, lon: float | None = None, radius_m: int | None = None,
    ) -> list[dict]:
        query = fold(query)[:180]
        if len(query) < 2:
            raise ValueError("Запрос должен содержать не менее двух символов.")
        if lat is not None and lon is not None:
            require_point(lat, lon)
            radius_m = radius_m if radius_m is not None else DEFAULT_FOOD_RADIUS_M
            if not 50 <= radius_m <= 20000:
                raise ValueError("Радиус: от 50 до 20 000 метров.")
        elif lat is not None or lon is not None or radius_m is not None:
            raise ValueError("Для поиска по радиусу нужны широта и долгота.")
        embedding = None
        dish_patterns, cuisine_hints = dish_rule(query)
        focused = mode == "hybrid" and bool(dish_patterns)
        if mode != "lexical":
            semantic_query = query if not cuisine_hints else f"{query}. Кухня: {', '.join(cuisine_hints)}"
            embedding = vector((await self.encoder.encode("query", [semantic_query]))[0])

        distance = DISTANCE if lat is not None else "NULL::integer"
        coordinates = (lat, lat, lon) if lat is not None else ()
        tag_hints = list(cuisine_hints) if mode == "hybrid" else []
        candidates = await self.store.read(
            f"""WITH params AS (SELECT %s::text AS query, %s::text[] AS hints), candidates AS (
              SELECT {COLUMNS}, embedding, {distance} AS distance_m
              FROM places WHERE kind=ANY(%s) AND search_text<>''
            ), signals AS (
              SELECT {COLUMNS}, distance_m,
                greatest(
                  word_similarity(query, replace(lower(coalesce(name, '')), 'ё', 'е')),
                  word_similarity(query, replace(lower(coalesce(brand, '')), 'ё', 'е'))
                ) AS name_match,
                word_similarity(query, replace(lower(coalesce(description, '')), 'ё', 'е')) AS description_match,
                word_similarity(query, replace(lower(coalesce(cuisine, '')), 'ё', 'е')) AS cuisine_match,
                string_to_array(coalesce(cuisine, ''), ', ') && hints AS cuisine_hint,
                1 - (embedding <=> %s::vector) AS semantic
              FROM candidates CROSS JOIN params WHERE (%s::integer IS NULL OR distance_m<=%s)
            ), scored AS (
              SELECT *, greatest(name_match, description_match, cuisine_match) AS lexical FROM signals
            )
            SELECT * FROM scored WHERE (%s AND lexical >= %s) OR semantic>=0.76 OR cuisine_hint
            ORDER BY id""",
            (query, tag_hints, *coordinates, list(FOOD), embedding, radius_m, radius_m,
             mode != "semantic", TEXT_FLOOR),
        )
        lexical = sorted(
            (row for row in candidates if mode != "semantic" and row["lexical"] >= TEXT_FLOOR),
            key=lambda row: (-row["lexical"], row["id"]),
        )[:25]
        semantic = sorted(
            (row for row in candidates if (row["semantic"] or 0) >= 0.76),
            key=lambda row: (-row["semantic"], row["id"]),
        )[:25]
        if semantic:
            best = semantic[0]["semantic"]
            margin = 0.02 if lexical and not cuisine_hints and len(query.split()) == 1 else 0.07
            semantic = [row for row in semantic if row["semantic"] >= best - margin]
        cuisine = {
            row["id"]: next((index for index, tag in enumerate(cuisine_hints)
                             if tag in (row["cuisine"] or "").split(", ")), None)
            for row in candidates if row["cuisine_hint"]
        }
        ranks = {
            "lexical": {row["id"]: i for i, row in enumerate(lexical, 1)},
            "semantic": {row["id"]: i for i, row in enumerate(semantic, 1)},
        }

        def score(row: dict) -> float:
            lexical_rank = ranks["lexical"].get(row["id"])
            semantic_rank = ranks["semantic"].get(row["id"])
            cuisine_rank = cuisine.get(row["id"])
            lexical_score = 1.25 / (15 + lexical_rank) if lexical_rank else 0
            semantic_score = 1 / (15 + semantic_rank) if semantic_rank else 0
            name_bonus = 0.04 if lexical_rank and row["name_match"] >= STRONG_TEXT else 0
            cuisine_bonus = 0.1 / (1 + cuisine_rank) if cuisine_rank is not None else 0
            anonymous_penalty = 0 if row["name"] or row["brand"] else 0.035
            return lexical_score + semantic_score + name_bonus + cuisine_bonus - anonymous_penalty

        def field_match(row: dict, field: str) -> bool:
            similarity = row[f"{field}_match"]
            if not focused:
                return similarity >= TEXT_FLOOR or (field == "cuisine" and row["cuisine_hint"])
            if field == "cuisine":
                return row["cuisine_hint"]
            values = (row["name"], row["brand"]) if field == "name" else (row["description"],)
            return similarity >= STRONG_TEXT or any(
                pattern.search(fold(value)) for value in values if value for pattern in dish_patterns
            )

        def direct_text(row: dict) -> bool:
            if focused:
                return field_match(row, "name") or field_match(row, "description")
            return mode == "hybrid" and max(row["name_match"], row["description_match"]) >= STRONG_TEXT

        def ordering(row: dict) -> tuple:
            direct = direct_text(row)
            distance_m = row["distance_m"] or 0
            return (not direct, distance_m if direct else 0, -score(row), distance_m, row["id"])

        tagged = [row for row in candidates if row["cuisine_hint"]]
        if focused:
            direct = [row for row in candidates if direct_text(row)]
            related = sorted((row for row in tagged if not direct_text(row)), key=ordering)
            # A cuisine tag suggests an alternative, not a match for the dish.
            ranked = sorted(direct, key=ordering) + related[:max(0, 2 - len(direct))]
        else:
            pool = lexical + tagged + semantic
            ranked = sorted({row["id"]: row for row in pool}.values(), key=ordering)
        results = []
        shortlisted = ranked[:max(1, min(8, limit))]
        # Select by evidence, then number the selected places from the origin.
        if lat is not None:
            shortlisted.sort(key=lambda row: (row["distance_m"], row["id"]))
        for row in shortlisted:
            matches = []
            if mode != "semantic":
                for field in ("name", "description", "cuisine"):
                    if field_match(row, field):
                        matches.append(field)
            is_semantic = row["id"] in ranks["semantic"]
            if is_semantic:
                matches.append("semantic")
            results.append({**{key: row[key] for key in COLUMNS.split(", ")}, "distance_m": row["distance_m"],
                            "match": matches[0], "matches": matches, "semantic": is_semantic})
        return results
