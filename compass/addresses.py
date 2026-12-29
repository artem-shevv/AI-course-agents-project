"Normalize exact housenumbers and maintain the offline OpenStreetMap address index."
import asyncio
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
import re

from .config import ROOT
from .store import Store

SOURCE = ROOT / "data" / "rostov_addresses.json.gz"
COURSE_SOURCE = ROOT / "data" / "rostov_poi.json"
STREET_TYPES = {
    "ул": "улица", "улица": "улица", "улице": "улица", "улицы": "улица", "улицей": "улица",
    "пр": "проспект", "пр-т": "проспект", "пр-кт": "проспект", "проспект": "проспект",
    "проспекта": "проспект", "проспекте": "проспект", "проспекту": "проспект", "проспектом": "проспект",
    "пер": "переулок", "переулок": "переулок", "переулке": "переулок", "переулка": "переулок", "переулком": "переулок",
    "б-р": "бульвар", "бульвар": "бульвар", "бульваре": "бульвар",
    "пл": "площадь", "площадь": "площадь", "площади": "площадь",
    "ш": "шоссе", "шоссе": "шоссе", "пр-д": "проезд", "проезд": "проезд",
    "наб": "набережная", "набережная": "набережная", "набережной": "набережная",
}
STREET_WORD = re.compile(r"[а-яa-z0-9]+(?:-[а-яa-z0-9]+)*")
HOUSE = re.compile(
    r"(?:\s+|,\s*)(?:(?:д(?:ом)?\.?)\s*)?"
    r"(\d+[а-яa-z]?(?:\s*[/\-]\s*\d+[а-яa-z]?|[\s,]*(?:к(?:орп(?:ус)?)?\.?|с(?:тр(?:оение)?)?\.?)\s*\d+[а-яa-z]?)?)$",
    re.I,
)
LOCATION = re.compile(
    r"\b(?:(?:я\s+(?:сейчас\s+)?|нахожусь\s+)(?:у\s+себя\s+)?(?:на|у|в)|рядом\s+с|возле|около)\s+",
    re.I,
)
NEARBY_PREFIX = re.compile(
    r"^(?:(?:найди(?:те)?|покажи(?:те)?|подскажи(?:те)?|где|как(?:ие|ая|ой|ое|ую)|что|есть|"
    r"находится|находятся|ближайш\w*|рядом|возле|около|по|адрес(?:у|ом)?|с|к|у|от|на|в|"
    r"мест[ао]?|заведени\w*|кафе|ресторан\w*|аптек\w*|супермаркет\w*|банки?|и)[\s,:]+)+",
    re.I,
)
COUNT_NEARBY = re.compile(
    r"^\s*с?колько\s+(?P<only_24_7>круглосуточн\w*\s+)?(?P<noun>\w+)\s+"
    r"(?:(?=рядом\s+с\b)|в\s+радиусе\s+\d{1,5}(?:[.,]\d{1,3})?\s*"
    r"(?:км|километр\w*|метр\w*|м)\b(?:\s+от\s+меня)?[\s,]*(?:если\s+)?(?=(?:я|нахожусь)\b))",
    re.I,
)
CATEGORIES = {
    "pharmacy": re.compile(r"\bаптек\w*", re.I),
    "cafe": re.compile(r"\bкафе\b", re.I),
    "restaurant": re.compile(r"\bресторан\w*", re.I),
    "supermarket": re.compile(r"\bсупермаркет\w*", re.I),
    "bank": re.compile(r"\bбанк?\b", re.I),
}


def street_parts(value: str) -> tuple[str, str]:
    words = STREET_WORD.findall(value.casefold().replace("ё", "е").replace("–", "-"))
    if words and words[0] in STREET_TYPES:
        return " ".join(words[1:]), STREET_TYPES[words[0]]
    if words and words[-1] in STREET_TYPES:
        return " ".join(words[:-1]), STREET_TYPES[words[-1]]
    return " ".join(words), ""


def street_variants(key: str) -> list[str]:
    variants = [key]
    for suffix, replacement in (("ского", "ский"), ("скому", "ский"), ("ском", "ский"),
                                ("ским", "ский"), ("ской", "ская"), ("ной", "ная")):
        if key.endswith(suffix):
            variants.append(key[:-len(suffix)] + replacement)
            break
    if key.endswith(("ой", "ней")):
        # A multi-word street name may have several inflected adjectives.
        feminine = re.sub(
            r"(?<=[а-я])(?:ней|ой)(?= |$)",
            lambda match: "няя" if match.group() == "ней" else "ая",
            key,
        )
        if feminine not in variants:
            variants.append(feminine)
    ordinal = re.match(r"^(\d+)(?:-й)? ", key)
    if ordinal:
        # «2 Баррикадная» and «2-й Баррикадной» may refer to «2-я Баррикадная».
        variants.extend(f"{ordinal.group(1)}-я {entry[ordinal.end():]}" for entry in variants[:])
    return variants


def house_key(value: str) -> str:
    value = value.strip().casefold().replace("–", "-")
    value = re.sub(r"^(?:дом\s+|д\.\s*|д\s+)", "", value)
    value = re.sub(r"[\s,]+", "", value)
    value = re.sub(r"корп(?:ус)?\.?|к\.", "к", value)
    return re.sub(r"(?<=\d)с(?:тр(?:оение)?)?\.?(?=\d)", "с", value)


@dataclass(frozen=True)
class NearbyRequest:
    street: str
    house: str
    kind: str


def stated_address(question: str) -> tuple[str, str] | None:
    """Read an explicit location at the end of a conversational food request."""
    tail = question.strip().rstrip(".?!")
    markers = list(LOCATION.finditer(tail))
    if not markers:
        return None
    address = tail[markers[-1].end():].strip(" ,")
    house = HOUSE.search(address)
    if not house:
        return None
    street = address[:house.start()].strip(" ,")
    key, _ = street_parts(street)
    if not key or len(key.split()) > 4 or re.search(r"[^\w\s.-]", street):
        return None
    return street, house_key(house.group(1))


def count_nearby_request(question: str) -> tuple[NearbyRequest, str, bool] | None:
    prefix = COUNT_NEARBY.match(question)
    if not prefix:
        return None
    noun = prefix.group("noun").lower()
    kind = next((name for name, pattern in CATEGORIES.items() if pattern.fullmatch(noun)), None)
    address = stated_address(question[prefix.end():])
    if not address or not kind:
        return None
    return NearbyRequest(*address, kind), noun, bool(prefix.group("only_24_7"))


def nearby_request(question: str) -> NearbyRequest | None:
    """Only route an explicit address with a plain nearby request; ADK handles everything else."""
    query = re.sub(r",?\s+(?:в\s+)?ростов(?:е)?-на-дону\s*$", "", question.strip().rstrip(".?!"), flags=re.I)
    house = HOUSE.search(query)
    if not house:
        return None
    before_house = query[:house.start()].strip(" ,")
    prefix = NEARBY_PREFIX.match(before_house)
    street = before_house[prefix.end():] if prefix else before_house
    key, street_type = street_parts(street)
    if not street_type or not key or len(key.split()) > 4 or re.search(r"[^\w\s.-]", street):
        return None
    # A bare complete address is also accepted; don't mistake a regular prose question for a street name.
    if not prefix and re.search(r"\b(?:найди\w*|где|ищу|покажи\w*|пельмен\w*|рядом|сколько|работа\w*)\b", street, re.I):
        return None
    if prefix and not re.search(r"\b(?:рядом|возле|около|адрес\w*|заведени\w*|мест[ао]?|кафе|рестораны?|аптек\w*|супермаркет\w*|банки?)\b", prefix.group(), re.I):
        return None
    kinds = [kind for kind, pattern in CATEGORIES.items() if prefix and pattern.search(prefix.group())]
    kind = kinds[0] if len(kinds) == 1 else "food"
    return NearbyRequest(street, house_key(house.group(1)), kind)


def address_rows(raw: bytes, course_raw: bytes) -> list[tuple]:
    payload = json.loads(gzip.decompress(raw))
    result = []
    known_addresses = set()
    known_objects = set()
    for osm_type, osm_id, street, house, lat, lon, priority in payload["addresses"]:
        key, kind = street_parts(street)
        number = house_key(house)
        if key and number:
            result.append((osm_type, osm_id, street, house, key, kind, number, lat, lon, priority))
            known_addresses.add((key, kind, number))
            known_objects.add((osm_type, osm_id))

    # Keep addresses from course places if they are absent from the newer address layer.
    for item in json.loads(course_raw)["elements"]:
        tags = item.get("tags", {})
        street, house = tags.get("addr:street"), tags.get("addr:housenumber")
        point = item.get("center", item)
        identity = item["type"], item["id"]
        if not street or not house or "lat" not in point or "lon" not in point or identity in known_objects:
            continue
        key, kind = street_parts(street)
        number = house_key(house)
        if key and number and (key, kind, number) not in known_addresses:
            result.append((*identity, street, house, key, kind, number, point["lat"], point["lon"], -1))
            known_objects.add(identity)
    return result


async def index_addresses(store: Store) -> int:
    raw, course_raw = await asyncio.to_thread(lambda: (SOURCE.read_bytes(), COURSE_SOURCE.read_bytes()))
    fingerprint = sha256(b"v3:" + raw + course_raw).hexdigest()
    async with store.pool.connection() as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(512842)")
            current = await (await conn.execute("SELECT fingerprint, address_count FROM address_dataset WHERE singleton")).fetchone()
            if current and current["fingerprint"] == fingerprint:
                return current["address_count"]
            rows = await asyncio.to_thread(address_rows, raw, course_raw)
            await conn.execute("TRUNCATE addresses")
            async with conn.cursor().copy(
                """COPY addresses (osm_type, osm_id, street, housenumber, street_key, street_type,
                house_key, lat, lon, priority) FROM STDIN"""
            ) as copy:
                for row in rows:
                    await copy.write_row(row)
            await conn.execute(
                """INSERT INTO address_dataset VALUES (true, %s, %s)
                ON CONFLICT (singleton) DO UPDATE SET fingerprint=excluded.fingerprint,
                address_count=excluded.address_count""",
                (fingerprint, len(rows)),
            )
            return len(rows)
