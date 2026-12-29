import asyncio
import json
import os
from http.server import ThreadingHTTPServer
from threading import Thread
from uuid import UUID, uuid4

import httpx
import pytest
from litestar.testing import AsyncTestClient

from compass.addresses import count_nearby_request, house_key, nearby_request, stated_address, street_variants
from compass.agent import ModelUnavailable, ToolTrace, food_answer, make_tools, model_for
from compass.api import create_app
from compass.catalog import SOURCE, snapshot
from compass.config import Settings
from tests.model_fixture import ModelFixture


def test_snapshot_keeps_original_name_and_osm_identity():
    rows = snapshot(SOURCE.read_bytes())
    match = next(row for row in rows if row["osm_id"] == 7215810555)
    assert match["name"] == "Пельмень"
    assert "пельмень" in match["search_text"]
    assert len({row["id"] for row in rows}) == len(rows)


def test_plain_nearby_query_preserves_the_full_housenumber():
    query = nearby_request("Какие заведения рядом с Ворошиловским проспектом, д. 82 / 4?")
    assert query is not None and query.house == "82/4" and query.kind == "food"
    assert nearby_request("Ворошиловский проспект, 82/4") == nearby_request("Ворошиловский проспект, 82 / 4")
    assert nearby_request("Пельмени рядом с Ворошиловским проспектом, 82/4") is None
    assert house_key("82 корп. 4") == "82к4"
    assert house_key("82 / 4") != house_key("82 корп. 4")


def test_explicit_food_location_preserves_building_and_corner_number():
    assert stated_address("чу пельмешек покушать, я на 2 баррикадной дом 4 строение 3") == ("2 баррикадной", "4с3")
    assert stated_address("приехал в центр за ними, теперь я на Ворошиловском проспекте, 16/71") == (
        "Ворошиловском проспекте", "16/71",
    )
    assert house_key("4 стр. 3") == house_key("4 с3") != house_key("4")
    for location in ("я у себя на", "я на"):
        assert stated_address(f"хочу шаурмы поесть, {location} 2-й баррикадной 4с3") == ("2-й баррикадной", "4с3")
    assert "2-я баррикадная" in street_variants("2-й баррикадной")
    parsed, noun, only_24_7 = count_nearby_request(
        "колько аптек в радиусе 5 километров от меня, если я на мильчакова 8а"
    )
    assert (parsed.street, parsed.house, parsed.kind, noun, only_24_7) == (
        "мильчакова", "8а", "pharmacy", "аптек", False,
    )
    parsed, noun, only_24_7 = count_nearby_request("сколько круглосуточных аптек рядом с 2-й баррикадной 4")
    assert (parsed.street, parsed.house, parsed.kind, noun, only_24_7) == (
        "2-й баррикадной", "4", "pharmacy", "аптек", True,
    )
    assert street_variants("большой садовой") == ["большой садовой", "большая садовая"]


def test_settings_accept_course_env_without_shadowing_it_with_empty_values(monkeypatch):
    monkeypatch.setenv("API_KEY", "legacy-test-key")
    monkeypatch.setenv("BASE_URL", "https://legacy.example/v1")
    monkeypatch.setenv("MODEL", "legacy-model")
    monkeypatch.setenv("PROVIDER", "legacy-route")
    monkeypatch.setenv("MODEL_API_KEY", "  ")
    monkeypatch.delenv("MODEL_API_BASE", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.delenv("MODEL_PROVIDER", raising=False)
    legacy = Settings()
    assert (legacy.api_key, legacy.api_base, legacy.model, legacy.provider) == (
        "legacy-test-key", "https://legacy.example/v1", "legacy-model", "legacy-route",
    )
    monkeypatch.setenv("MODEL_API_KEY", "new-test-key")
    monkeypatch.setenv("MODEL_PROVIDER", "")
    current = Settings()
    assert current.api_key == "new-test-key"
    assert current.provider == ""


@pytest.mark.parametrize("provider", ["", "   "])
def test_model_requires_an_explicit_provider(provider):
    with pytest.raises(ModelUnavailable, match="MODEL_PROVIDER"):
        model_for(Settings(api_key="test-key", provider=provider))


@pytest.mark.parametrize(("question", "expected_radius"), [
    ("хочу пельмени я на социалистической 151", 1500),
    ("ищу пельмени в пределах 1,3 км", 1300),
])
async def test_food_results_exclude_generic_nearby_places(question, expected_radius):
    from unittest.mock import AsyncMock

    point = {"street": "Социалистическая улица", "housenumber": "151", "lat": 47.22, "lon": 39.73}
    places = [
        {"id": 3, "name": "Вареничная", "distance_m": 1140, "matches": ["cuisine"], "cuisine": "пельмени и вареники"},
        {"id": 2, "name": "Пельменная", "distance_m": 1280, "matches": ["name"]},
    ]
    catalog = AsyncMock()
    catalog.geocode.return_value = [point]
    catalog.search.return_value = places
    emitted = []
    trace = ToolTrace(lambda kind, data: emitted.append((kind, data)), food_requested=True)
    tools = {tool.__name__: tool for tool in make_tools(catalog, trace, [], question)}

    assert (await tools["geocode"]("Социалистическая", "151"))["ok"]
    assert not (await tools["nearby_at_address"]("Социалистическая", "151"))["ok"]
    catalog.nearby.assert_not_awaited()
    assert (await tools["search_food"]("пельмени"))["ok"]
    catalog.search.assert_awaited_once_with("пельмени", 5, lat=47.22, lon=39.73, radius_m=expected_radius)
    assert [event["places"] for kind, event in emitted if kind == "places"] == [places]
    text = food_answer(*trace.food_search)
    assert f"в радиусе {expected_radius} м" in text
    assert "1. Вареничная — 1140 м · подсказка по кухне" in text
    assert "2. Пельменная — 1280 м · совпадение по названию или описанию" in text
    assert "наличие блюда не подтверждено" in text


def events(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    messages = []
    for frame in response.text.replace("\r\n", "\n").split("\n\n"):
        event = next((line[7:] for line in frame.splitlines() if line.startswith("event: ")), None)
        if event:
            payload = next(line[6:] for line in frame.splitlines() if line.startswith("data: "))
            messages.append((event, json.loads(payload)))
    return messages


async def register(client):
    username = "test_" + uuid4().hex[:12]
    response = await client.post("/api/register", json={"username": username, "password": "test-password-123"})
    assert response.status_code == 200, response.text
    cookie = response.headers["set-cookie"]
    assert all(flag in cookie.lower() for flag in ("httponly", "samesite=lax"))
    return username, {"Cookie": f"compass_session={response.cookies['compass_session']}"}


@pytest.mark.skipif(not os.getenv("COMPASS_TEST_DSN"), reason="Set COMPASS_TEST_DSN to an isolated PostgreSQL with pgvector")
async def test_real_adk_stream_context_and_tenant_isolation():
    model_server = ThreadingHTTPServer(("127.0.0.1", 0), ModelFixture)
    thread = Thread(target=model_server.serve_forever, daemon=True)
    thread.start()
    settings = Settings(
        database_url=os.environ["COMPASS_TEST_DSN"], api_key="fixture-key",
        api_base=f"http://127.0.0.1:{model_server.server_port}/v1", model="test-model", provider="test-route",
    )
    try:
        async with AsyncTestClient(app=create_app(settings), cookies=None) as admin:
            async with asyncio.timeout(240):
                while True:
                    status = (await admin.get("/api/status")).json()
                    if status["catalog"] != "indexing":
                        break
                    await asyncio.sleep(.2)
            assert status["catalog"] == "ready", status
            assert status["indexed_count"] > 500
            assert status["address_count"] > 90000

            transport = httpx.ASGITransport(app=admin.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as a, \
                       httpx.AsyncClient(transport=transport, base_url="http://testserver") as b:
                user_a, auth_a = await register(a)
                _, auth_b = await register(b)
                assert (await a.get("/api/me", headers=auth_a)).json() == {"username": user_a}
                assert (await a.post("/api/conversations", headers={**auth_a, "Origin": "https://example.org"})).status_code == 403
                path = "/api/conversations"
                chat_a = (await a.post(path, headers=auth_a)).json()["id"]
                chat_b = (await b.post(path, headers=auth_b)).json()["id"]
                assert (await b.get(f"{path}/{chat_a}", headers=auth_b)).status_code == 404
                assert (await b.post(f"{path}/{chat_a}/ask", headers=auth_b, json={"question": "пельмени"})).status_code == 404
                assert [chat["id"] for chat in (await b.get(path, headers=auth_b)).json()] == [chat_b]
                response_a, response_b = await asyncio.gather(
                    a.post(f"{path}/{chat_a}/ask", headers=auth_a, json={"question": "пельмени"}),
                    b.post(f"{path}/{chat_b}/ask", headers=auth_b, json={"question": "хинкали и хачапури"}),
                )
                first = events(response_a)
                assert [kind for kind, _ in first] == ["status", "status", "tool_start", "tool_end", "places", "final"], first
                assert first[2][1]["tool"] == "search_food"
                assert first[5][1]["turn"]["usage"] == {"input_tokens": 80, "output_tokens": 30}
                cards = first[-1][1]["turn"]["places"]
                assert cards[0]["name"] == "Пельмень", cards
                assert events(response_b)[-1][1]["turn"]["question"] == "хинкали и хачапури"

                follow_up = events(await a.post(f"{path}/{chat_a}/ask", headers=auth_a, json={"question": "А второй?"}))
                assert follow_up[2][1]["tool"] == "place_details"
                assert follow_up[-1][1]["turn"]["places"][0]["id"] == cards[1]["id"]
                assert len((await a.get(f"{path}/{chat_a}", headers=auth_a)).json()["turns"]) == 2

                nearby = events(await a.post(f"{path}/{chat_a}/ask", headers=auth_a, json={
                    "question": "Какие заведения рядом с Ворошиловским проспектом, д. 82 / 4?",
                }))
                assert [payload["tool"] for kind, payload in nearby if kind == "tool_start"] == ["geocode", "nearby_places"]
                nearby_turn = nearby[-1][1]["turn"]
                assert "Ворошиловский проспект, 82/4" in nearby_turn["answer"]
                assert nearby_turn["usage"] == {"input_tokens": 0, "output_tokens": 0}
                distances = [place["distance_m"] for place in nearby_turn["places"]]
                assert len(distances) == 5 and distances == sorted(distances) and distances[-1] <= 1000
                supplies = events(await a.post(f"{path}/{chat_a}/ask", headers=auth_a, json={
                    "question": "нужны бахилы, я на 47.218578, 39.633486",
                }))
                assert supplies[-1][0] == "final"
                turn = supplies[-1][1]["turn"]
                assert turn["places"] and all(place["kind"] == "pharmacy" for place in turn["places"])
                assert "Наличие бахил в этих аптеках не подтверждено" in turn["answer"]
                assert turn["usage"] == {"input_tokens": 0, "output_tokens": 0}
                assert [payload["tool"] for kind, payload in supplies if kind == "tool_start"] == ["nearby_places"]
                catalog = admin.app.state.catalog
                point, = await catalog.geocode("Ворошиловский проспект", "82/4")
                pharmacy, = await catalog.nearest(point["lat"], point["lon"], "pharmacy")
                assert pharmacy["distance_m"] >= 0
                count = events(await a.post(f"{path}/{chat_a}/ask", headers=auth_a, json={
                    "question": "колько аптек в радиусе 5 километров от меня, если я на мильчакова 8а",
                }))
                assert count[-1][0] == "final"
                counted = count[-1][1]["turn"]
                assert "5000 м" in counted["answer"] and "аптек: 79" in counted["answer"]
                assert counted["usage"]["input_tokens"] == 0
                assert [payload["tool"] for kind, payload in count if kind == "tool_start"] == [
                    "geocode", "count_places",
                ]
                for question, radius, total in (
                    ("сколько круглосуточных аптек рядом с 2-й баррикадной 4", 1000, 2),
                    ("сколько круглосуточных аптек в радиусе 5 км от меня, если я на Мильчакова 8А", 5000, 4),
                ):
                    count = events(await a.post(f"{path}/{chat_a}/ask", headers=auth_a, json={"question": question}))
                    assert count[-1][0] == "final"
                    turn = count[-1][1]["turn"]
                    assert f"{radius} м" in turn["answer"] and f"круглосуточных аптек: {total}" in turn["answer"]
                    assert turn["usage"] == {"input_tokens": 0, "output_tokens": 0}
                food = await catalog.search("пельмени", mode="lexical", lat=point["lat"], lon=point["lon"], radius_m=1500)
                assert food and all(place["distance_m"] <= 1500 for place in food)

                chat = (await a.post(path, headers=auth_a)).json()["id"]
                request_path = f"{path}/{chat}/ask"
                outskirts = events(await a.post(request_path, headers=auth_a, json={
                    "question": "чу пельмешек покушать, я на 2 баррикадной дом 4 строение 3",
                }))
                assert outskirts[-1][0] == "final"
                first_turn = outskirts[-1][1]["turn"]
                assert "2-я Баррикадная улица, 4 с3" in first_turn["answer"]
                assert "подходящих совпадений нет" in first_turn["answer"]
                assert first_turn["usage"]["input_tokens"] == 0

                center = events(await a.post(request_path, headers=auth_a, json={
                    "question": "приехал в центр за ними, теперь я на Ворошиловском проспекте, 16/71",
                }))
                assert center[-1][0] == "final"
                current_turn = center[-1][1]["turn"]
                assert "пельмени" in current_turn["answer"] and "Ворошиловский проспект, 16/71" in current_turn["answer"]
                assert "Баррикадная" not in current_turn["answer"]
                assert current_turn["places"] and all(row["distance_m"] <= 1500 for row in current_turn["places"])
                assert current_turn["usage"] == {"input_tokens": 0, "output_tokens": 0}
                assert [payload["tool"] for kind, payload in center if kind == "tool_start"] == [
                    "geocode", "search_food",
                ]
                assert not await catalog.geocode("Ворошиловский проспект", "16/998")
                for location in ("я у себя на", "я на"):
                    address_check = events(await a.post(request_path, headers=auth_a, json={
                        "question": f"хочу шаурмы поесть, {location} 2-й баррикадной 4с3",
                    }))
                    assert address_check[-1][0] == "final"
                    turn = address_check[-1][1]["turn"]
                    assert "2-я Баррикадная улица, 4 с3" in turn["answer"]
                    assert turn["usage"] == {"input_tokens": 0, "output_tokens": 0}
                    assert [payload["tool"] for kind, payload in address_check if kind == "tool_start"] == [
                        "geocode", "search_food",
                    ]
                assert (await a.delete(f"{path}/{chat}", headers=auth_a)).status_code == 200

                screenshot_origin, = await catalog.geocode("улица Текучёва", "145")
                shawarma = await catalog.search("шаурма", lat=screenshot_origin["lat"], lon=screenshot_origin["lon"], limit=8)
                assert shawarma[0]["name"] == "Шаурма Маркет"
                assert {"name", "cuisine"} <= set(shawarma[0]["matches"])
                assert not any("Булкинъ" in (row["name"] or "") for row in shawarma)

                chat = (await a.post(path, headers=auth_a)).json()["id"]
                ordered = events(await a.post(f"{path}/{chat}/ask", headers=auth_a, json={
                    "question": "айди шарму, я на Большая Садовая улица, 69/47",
                }))
                assert ordered[-1][0] == "final"
                turn = ordered[-1][1]["turn"]
                distances = [place["distance_m"] for place in turn["places"]]
                assert len(distances) >= 2 and distances == sorted(distances) and distances[-1] <= 1500
                assert turn["usage"] == {"input_tokens": 0, "output_tokens": 0}
                for number, place in enumerate(turn["places"], 1):
                    assert f"{number}. {place['name']} — {place['distance_m']} м" in turn["answer"]
                assert [payload["places"] for kind, payload in ordered if kind == "places"][-1] == turn["places"]
                conversational = events(await a.post(f"{path}/{chat}/ask", headers=auth_a, json={
                    "question": "хочу хинкали, я на Большой Садовой, 69/47",
                }))
                assert conversational[-1][0] == "final"
                turn = conversational[-1][1]["turn"]
                assert "Большая Садовая улица, 69/47" in turn["answer"]
                assert turn["places"] and all(place["distance_m"] <= 1500 for place in turn["places"])
                assert turn["usage"] == {"input_tokens": 0, "output_tokens": 0}
                assert [payload["tool"] for kind, payload in conversational if kind == "tool_start"] == [
                    "geocode", "search_food",
                ]
                assert not await catalog.geocode("Большой Садовой", "69/998")
                assert (await a.delete(f"{path}/{chat}", headers=auth_a)).status_code == 200
                rolls = await catalog.search("роллы", limit=5)
                description_match = next(row for row in rolls if row["name"] == "Силла" and row["description"])
                assert description_match["matches"][0] == "description"
                assert all(row["match"] in {"name", "description"} for row in rolls)
                tagged = await catalog.search("хинкали и хачапури")
                assert tagged and all(row["match"] == "cuisine" for row in tagged)

                missing = events(await a.post(f"{path}/{chat_a}/ask", headers=auth_a, json={
                    "question": "Ворошиловский проспект, 82/998",
                }))
                assert missing[-1][0] == "final"
                assert "82/998» не найден" in missing[-1][1]["turn"]["answer"]
                assert missing[-1][1]["turn"]["places"] == []

                repeated = events(await a.post(f"{path}/{chat_a}/ask", headers=auth_a, json={
                    "question": "Проверка повтора геокодирования",
                }))
                assert repeated[-1][0] == "final"
                assert "99998» не найден" in repeated[-1][1]["turn"]["answer"]
                assert [data["tool"] for kind, data in repeated if kind == "tool_start"] == ["geocode"]

                # Simultaneous requests in the same conversation cannot insert two turns.
                duplicates = await asyncio.gather(*(
                    a.post(f"{path}/{chat_a}/ask", headers=auth_a, json={"question": "пельмени"}) for _ in range(2)
                ))
                terminal = [events(response)[-1] for response in duplicates]
                assert sorted(kind for kind, _ in terminal) == ["error", "final"]
                assert next(data for kind, data in terminal if kind == "error")["code"] == "busy"

                assert (await b.delete(f"{path}/{chat_a}", headers=auth_b)).status_code == 404
                assert (await a.delete(f"{path}/{chat_a}", headers={**auth_a, "Origin": "https://example.org"})).status_code == 403
                store = admin.app.state.store
                owner = await store.account(user_a)
                run_id = uuid4()
                assert await store.claim(UUID(chat_a), owner["id"], run_id)
                assert (await a.delete(f"{path}/{chat_a}", headers=auth_a)).status_code == 409
                await store.release(UUID(chat_a), run_id)
                assert (await a.get(f"{path}/{chat_a}", headers=auth_a)).json()["turns"]
                assert (await a.delete(f"{path}/{chat_a}", headers=auth_a)).json() == {"ok": True}
                assert await store.one("SELECT id FROM turns WHERE conversation_id=%s", (UUID(chat_a),)) is None
                assert (await a.get(f"{path}/{chat_a}", headers=auth_a)).status_code == 404
                assert (await a.delete(f"{path}/{chat_a}", headers=auth_a)).status_code == 404
                assert (await a.get(path, headers=auth_a)).json() == []
                assert (await b.get(f"{path}/{chat_b}", headers=auth_b)).json()["turns"]
                await a.post("/api/logout", headers=auth_a)
                assert (await a.get("/api/me", headers=auth_a)).status_code == 401
                assert (await a.delete(f"{path}/{chat_b}")).status_code == 401

                # The quick-login button issues independent sessions, not a shared demo account.
                assert (await a.post("/api/demo-login", headers={"Origin": "https://example.org"})).status_code == 403
                guest_a = await a.post("/api/demo-login")
                guest_b = await b.post("/api/demo-login")
                assert guest_a.status_code == guest_b.status_code == 200
                assert guest_a.json()["username"] != guest_b.json()["username"]
                assert (await a.get(path)).json() == (await b.get(path)).json() == []
                demo_chat = (await a.post(path)).json()["id"]
                assert (await b.get(f"{path}/{demo_chat}")).status_code == 404
    finally:
        await asyncio.to_thread(model_server.shutdown)
        model_server.server_close()
        thread.join(timeout=3)


@pytest.mark.parametrize("unavailable", [True, False])
async def test_fallback_is_explicit_and_stays_on_successful_route(monkeypatch, unavailable):
    from types import SimpleNamespace

    from google.adk.models.lite_llm import LiteLLMClient
    from litellm.exceptions import AuthenticationError, ServiceUnavailableError

    requests = []
    error = ServiceUnavailableError if unavailable else AuthenticationError

    async def send(self, model, messages, tools, **kwargs):
        routing = kwargs["extra_body"]["provider"]
        provider, = routing["only"]
        assert routing["order"] == [provider] and routing["allow_fallbacks"] is False
        requests.append((provider, model))
        if provider == "primary/route":
            raise error("test failure", llm_provider="openai", model=model)
        return SimpleNamespace(provider=provider)

    monkeypatch.setattr(LiteLLMClient, "acompletion", send)
    model = model_for(Settings(
        api_key="fixture-key", provider="primary/route", model="primary/model",
        fallbacks="backup/route|backup/model,primary/route|primary/model",
    ))
    client = model.llm_client
    if unavailable:
        assert (await client.acompletion(model.model, [], None)).provider == "backup/route"
        assert (await client.acompletion(model.model, [], None)).provider == "backup/route"
        assert requests == [
            ("primary/route", "openai/primary/model"),
            ("backup/route", "openai/backup/model"),
            ("backup/route", "openai/backup/model"),
        ]
    else:
        with pytest.raises(AuthenticationError):
            await client.acompletion(model.model, [], None)
        assert requests == [("primary/route", "openai/primary/model")]


@pytest.mark.parametrize(("reported", "accepted"), [
    ("StreamLake", True), ("streamlake/fp8", True), (None, True),
    ("streamlake/other", False), ("DeepInfra", False),
])
async def test_provider_display_name_is_allowed_but_a_different_route_is_rejected(monkeypatch, reported, accepted):
    from types import SimpleNamespace

    from google.adk.models.lite_llm import LiteLLMClient

    async def send(self, **kwargs):
        assert kwargs["extra_body"]["provider"] == {
            "only": ["streamlake/fp8"], "order": ["streamlake/fp8"], "allow_fallbacks": False,
        }
        return SimpleNamespace(provider=reported)

    monkeypatch.setattr(LiteLLMClient, "acompletion", send)
    model = model_for(Settings(api_key="fixture-key", provider="streamlake/fp8", fallbacks=""))
    if accepted:
        assert (await model.llm_client.acompletion(model.model, [], None)).provider == reported
    else:
        with pytest.raises(ValueError, match="другого провайдера"):
            await model.llm_client.acompletion(model.model, [], None)
