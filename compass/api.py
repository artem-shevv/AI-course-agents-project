import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
import json
import logging
import re
import secrets
from time import monotonic
from uuid import UUID, uuid4

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from litestar import Litestar, Request, delete, get, post
from litestar.datastructures import Cookie, State
from litestar.exceptions import HTTPException
from litestar.response import File, Response, ServerSentEvent, ServerSentEventMessage
from litestar.static_files import create_static_files_router
from litellm.exceptions import ServiceUnavailableError
from pydantic import BaseModel, Field

from .addresses import index_addresses
from .agent import ModelUnavailable, ask_agent, model_for
from .catalog import Catalog, Encoder, index_snapshot
from .config import RUN_SECONDS, SESSION_DAYS, Settings
from .store import Store

COOKIE = "compass_session"
LOG = logging.getLogger(__name__)
PASSWORDS = PasswordHasher()
USERNAME = re.compile(r"[a-z0-9][a-z0-9_.-]{2,31}")


class Credentials(BaseModel):
    username: str = Field(max_length=32)
    password: str = Field(max_length=128)


class Question(BaseModel):
    question: str = Field(max_length=1600)
    selected_place: int | None = Field(default=None, gt=0, le=9_007_199_254_740_991)


def fail(status: int, detail: str):
    raise HTTPException(status_code=status, detail=detail)


def same_origin(request: Request):
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site") == "cross-site":
        fail(403, "Этот запрос должен идти со страницы приложения.")
    if origin and origin != f"{request.url.scheme}://{request.headers.get('host', '')}":
        fail(403, "Этот запрос должен идти со страницы приложения.")


def session_digest(request: Request) -> str | None:
    token = request.cookies.get(COOKIE, "")
    return sha256(token.encode()).hexdigest() if token else None


async def require_user(request: Request) -> dict:
    digest = session_digest(request)
    user = await request.app.state.store.get_user(digest) if digest else None
    if not user:
        fail(401, "Войдите, чтобы продолжить.")
    return user


def protect_auth(request: Request):
    now = monotonic()
    hits = request.app.state.auth_hits
    # Prune expired clients when new attempts arrive; the demo runs one application process.
    for address in tuple(hits):
        bucket = hits[address]
        while bucket and now - bucket[0] >= 60:
            bucket.popleft()
        if not bucket:
            del hits[address]
    address = request.client.host if request.client else "local"
    if len(hits[address]) >= 12:
        fail(429, "Слишком много попыток. Попробуйте через минуту.")
    hits[address].append(now)


async def issue_session(request: Request, user: dict) -> Response:
    token = secrets.token_urlsafe(32)
    await request.app.state.store.start_session(user["id"], sha256(token.encode()).hexdigest(), session_digest(request))
    return Response(
        {"username": user["username"]}, status_code=200,
        cookies=[Cookie(
            key=COOKIE, value=token, httponly=True, secure=request.app.state.settings.secure_cookie,
            samesite="lax", max_age=SESSION_DAYS * 86400, path="/",
        )],
    )


@post("/api/register")
async def register(data: Credentials, request: Request) -> Response:
    same_origin(request)
    protect_auth(request)
    username = data.username.strip().lower()
    if not USERNAME.fullmatch(username):
        fail(400, "Логин: от 3 до 32 символов, латиница, цифры, точка, дефис или подчёркивание.")
    if len(data.password) < 10:
        fail(400, "Пароль должен содержать не менее 10 символов.")
    async with request.app.state.auth_slots:
        password_hash = await asyncio.to_thread(PASSWORDS.hash, data.password)
    user = await request.app.state.store.create_account(username, password_hash)
    if not user:
        fail(409, "Этот логин уже занят.")
    return await issue_session(request, user)


@post("/api/login")
async def login(data: Credentials, request: Request) -> Response:
    same_origin(request)
    protect_auth(request)
    user = await request.app.state.store.account(data.username.strip().lower())
    password_hash = user["password_hash"] if user else request.app.state.dummy_hash
    async with request.app.state.auth_slots:
        try:
            await asyncio.to_thread(PASSWORDS.verify, password_hash, data.password)
        except VerifyMismatchError:
            fail(401, "Неверный логин или пароль.")
    if not user:
        fail(401, "Неверный логин или пароль.")
    return await issue_session(request, user)


@post("/api/demo-login", status_code=200)
async def demo_login(request: Request) -> Response:
    same_origin(request)
    protect_auth(request)
    state = request.app.state
    # The generated login is longer than the password login accepts; the cookie is the only credential.
    user = await state.store.create_account("demo_" + uuid4().hex, state.dummy_hash)
    if user is None:
        fail(503, "Не удалось открыть демо. Попробуйте ещё раз.")
    return await issue_session(request, user)


@post("/api/logout", status_code=200)
async def logout(request: Request) -> Response:
    same_origin(request)
    digest = session_digest(request)
    if digest:
        await request.app.state.store.end_session(digest)
    return Response(
        {"ok": True},
        cookies=[Cookie(key=COOKIE, value="", path="/", max_age=0, httponly=True,
                        secure=request.app.state.settings.secure_cookie, samesite="lax")],
    )


@get("/api/me")
async def me(request: Request) -> dict:
    user = await require_user(request)
    return {"username": user["username"]}


@get("/api/status")
async def status(request: Request) -> dict:
    state = request.app.state
    return {"catalog": state.catalog_status, "agent": state.agent_available, **state.catalog_counts}


@get("/api/conversations")
async def list_conversations(request: Request) -> list[dict]:
    user = await require_user(request)
    return await request.app.state.store.conversations(user["id"])


@post("/api/conversations")
async def new_conversation(request: Request) -> dict:
    same_origin(request)
    user = await require_user(request)
    return await request.app.state.store.create_conversation(user["id"])


@get("/api/conversations/{conversation_id:uuid}")
async def get_conversation(conversation_id: UUID, request: Request) -> dict:
    user = await require_user(request)
    store = request.app.state.store
    conversation = await store.conversation(conversation_id, user["id"])
    if not conversation:
        fail(404, "Диалог не найден.")
    return {"conversation": conversation, "turns": await store.turns(conversation_id, user["id"])}


@delete("/api/conversations/{conversation_id:uuid}", status_code=200)
async def remove_conversation(conversation_id: UUID, request: Request) -> dict:
    same_origin(request)
    user = await require_user(request)
    store = request.app.state.store
    if await store.delete_conversation(conversation_id, user["id"]):
        return {"ok": True}
    if not await store.conversation(conversation_id, user["id"]):
        fail(404, "Диалог не найден.")
    fail(409, "В этом диалоге ещё обрабатывается запрос. Остановите его или дождитесь ответа.")


def sse(event: str, data: dict) -> ServerSentEventMessage:
    return ServerSentEventMessage(event=event, data=json.dumps(data, ensure_ascii=False, default=str))


async def stream_turn(state: State, conversation_id: UUID, user_id: UUID, data: Question, question: str):
    if state.catalog_status != "ready":
        message = (
            "Каталог ещё готовится. Попробуйте отправить вопрос чуть позже."
            if state.catalog_status == "indexing"
            else "Каталог сейчас недоступен. Не удалось подготовить индекс мест."
        )
        yield sse("error", {"code": "catalog_unavailable", "message": message})
        return

    run_id = uuid4()
    if not await state.store.claim(conversation_id, user_id, run_id):
        if await state.store.conversation(conversation_id, user_id):
            yield sse("error", {"message": "В этом диалоге уже обрабатывается запрос.", "code": "busy"})
        else:
            yield sse("error", {"message": "Диалог не найден.", "code": "not_found"})
        return

    queue: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()

    def emit(event: str, payload: dict):
        queue.put_nowait((event, payload))

    async def produce():
        try:
            async with asyncio.timeout(RUN_SECONDS):
                async with state.agent_slots:
                    history = await state.store.turns(conversation_id, user_id, limit=20)
                    model = state.model
                    if model is None and state.agent_available:
                        model = model_for(state.settings, emit)
                    result = await ask_agent(model, state.catalog, user_id, question, history, data.selected_place, emit)
                    turn = await state.store.finish(conversation_id, run_id, question, result)
            emit("final", {"turn": turn})
        except ModelUnavailable:
            message = (
                "Провайдер модели не указан. Запрос к модели не отправлен."
                if state.settings.api_key and not state.settings.provider
                else "Модель чата не подключена."
            )
            emit("error", {
                "code": "model_unconfigured",
                "message": message + " Поиск рядом с точным адресом доступен.",
            })
        except ServiceUnavailableError:
            LOG.warning("Model service unavailable for agent run %s", run_id)
            emit("error", {
                "code": "model_unavailable",
                "message": "Пары модели и провайдера из настроек недоступны. Можно отправить точный адрес.",
            })
        except TimeoutError:
            emit("error", {"code": "timeout", "message": "Поиск занял слишком много времени. Попробуйте ещё раз."})
        except Exception as exc:
            LOG.warning("Agent run %s failed: %s", run_id, type(exc).__name__)
            emit("error", {"code": "agent", "message": "Агент не завершил запрос. Повторите его чуть позже."})
        finally:
            await state.store.release(conversation_id, run_id)

    task = asyncio.create_task(produce())
    terminal = False
    try:
        yield sse("status", {"label": "Вопрос принят"})
        while True:
            try:
                event, payload = await asyncio.wait_for(queue.get(), timeout=12)
            except TimeoutError:
                yield ServerSentEventMessage(comment="ping", data=None)
                continue
            terminal = event in {"final", "error"}
            yield sse(event, payload)
            if terminal:
                break
    finally:
        if not terminal and not task.done():
            # On disconnect we stop unnecessary model work. Release happens in the producer's finally.
            if not task.cancelling():
                task.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.shield(task)


@post("/api/conversations/{conversation_id:uuid}/ask", status_code=200)
async def ask(conversation_id: UUID, data: Question, request: Request) -> ServerSentEvent:
    same_origin(request)
    user = await require_user(request)
    question = data.question.strip()
    if not question:
        fail(400, "Введите вопрос.")
    state = request.app.state
    if not await state.store.conversation(conversation_id, user["id"]):
        fail(404, "Диалог не найден.")
    return ServerSentEvent(
        stream_turn(state, conversation_id, user["id"], data, question),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def create_app(settings: Settings | None = None, *, model=None, encoder=None) -> Litestar:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: Litestar):
        state = app.state
        state.settings = settings
        state.store = Store(settings.database_url)
        await state.store.open()
        state.encoder = encoder or Encoder()
        state.catalog = Catalog(state.store, state.encoder)
        state.model = model
        state.agent_available = model is not None or bool(settings.api_key and settings.provider)
        state.auth_hits = defaultdict(deque)
        state.auth_slots = asyncio.Semaphore(3)
        state.agent_slots = asyncio.Semaphore(6)
        state.dummy_hash = await asyncio.to_thread(PASSWORDS.hash, secrets.token_urlsafe(32))
        state.catalog_status, state.catalog_counts = "indexing", {}

        async def prepare():
            try:
                row, address_count = await asyncio.gather(
                    index_snapshot(state.store, state.encoder), index_addresses(state.store),
                )
                state.catalog_counts = {k: row[k] for k in ("place_count", "indexed_count")}
                state.catalog_counts["address_count"] = address_count
                state.catalog_status = "ready"
            except Exception:
                LOG.exception("Could not index OpenStreetMap snapshot")
                state.catalog_status = "failed"

        preparation = asyncio.create_task(prepare())
        try:
            yield
        finally:
            preparation.cancel()
            with suppress(asyncio.CancelledError):
                await preparation
            state.encoder.close()
            await state.store.pool.close()

    @get("/", include_in_schema=False)
    async def frontend() -> File:
        index = settings.frontend / "index.html"
        if not index.is_file():
            fail(503, "Интерфейс не собран. Запустите MVP через Docker Compose.")
        return File(index, media_type="text/html", content_disposition_type="inline")

    routes = [frontend, status, me, register, login, demo_login, logout,
              list_conversations, new_conversation, get_conversation, remove_conversation, ask]
    assets = settings.frontend / "assets"
    if assets.is_dir():
        routes.append(create_static_files_router(path="/assets", directories=[assets], name="assets", include_in_schema=False))
    return Litestar(routes, lifespan=[lifespan], request_max_body_size=8192, openapi_config=None)


app = create_app()
