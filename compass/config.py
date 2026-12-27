from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def nonempty_env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def fallback_pairs(value: str) -> list[tuple[str, str]]:
    pairs = []
    for item in value.split(",") if value.strip() else ():
        provider, _, model = (part.strip() for part in item.partition("|"))
        if not provider or not model or "|" in model:
            raise ValueError("MODEL_FALLBACKS: ожидается список пар провайдер|модель через запятую")
        pairs.append((provider, model))
    return pairs


@dataclass(frozen=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", "" if os.getenv("PGHOST") else "postgresql://compass:don-compass-local@127.0.0.1:5432/compass"
        ),
        repr=False,
    )
    api_key: str = field(default_factory=lambda: nonempty_env("MODEL_API_KEY", "API_KEY", "OPENAI_API_KEY"), repr=False)
    api_base: str = field(default_factory=lambda: nonempty_env(
        "MODEL_API_BASE", "BASE_URL", "OPENAI_BASE_URL", default="https://polza.ai/api/v1",
    ))
    model: str = field(default_factory=lambda: nonempty_env("MODEL_NAME", "MODEL", default="deepseek/deepseek-v4-flash"))
    provider: str = field(default_factory=lambda: os.getenv("MODEL_PROVIDER", os.getenv("PROVIDER", "")).strip())
    fallbacks: str = field(default_factory=lambda: os.getenv("MODEL_FALLBACKS", ""))
    secure_cookie: bool = field(default_factory=lambda: os.getenv("COOKIE_SECURE", "false").lower() == "true")
    frontend: Path = ROOT / "frontend" / "dist"

    @property
    def model_routes(self) -> tuple[tuple[str, str], ...]:
        return tuple(dict.fromkeys([(self.provider.strip(), self.model), *fallback_pairs(self.fallbacks)]))


EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
EMBEDDING_DIM = 384
FOOD = ("restaurant", "cafe", "fast_food")
SESSION_DAYS = 7
RUN_SECONDS = 90
