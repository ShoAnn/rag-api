import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str
    debug: bool
    database_url: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_name=os.getenv("APP_NAME", "rag"),
            debug=os.getenv("DEBUG", "false").lower() in {"1", "true", "yes"},
            database_url=os.getenv("DATABASE_URL") or None,
        )
