from rag.config import Settings


def main() -> None:
    settings = Settings.from_env()
    print(f"Hello from {settings.app_name}")


if __name__ == "__main__":
    main()
