"""Initialize the PostgreSQL schema required by the served API."""

from .storage import ensure_schema


def main():
    ensure_schema()
    print("PostgreSQL schema is ready.")


if __name__ == "__main__":
    main()
