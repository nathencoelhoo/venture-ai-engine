"""Allow ``python -m src`` as an alias for the ``venture-ai`` command."""

from src.cli import app

if __name__ == "__main__":
    app()
