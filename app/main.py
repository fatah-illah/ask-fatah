"""FastAPI application entry point."""

from fastapi import FastAPI

from app import __version__


def create_app() -> FastAPI:
    app = FastAPI(title="ask-fatah", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Cheap liveness check used to wake the service; never calls Gemini."""
        return {"status": "ok", "version": __version__}

    return app


app = create_app()
