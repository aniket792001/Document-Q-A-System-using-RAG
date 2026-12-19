"""Convenience ASGI entrypoint exposing the FastAPI application."""

from src.api.main import app

__all__ = ["app"]
