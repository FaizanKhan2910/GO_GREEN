"""Structured API errors."""

from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse


class APIError(Exception):
    """Application error with a machine-readable code."""

    def __init__(self, code: str, message: str, status: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def error_payload(code: str, message: str) -> dict[str, object]:
    """Create the standard structured error payload."""
    return {"error": {"code": code, "message": message, "request_id": str(uuid4())}}


async def api_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Convert APIError instances to JSON responses."""
    if isinstance(exc, APIError):
        return JSONResponse(status_code=exc.status, content=error_payload(exc.code, exc.message))
    return JSONResponse(status_code=500, content=error_payload("INTERNAL", "Internal server error"))
