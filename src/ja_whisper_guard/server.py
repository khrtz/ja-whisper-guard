"""HTTP server (FastAPI). Needs the ``[server]`` extra plus the engine extras.

    ja-whisper-guard-server            # or: python -m ja_whisper_guard.server

Environment variables: ``JWG_HOST`` (127.0.0.1), ``JWG_PORT`` (8790), ``JWG_ENGINE`` (fw-large-v3-int8),
``JWG_MODEL`` (model id or path override), ``JWG_MODE`` (hybrid), ``JWG_DEVICE`` (cuda), ``JWG_ROOT`` (when set,
only files under this folder are accepted).

- ``GET /health`` -> 200 ``{"ok": true, "model": ...}`` or 503 while the model loads (or failed to load)
- ``POST /transcribe`` ``{"path": "<absolute path>", "debug": false}`` -> :meth:`Result.to_dict`.
  Errors are ``{"error": "..."}`` with 400 (bad request), 403 (outside JWG_ROOT), 404 (no file),
  422 (not decodable audio), 503 (model not ready), 500 (other). One file at a time.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .audio import AudioError

log = logging.getLogger("ja_whisper_guard")


class TranscribeIn(BaseModel):
    path: str
    debug: bool = False


def _config_from_env():
    from .pipeline import Config

    return Config(engine=os.environ.get("JWG_ENGINE", "fw-large-v3-int8"), model=os.environ.get("JWG_MODEL") or None,
                  mode=os.environ.get("JWG_MODE", "hybrid"), device=os.environ.get("JWG_DEVICE", "cuda"))


def create_app(transcriber=None, root: str | None = None) -> FastAPI:
    """Pass a ``Transcriber`` to use it (tests); otherwise the model is loaded once at startup from the environment."""
    state: dict[str, Any] = {"t": transcriber, "error": None}
    allowed_root = root if root is not None else os.environ.get("JWG_ROOT")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["t"] is None:
            from .pipeline import Transcriber

            try:
                state["t"] = await run_in_threadpool(lambda: Transcriber(_config_from_env()))
            except Exception as e:  # report the reason on /health
                log.exception("failed to load the model")
                state["error"] = f"{type(e).__name__}: {e}"
        yield

    app = FastAPI(title="ja-whisper-guard", lifespan=lifespan)

    def err(status: int, msg: str) -> JSONResponse:
        return JSONResponse({"error": msg}, status_code=status)

    @app.get("/health")
    async def health():
        t = state["t"]
        if t is None:
            return JSONResponse({"ok": False, "model": None, "error": state["error"] or "loading"}, status_code=503)
        return {"ok": True, "model": t.model_name}

    @app.post("/transcribe")
    async def transcribe(body: TranscribeIn):
        t = state["t"]
        if t is None:
            return err(503, state["error"] or "the model is loading")
        p = Path(body.path)
        if not p.is_absolute():
            return err(400, "path must be absolute")
        if allowed_root:
            try:
                p.resolve().relative_to(Path(allowed_root).resolve())
            except ValueError:
                return err(403, "path is outside JWG_ROOT")
        if not p.is_file():
            return err(404, "file not found")
        try:
            res = await run_in_threadpool(t.transcribe, p)
        except AudioError as e:
            return err(422, f"could not decode audio: {e}")
        except Exception as e:
            log.exception("transcription failed")
            return err(500, f"transcription failed: {type(e).__name__}")
        return res.to_dict(debug=body.debug)

    @app.exception_handler(RequestValidationError)
    async def _validation(_req: Request, _exc: RequestValidationError):
        return err(400, 'invalid JSON body (send {"path": string})')

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    host = os.environ.get("JWG_HOST", "127.0.0.1")
    port = int(os.environ.get("JWG_PORT", "8790"))
    uvicorn.run(create_app(), host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
