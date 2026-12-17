"""Loopback SSE adapter. Only include aggregate counters in health responses."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .broker import Broker, End, Limits, Overloaded
from .budget import Curve
from .bundle import Bundle
from .engine import Options


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    prompt: str = Field(min_length=1, max_length=16384)
    max_tokens: int = Field(default=64, ge=1, le=2048)
    seed: int = Field(default=7, ge=0, le=2**63 - 1)
    mode: Literal["serial", "lookup", "prior", "immediate", "adaptive"] = "adaptive"
    temperature: float = Field(default=0.0, ge=0, le=10)
    width: int = Field(default=12, ge=1, le=64)
    latency_ms: float | None = Field(default=None, gt=0)


def event(name: str, data: dict) -> str:
    return (
        "event: "
        + name
        + "\ndata: "
        + json.dumps(data, allow_nan=False, separators=(",", ":"))
        + "\n\n"
    )


def create_app(bundle: Bundle, curve: Curve | None = None, limits: Limits | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with Broker(bundle.target, bundle.stop, curve, limits or Limits()) as broker:
            app.state.broker = broker
            yield

    app = FastAPI(title="CairnSpec", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Default errors can reflect model prompts or arbitrary JSON keys.
        return JSONResponse({"detail": "invalid inference request"}, status_code=422)

    @app.get("/health")
    def health(request: Request) -> dict:
        return {
            "model": bundle.name,
            "attention": bundle.target.backend,
            "profiled": curve is not None,
            "counters": request.app.state.broker.stats(),
        }

    @app.post("/v1/stream")
    async def stream(payload: Payload, request: Request) -> StreamingResponse:
        broker: Broker = request.app.state.broker
        try:
            ids = await asyncio.to_thread(bundle.encode, payload.prompt)
            options = Options(**payload.model_dump(exclude={"prompt"}), chunk=96)
            ticket = broker.submit(ids, options)
        except ValueError as e:
            raise HTTPException(status_code=422, detail="invalid prompt, limits or profile") from e
        except Overloaded as e:
            raise HTTPException(429, detail="at capacity", headers={"Retry-After": "1"}) from e

        async def channel() -> AsyncIterator[str]:
            history = []
            try:
                yield event("start", {"prompt_tokens": len(ids), "model": bundle.name})
                while not await request.is_disconnected():
                    try:
                        message = await asyncio.to_thread(ticket.read, 0.75)
                    except TimeoutError:
                        yield ": waiting\n\n"
                        continue
                    if isinstance(message, End):
                        yield event("end", asdict(message))
                        return
                    history.extend(message.ids)
                    # Byte-fallback BPE can revise a trailing replacement character.
                    # Send an id delta and a full, replaceable text snapshot.
                    yield event(
                        "block",
                        {
                            "offset": message.offset,
                            "ids": message.ids,
                            "snapshot": bundle.decode(tuple(history)),
                            "verified_rows": message.price,
                            "guard": message.replayed,
                            "verify_ms": message.verify_ms,
                        },
                    )
            finally:
                ticket.cancel()

        return StreamingResponse(
            channel(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app
