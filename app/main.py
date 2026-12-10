"""Night Watch: the real-time rule engine API (GET /health, POST /decide)."""
import json

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .session import Store
from .validation import ValidationError, validate_event

app = FastAPI(title="Night Watch")
store = Store()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request):
    raw = await request.body()
    try:
        ev = json.loads(raw)
    except Exception:
        return JSONResponse({"error": "MALFORMED_JSON"}, status_code=400)
    if not isinstance(ev, dict):
        return JSONResponse({"error": "MALFORMED_JSON"}, status_code=400)
    try:
        t = validate_event(ev, store.sessions)
    except ValidationError as e:
        return JSONResponse({"error": e.code}, status_code=e.status)
    status, body = await store.handle(ev, t)
    return JSONResponse(body, status_code=status)
