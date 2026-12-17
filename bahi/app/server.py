"""Bahi's local web app: drop invoices in, review flagged fields, fix them, export for GST.

    python -m bahi.app.server                # Q8_0 model (default)
    python -m bahi.app.server --model q4     # smaller Q4_K_M model for low-memory Macs

Serves on http://127.0.0.1:8000 only. Privacy safeguards:
- the app and its llama.cpp server listen on 127.0.0.1, never on the network;
- the Host header must be localhost/127.0.0.1 (stops DNS-rebinding pages from reading the API);
- every request that changes something must carry `X-Bahi: 1`. A web page on another site can't add that header
  without a CORS pre-flight, which this app never approves, so other sites can't upload, edit or delete;
- uploaded pages live in data/app/<session>/ and are deleted on "Clear all" and when the app stops.
"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bahi.app import export
from bahi.app.engine import Engine
from bahi.gstin import STATES

STATIC = Path(__file__).parent / "static"
MODELS = {"q8": "models/gguf/bahi-lora-r16-Q8_0.gguf", "q4": "models/gguf/bahi-lora-r16-Q4_K_M.gguf"}
MMPROJ = "models/gguf/mmproj-bahi-F16.gguf"


class Edit(BaseModel):
    values: dict
    reviewed: bool | None = None


def hardened_app(title: str) -> FastAPI:
    """A FastAPI app with the localhost safeguards described above (shared with the redaction tool)."""
    app = FastAPI(title=title, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def require_app_header(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-bahi") != "1":
            return JSONResponse({"detail": "Missing X-Bahi header"}, status_code=403)
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store"  # invoice data should not sit in the browser cache
        resp.headers["X-Content-Type-Options"] = "nosniff"
        return resp

    return app


def create_app(engine: Engine, model_label: str = "") -> FastAPI:
    app = hardened_app("Bahi")

    def doc_or_404(doc_id: str):
        doc = engine.get(doc_id)
        if doc is None:
            raise HTTPException(404, "No such document")
        return doc

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/info")
    def info():
        return {"model": model_label, "session_dir": str(engine.dir), "states": STATES}

    @app.post("/api/docs")
    async def upload(files: list[UploadFile] = File(...)):
        return [engine.add(f.filename or "upload", await f.read()).public() for f in files]

    @app.get("/api/docs")
    def list_docs():
        return [d.public() for d in engine.list()]

    @app.get("/api/docs/{doc_id}")
    def get_doc(doc_id: str):
        return doc_or_404(doc_id).public()

    @app.get("/api/docs/{doc_id}/image")
    def image(doc_id: str):
        doc_or_404(doc_id)
        p = engine.image_path(doc_id)
        if not p.exists():
            raise HTTPException(404, "No image")
        return FileResponse(p, media_type="image/png")

    @app.put("/api/docs/{doc_id}")
    def edit(doc_id: str, body: Edit):
        doc_or_404(doc_id)
        try:
            return engine.update(doc_id, body.values, body.reviewed).public()
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @app.delete("/api/docs/{doc_id}")
    def delete(doc_id: str):
        doc_or_404(doc_id)
        engine.delete(doc_id)
        return {"ok": True}

    @app.post("/api/clear")
    def clear():
        engine.clear()
        return {"ok": True}

    @app.get("/api/export.{fmt}")
    def export_file(fmt: str, kind: str = "purchase"):
        if kind not in ("purchase", "sales") or fmt not in ("csv", "xlsx"):
            raise HTTPException(400, "kind must be purchase|sales and format csv|xlsx")
        docs = [d.public() for d in engine.list()]
        name = f"bahi-{'purchase-register-2B' if kind == 'purchase' else 'gstr1-b2b'}.{fmt}"
        if fmt == "csv":
            return Response(export.to_csv(docs, kind), media_type="text/csv; charset=utf-8",
                            headers={"Content-Disposition": f'attachment; filename="{name}"'})
        return Response(export.to_xlsx(docs, kind),
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


PIDFILE = Path("runs/app-llama-server.pid")


def stop_stale_server(pidfile: Path) -> None:
    """If an earlier app instance was killed outright, its llama-server child lives on (holding ~4 GB). Stop it, but
    only if that pid is still a Bahi llama-server: pids get reused, and we must never signal an unrelated process."""
    import os
    import subprocess

    try:
        pid = int(pidfile.read_text())
    except (OSError, ValueError):
        pidfile.unlink(missing_ok=True)
        return
    cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
    if "llama-server" in cmd and "bahi-lora" in cmd:
        os.kill(pid, signal.SIGTERM)
    pidfile.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="q8")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    import uvicorn

    from bahi.gguf_runtime import LlamaServer

    # Uvicorn shuts down on SIGTERM and then re-raises it. Turned into an exit, the cleanup below still runs.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    model = Path(MODELS[a.model])
    if not model.exists():
        raise SystemExit(f"{model} not found. Build it with `make quantize`.")
    Path("runs").mkdir(exist_ok=True)
    stop_stale_server(PIDFILE)
    with LlamaServer(model, MMPROJ, log="runs/app-llama-server.log") as srv:
        PIDFILE.write_text(str(srv.proc.pid))
        engine = Engine(lambda img, prompt, schema: srv.extract(img, prompt=prompt, json_schema=schema))
        app = create_app(engine, f"{model.stem} (llama.cpp, local)")
        print(f"Bahi is running offline at http://127.0.0.1:{a.port}  (model: {model.name})", flush=True)
        try:
            uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
        finally:
            engine.close()
            PIDFILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
