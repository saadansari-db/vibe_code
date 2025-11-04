import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, validator

load_dotenv(override=False)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("excuse-gen-app")

DATABRICKS_ENDPOINT_URL = os.getenv(
    "DATABRICKS_ENDPOINT_URL",
    "http://127.0.0.1:8001/mock-databricks"
)
DATABRICKS_API_TOKEN = os.getenv("DATABRICKS_API_TOKEN", "")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

METRICS = {
    "requests_total": 0,
    "requests_inflight": 0,
    "requests_errors_total": 0,
    "llm_calls_total": 0,
    "llm_errors_total": 0,
    "startup_timestamp_seconds": int(datetime.utcnow().timestamp()),
}

app = FastAPI(title="Excuse Email Draft Tool", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    METRICS["requests_total"] += 1
    METRICS["requests_inflight"] += 1
    start = datetime.utcnow()

    try:
        hdrs = {
            "host": request.headers.get("host"),
            "x-forwarded-for": request.headers.get("x-forwarded-for"),
            "x-request-id": request.headers.get("x-request-id"),
            "user-agent": request.headers.get("user-agent"),
        }
        logger.info("REQ %s %s headers=%s", request.method, request.url.path, hdrs)
        response = await call_next(request)
        ms = (datetime.utcnow() - start).total_seconds() * 1000
        logger.info("RES %s %s status=%s %.2fms", request.method, request.url.path, response.status_code, ms)
        return response
    except Exception as e:
        METRICS["requests_errors_total"] += 1
        logger.exception("Unhandled error for %s %s: %s", request.method, request.url.path, e)
        return JSONResponse({"success": False, "error": "Internal server error"}, status_code=500)
    finally:
        METRICS["requests_inflight"] = max(0, METRICS["requests_inflight"] - 1)


ALLOWED_CATEGORIES = [
    "Running Late", "Missed Meeting", "Deadline", "WFH/OOO", "Social", "Travel"
]
ALLOWED_TONES = ["Sincere", "Playful", "Corporate"]

class GenerateExcuseRequest(BaseModel):
    category: str = Field(..., description="Excuse category")
    tone: str = Field(..., description="Desired tone")
    seriousness: int = Field(..., ge=1, le=5, description="1 very silly -> 5 serious")
    recipient_name: str = Field(..., min_length=1)
    sender_name: str = Field(..., min_length=1)
    eta_when: str = Field(..., min_length=1)

    @validator("category")
    def validate_category(cls, v: str) -> str:
        if v not in ALLOWED_CATEGORIES:
            raise ValueError(f"category must be one of {ALLOWED_CATEGORIES}")
        return v

    @validator("tone")
    def validate_tone(cls, v: str) -> str:
        if v not in ALLOWED_TONES:
            raise ValueError(f"tone must be one of {ALLOWED_TONES}")
        return v


class GenerateExcuseResponse(BaseModel):
    subject: Optional[str] = None
    body: Optional[str] = None
    success: bool = True
    error: Optional[str] = None


def resolve_index_path() -> Optional[Path]:
    candidates = [
        Path(__file__).resolve().parent.parent / "public" / "index.html",
        Path.cwd() / "public" / "index.html",
        Path("/app/public/index.html"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def redact_token(token: str) -> str:
    if not token:
        return ""
    if len(token) <= 8:
        return "****"
    return token[:4] + "****" + token[-4:]


def build_prompt(payload: GenerateExcuseRequest) -> str:
    seriousness_map = {
        1: "very silly, humorous, lighthearted",
        2: "casually playful, friendly",
        3: "balanced, polite, slightly formal",
        4: "professional, respectful, formal",
        5: "very serious, concise, formal",
    }
    seriousness_desc = seriousness_map.get(payload.seriousness, "balanced, polite")

    return (
        "You are an assistant that drafts concise, well-structured email excuses.\n"
        "Return JSON ONLY with keys: subject, body. No extra text.\n"
        "Structure the email as: greeting -> apology/excuse -> reason -> next step -> sign-off.\n"
        f"Context:\n"
        f"- Category: {payload.category}\n"
        f"- Tone: {payload.tone}\n"
        f"- Seriousness: {payload.seriousness} ({seriousness_desc})\n"
        f"- Recipient Name: {payload.recipient_name}\n"
        f"- Sender Name: {payload.sender_name}\n"
        f"- ETA/When: {payload.eta_when}\n"
        "Constraints:\n"
        "- Subject: short and informative.\n"
        "- Body: 2-5 short paragraphs, include sender name in sign-off.\n"
        "- Output valid JSON: {\"subject\": \"...\", \"body\": \"...\"}\n"
    )


async def call_databricks_llm(prompt: str) -> Tuple[bool, Any, Optional[str]]:
    headers = {"Content-Type": "application/json"}
    if DATABRICKS_API_TOKEN:
        headers["Authorization"] = f"Bearer {DATABRICKS_API_TOKEN}"

    payload_candidates = [
        {"messages": [{"role": "user", "content": prompt}]},
        {"input": prompt},
        {"inputs": [{"role": "user", "content": prompt}]},
    ]

    timeout = httpx.Timeout(30.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        METRICS["llm_calls_total"] += 1
        last_err = None
        for body in payload_candidates:
            try:
                resp = await client.post(DATABRICKS_ENDPOINT_URL, headers=headers, json=body)
                if 200 <= resp.status_code < 300:
                    try:
                        data = resp.json()
                    except Exception:
                        data = {"text": resp.text}
                    return True, data, None
                else:
                    last_err = f"status={resp.status_code} body={resp.text[:500]}"
            except Exception as e:
                last_err = str(e)
                await asyncio.sleep(0.2)
        METRICS["llm_errors_total"] += 1
        return False, None, last_err


def parse_llm_json(data: Any) -> Optional[Dict[str, str]]:
    possible_texts = []

    try:
        if isinstance(data, dict):
            if "choices" in data and data["choices"]:
                choice = data["choices"][0]
                if isinstance(choice, dict):
                    if "message" in choice and "content" in choice["message"]:
                        possible_texts.append(choice["message"]["content"])
                    if "text" in choice:
                        possible_texts.append(choice["text"])
            if "outputs" in data and data["outputs"]:
                out = data["outputs"][0]
                if isinstance(out, dict) and "text" in out:
                    possible_texts.append(out["text"])
            if "predictions" in data and data["predictions"]:
                pred = data["predictions"][0]
                if isinstance(pred, dict) and "text" in pred:
                    possible_texts.append(pred["text"])
                elif isinstance(pred, str):
                    possible_texts.append(pred)
            if "result" in data:
                possible_texts.append(data["result"])
            if "text" in data:
                possible_texts.append(data["text"])
    except Exception:
        pass

    for t in possible_texts:
        if isinstance(t, str):
            t_str = t.strip()
            if t_str.startswith("{") and t_str.endswith("}"):
                try:
                    obj = json.loads(t_str)
                    if "subject" in obj and "body" in obj:
                        return {"subject": str(obj["subject"]), "body": str(obj["body"])}
                except Exception:
                    continue

    if isinstance(data, dict) and "subject" in data and "body" in data:
        return {"subject": str(data["subject"]), "body": str(data["body"])}

    for t in possible_texts:
        if isinstance(t, str) and t.strip():
            text = t.strip()
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            subject = None
            body = text
            if lines:
                first = lines[0]
                if first.lower().startswith("subject:"):
                    subject = first.split(":", 1)[1].strip() or "Excuse Email"
                    body = "\n".join(lines[1:]).strip() or text
                elif len(first) <= 80:
                    subject = first
                    body = "\n".join(lines[1:]).strip() or text
            return {"subject": subject or "Excuse Email", "body": body}

    return None


@app.post("/api/generate-excuse", response_model=GenerateExcuseResponse)
async def generate_excuse(payload: GenerateExcuseRequest) -> GenerateExcuseResponse:
    prompt = build_prompt(payload)
    ok, raw, err = await call_databricks_llm(prompt)
    if not ok:
        logger.error("LLM call failed: %s", err)
        return GenerateExcuseResponse(success=False, error=f"LLM call failed: {err}")

    parsed = parse_llm_json(raw)
    if parsed:
        return GenerateExcuseResponse(subject=parsed["subject"], body=parsed["body"], success=True)

    try:
        text = raw if isinstance(raw, str) else json.dumps(raw)[:2000]
    except Exception:
        text = str(raw)[:2000]
    return GenerateExcuseResponse(
        subject="Excuse Email",
        body=text or "Sorry, I could not parse a response.",
        success=True,
    )


@app.get("/health")
@app.get("/healthz")
@app.get("/ready")
@app.get("/ping")
async def health() -> Dict[str, Any]:
    return {"status": "ok", "time": datetime.utcnow().isoformat() + "Z"}


@app.get("/metrics")
async def metrics() -> Response:
    lines = [
        "# HELP app_requests_total Total HTTP requests.",
        "# TYPE app_requests_total counter",
        f"app_requests_total {METRICS['requests_total']}",
        "# HELP app_requests_inflight In-flight HTTP requests.",
        "# TYPE app_requests_inflight gauge",
        f"app_requests_inflight {METRICS['requests_inflight']}",
        "# HELP app_requests_errors_total Total HTTP request errors.",
        "# TYPE app_requests_errors_total counter",
        f"app_requests_errors_total {METRICS['requests_errors_total']}",
        "# HELP app_llm_calls_total Total LLM calls.",
        "# TYPE app_llm_calls_total counter",
        f"app_llm_calls_total {METRICS['llm_calls_total']}",
        "# HELP app_llm_errors_total Total LLM errors.",
        "# TYPE app_llm_errors_total counter",
        f"app_llm_errors_total {METRICS['llm_errors_total']}",
        "# HELP app_startup_timestamp_seconds App startup time.",
        "# TYPE app_startup_timestamp_seconds gauge",
        f"app_startup_timestamp_seconds {METRICS['startup_timestamp_seconds']}",
    ]
    return PlainTextResponse("\n".join(lines), media_type="text/plain; version=0.0.4")


@app.get("/debug")
async def debug() -> Dict[str, Any]:
    idx = resolve_index_path()
    return {
        "endpoint_url": DATABRICKS_ENDPOINT_URL,
        "has_token": bool(DATABRICKS_API_TOKEN),
        "token_preview": redact_token(DATABRICKS_API_TOKEN),
        "host": HOST,
        "port": PORT,
        "index_html_exists": bool(idx),
        "index_html_path": str(idx) if idx else None,
        "cwd": str(Path.cwd()),
        "time": datetime.utcnow().isoformat() + "Z",
    }


@app.get("/", response_class=HTMLResponse)
async def serve_root() -> Response:
    idx = resolve_index_path()
    if not idx:
        logger.error("public/index.html not found.")
        return HTMLResponse(
            "<h1>Excuse Email Draft Tool</h1><p>public/index.html not found.</p>",
            status_code=500,
        )
    return HTMLResponse(idx.read_text(encoding="utf-8"))


@app.get("/{full_path:path}", response_class=HTMLResponse)
async def serve_spa(full_path: str, request: Request) -> Response:
    if full_path.startswith(("api/", "metrics", "health", "healthz", "ready", "ping", "debug")):
        return JSONResponse({"error": "Not Found"}, status_code=404)
    if request.method != "GET":
        return JSONResponse({"error": "Not Found"}, status_code=404)
    return await serve_root()


