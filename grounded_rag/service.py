"""HTTP API (FastAPI).

  uvicorn grounded_rag.service:app --port 8000
  POST /v1/query   {"query": "...", "patient_id": "P-1001"}   -> ServiceResponse JSON
  GET  /v1/schema                                             -> response JSON Schema
  GET  /healthz
If SERVICE_API_KEY is set, requests must send it in the X-API-Key header.
"""

from __future__ import annotations

import logging
import secrets
from functools import lru_cache
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .agent import GroundedQAService
from .config import get_settings
from .schema import ServiceResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(title="Grounded GenAI Micro-Service", version="0.1.0")


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    patient_id: Optional[str] = Field(default=None, pattern=r"^P-\d{4}$")
    prompt_version: Optional[Literal["v1", "v2"]] = None


@lru_cache(maxsize=1)
def get_service() -> GroundedQAService:
    return GroundedQAService()


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = get_settings().service_api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


@app.get("/healthz")
def healthz() -> dict:
    svc = get_service()
    return {"status": "ok", "documents": len(svc.docs), "chunks": len(svc.chunks), "backend": svc.backend}


@app.get("/v1/schema")
def schema() -> dict:
    return ServiceResponse.model_json_schema()


@app.post("/v1/query", response_model=ServiceResponse, dependencies=[Depends(require_api_key)])
def query(req: QueryRequest) -> ServiceResponse:
    try:
        return get_service().answer(req.query, patient_id=req.patient_id, prompt_version=req.prompt_version)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
