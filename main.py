"""
main.py - FastAPI application entry point.

Exposes a single POST endpoint /classify that:
    1. Accepts an email body
    2. Masks PII/PCI using regex + NER (no LLMs)
    3. Classifies the masked email
    4. Returns the original email, masked entities, masked email, and category
"""

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from models import load_model
from utils import mask_pii

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Application lifespan: pre-load model on startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model once at startup to avoid cold-start latency."""
    logger.info("Loading classification model...")
    load_model()
    logger.info("Model ready.")
    yield


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Email Classification & PII Masking API",
    description=(
        "Classifies support emails into Incident / Request / Change / Problem "
        "after masking PII/PCI entities."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class EmailRequest(BaseModel):
    input_email_body: str


class MaskedEntity(BaseModel):
    position: List[int]
    classification: str
    entity: str


class ClassifyResponse(BaseModel):
    input_email_body: str
    list_of_masked_entities: List[Dict[str, Any]]
    masked_email: str
    category_of_the_email: str


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post("/classify", response_model=ClassifyResponse)
def classify_email(request: EmailRequest) -> ClassifyResponse:
    """
    Classify a support email.

    - **input_email_body**: raw email string (may contain PII).

    Returns the masked email, detected PII entities, and predicted category.
    """
    email_body = request.input_email_body.strip()
    if not email_body:
        raise HTTPException(
            status_code=400, detail="input_email_body must not be empty."
        )

    # Step 1: Mask PII
    masked_email, entities = mask_pii(email_body)

    # Step 2: Classify the masked email
    from models import predict  # noqa: PLC0415
    category = predict(masked_email)

    return ClassifyResponse(
        input_email_body=email_body,
        list_of_masked_entities=entities,
        masked_email=masked_email,
        category_of_the_email=category,
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check() -> Dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}
