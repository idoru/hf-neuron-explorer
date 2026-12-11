"""Public Neuronary lookups and browser-reviewed contribution drafts."""

import json
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

PUBLIC_API = "https://mcczbdcymyhzfputyqcr.supabase.co/functions/v1/api"
IDENTIFIER = r"^[a-zA-Z0-9_-]{1,160}$"
OPERATIONS = {
    "publish": ("POST", "/recipes", {"model", "name", "neurons"}),
    "update": ("PATCH", "/recipes/{id}", set()),
    "comment": ("POST", "/recipes/{id}/comments", {"body"}),
    "reproduce": ("POST", "/recipes/{id}/reproductions", {"output", "result"}),
    "vote": ("POST", "/recipes/{id}/vote", {"value"}),
    "interpret": (
        "POST",
        "/interpretations",
        {"model", "layer", "neuron", "text", "confidence"},
    ),
    "readouts": ("POST", "/readouts", {"model", "layer", "neuron", "fields"}),
}


class Contribution(BaseModel):
    operation: Literal[
        "publish", "update", "comment", "reproduce", "vote", "interpret", "readouts"
    ]
    recipe_id: str | None = Field(default=None, pattern=IDENTIFIER)
    payload: dict

    def preview(self, validate):
        method, route, required = OPERATIONS[self.operation]
        if ("{id}" in route) != bool(self.recipe_id):
            raise ValueError("Provide the recipe ID only for an existing recipe")
        if not self.payload or required - self.payload.keys():
            raise ValueError("Missing required contribution fields")
        if len(json.dumps(self.payload, ensure_ascii=False, allow_nan=False)) > 100_000:
            raise ValueError("Contribution exceeds 100,000 characters")
        if self.operation in ("readouts", "interpret"):
            validate(self.payload["layer"], self.payload["neuron"])
        for row in self.payload.get("neurons", []):
            validate(row["layer"], row["neuron"])
        return {
            "operation": self.operation,
            "method": method,
            "path": route.format(id=self.recipe_id),
            "body": self.payload,
        }


def public_get(path, **params):
    try:
        with httpx.Client(timeout=20, follow_redirects=False) as client:
            response = client.get(
                PUBLIC_API + path,
                params={k: v for k, v in params.items() if v is not None},
            )
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as ex:
        status = ex.response.status_code
        raise HTTPException(
            status if 400 <= status <= 599 else 502, "Public Neuronary lookup failed"
        ) from ex
    except (httpx.RequestError, ValueError) as ex:
        raise HTTPException(502, "Public Neuronary service unavailable") from ex


def recipe_router(validate):
    router = APIRouter(prefix="/api/neuronary")

    @router.get("/recipes")
    def search(
        q: str | None = Query(None, max_length=200),
        tag: str | None = Query(None, max_length=100),
        author: str | None = Query(None, max_length=100),
        sort: Literal["top", "new", "hot"] = "top",
        limit: int = Query(20, ge=1, le=50),
    ):
        return public_get(
            "/recipes", q=q, tag=tag, author=author, sort=sort, limit=limit
        )

    @router.get("/recipe")
    def recipe(id: str = Query(pattern=IDENTIFIER)):
        return public_get("/recipes/" + id)

    @router.get("/neuron/{layer}/{neuron}")
    def neuron(
        layer: int, neuron: int, model: str = Query(min_length=1, max_length=200)
    ):
        validate(layer, neuron)
        return public_get(f"/neurons/L{layer}N{neuron}", model=model)

    return router
