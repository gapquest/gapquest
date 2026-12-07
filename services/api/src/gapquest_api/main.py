"""FastAPI app. Run locally with `uv run uvicorn gapquest_api.main:app --reload`."""

from __future__ import annotations

import os
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from gapquest_ml import rank_quests, rank_quests_voi
from pydantic import BaseModel

from .store import QuestStore, get_store

app = FastAPI(
    title="GapQuest API",
    version="0.1.0",
    description="Recommends nearby biodiversity data-gap quests.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("GAPQUEST_CORS_ORIGINS", "*").split(","),
    allow_methods=["GET"],
    allow_headers=["*"],
)


class Quest(BaseModel):
    id: str
    region: str
    species_key: int
    scientific_name: str | None
    common_name: str | None
    taxon_group: str
    lat: float
    lon: float
    gap: float
    psi: float
    p_find: float | None = None
    p_detect: float | None = None
    info_gain: float | None = None
    effort: float
    region_records: int | None
    points: int
    gbif_url: str


class RankedQuest(Quest):
    distance_km: float
    score: float
    why: str


class QuestList(BaseModel):
    region: dict
    generated_at: str
    source: str
    count: int
    ranker: str
    quests: list[RankedQuest]


def _with_links(q: dict) -> dict:
    return {**q, "gbif_url": f"https://www.gbif.org/species/{q['species_key']}"}


Store = Annotated[QuestStore, Depends(get_store)]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/quests", response_model=QuestList)
def list_quests(
    store: Store,
    lat: Annotated[float, Query(ge=-90, le=90)],
    lon: Annotated[float, Query(ge=-180, le=180)],
    radius_km: Annotated[float, Query(gt=0, le=200)] = 25,
    limit: Annotated[int, Query(gt=0, le=200)] = 50,
    groups: Annotated[list[str] | None, Query(description="favourite taxon groups")] = None,
    ranker: Annotated[
        Literal["voi", "weighted"],
        Query(
            description="voi: expected information gain from the learned model (default); "
            "weighted: the original transparent weighted score"
        ),
    ] = "voi",
) -> QuestList:
    meta = store.meta()
    quests = store.all()
    if ranker == "voi" and not all(q.get("p_find") is not None for q in quests):
        ranker = "weighted"  # snapshot built without the learned model
    rank = rank_quests_voi if ranker == "voi" else rank_quests
    ranked = rank(quests, lat, lon, radius_km, groups or (), limit=limit)
    return QuestList(
        region=meta["region"],
        generated_at=meta["generated_at"],
        source=meta["source"],
        count=len(ranked),
        ranker=ranker,
        quests=[RankedQuest(**_with_links(q)) for q in ranked],
    )


@app.get("/v1/quests/{quest_id}", response_model=Quest)
def get_quest(quest_id: str, store: Store) -> Quest:
    q = store.get(quest_id)
    if q is None:
        raise HTTPException(status_code=404, detail="quest not found")
    return Quest(**_with_links(q))
