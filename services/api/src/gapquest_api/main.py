"""FastAPI app. Run locally with `uv run uvicorn gapquest_api.main:app --reload`."""

from __future__ import annotations

import os
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from gapquest_ml import TYPICAL_DETECT, haversine_km, rank_quests, rank_quests_voi
from gapquest_ml.voi import posterior_after_miss, presence_from_find
from pydantic import BaseModel, Field

from .reports import ON_SITE_KM, DuplicateReport, ReportStore, get_report_store
from .store import QuestStore, get_store

app = FastAPI(
    title="GapQuest API",
    version="0.1.0",
    description="Recommends nearby biodiversity data-gap quests.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("GAPQUEST_CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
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
    # On-site "searched, not found" reports so far; each one lowers P(present).
    misses: int = 0
    # Chance the species lives in the cell, after those reports (VOI ranker only).
    p_present: float | None = None


class ReportIn(BaseModel):
    quest_id: str
    outcome: Literal["found", "not_found"]
    minutes: int = Field(ge=1, le=600, description="minutes spent searching")
    # Where the person is now: used to check they searched on site, never stored.
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    client_id: str = Field(
        min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$", description="random install id"
    )


class ReportOut(BaseModel):
    id: str
    on_site: bool
    distance_m: int | None
    counted: bool
    message: str
    p_present_before: float | None = None
    p_present_after: float | None = None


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
Reports = Annotated[ReportStore, Depends(get_report_store)]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/regions")
def list_regions(store: Store) -> list[dict]:
    """Regions with quests: slug, name and bounding box."""
    return store.regions()


@app.get("/v1/quests", response_model=QuestList)
def list_quests(
    store: Store,
    reports: Reports,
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
    region = store.pick(lat, lon)  # the region containing the person, or the nearest
    meta = region.meta()
    done = reports.by_quest()
    # A species found on site fills the gap: drop the quest. Misses lower P(present).
    quests = [
        {**q, "misses": done.get(q["id"], {}).get("not_found", 0)}
        for q in region.all()
        if not done.get(q["id"], {}).get("found")
    ]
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


@app.post("/v1/reports", response_model=ReportOut, status_code=201)
def add_report(body: ReportIn, store: Store, reports: Reports) -> ReportOut:
    """Record "found it" or "searched, not found" for a quest."""
    q = store.get(body.quest_id)
    if q is None:
        raise HTTPException(status_code=404, detail="quest not found")
    distance_km = (
        haversine_km(body.lat, body.lon, q["lat"], q["lon"])
        if body.lat is not None and body.lon is not None
        else None
    )
    on_site = distance_km is not None and distance_km <= ON_SITE_KM
    _, cx, cy, _ = q["id"].split(":")
    before = reports.by_quest().get(q["id"], {}).get("not_found", 0)
    try:
        saved = reports.add(
            {
                "quest_id": q["id"],
                "region": q["region"],
                "species_key": q["species_key"],
                "cx": int(cx),
                "cy": int(cy),
                "outcome": body.outcome,
                "minutes": body.minutes,
                "distance_m": None if distance_km is None else round(distance_km * 1000),
                "on_site": int(on_site),
                "client_id": body.client_id,
            }
        )
    except DuplicateReport:
        raise HTTPException(
            status_code=409, detail="you already reported this quest in the last hour"
        ) from None

    out = ReportOut(
        id=saved["id"],
        on_site=on_site,
        distance_m=saved["distance_m"],
        counted=on_site,
        message="",
    )
    if not on_site:
        out.message = (
            "Saved. It does not change the quest yet: reports count when made within "
            f"{ON_SITE_KM:g} km of the quest."
        )
    elif body.outcome == "found":
        out.message = "Found! This gap is filled. Please add your photo to iNaturalist."
    else:
        out.message = "Thanks. A search that finds nothing is data too."
        if q.get("p_find") is not None:
            p_detect = float(q.get("p_detect") or TYPICAL_DETECT)
            p = presence_from_find(float(q["p_find"]), p_detect)
            for _ in range(before):
                p = posterior_after_miss(p, p_detect)
            out.p_present_before = round(p, 4)
            out.p_present_after = round(posterior_after_miss(p, p_detect), 4)
    return out
