"""FastAPI app. Run locally with `uv run uvicorn gapquest_api.main:app --reload`."""

from __future__ import annotations

import logging
import os
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from gapquest_ml import (
    TYPICAL_DETECT,
    haversine_km,
    rank_quests,
    rank_quests_learned,
    rank_quests_voi,
    team_draft,
)
from gapquest_ml.voi import posterior_after_miss, presence_from_find
from gapquest_ml.voi_ranking import voi_candidates
from pydantic import BaseModel, Field

from .events import EventStore, get_event_store
from .experiments import Experiment, active, arms_for, list_rng
from .reports import (
    ON_SITE_KM,
    DuplicateReport,
    ObservationTaken,
    ReportStore,
    get_report_store,
)
from .store import QuestStore, RegionQuests, get_store

log = logging.getLogger(__name__)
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
    # A plain habitat reason, e.g. "Good habitat: mostly forest, like most places it
    # has been recorded". Null unless the served model uses habitat and it is true.
    habitat_note: str | None = None


class RankedQuest(Quest):
    distance_km: float
    score: float
    why: str
    # On-site "searched, not found" reports so far; each one lowers P(present).
    misses: int = 0
    # Chance the species lives in the cell, after those reports (VOI ranker only).
    p_present: float | None = None
    # In an interleaved list (an experiment): the ranker that picked this quest.
    team: str | None = None
    # Coordination (an experiment): how many other people hold this quest now.
    holders: int | None = None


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
    # False: the person is not taking part in the study; the API logs no event.
    research: bool = True


class ReportOut(BaseModel):
    id: str
    on_site: bool
    distance_m: int | None
    counted: bool
    message: str
    p_present_before: float | None = None
    p_present_after: float | None = None


CLIENT_ID = r"^[A-Za-z0-9_-]{8,64}$"
QUEST_ID = re.compile(r"^[a-z]{2}-[a-z]{2}:-?\d+:-?\d+:\d+$")


class QuestList(BaseModel):
    region: dict
    generated_at: str
    source: str
    count: int
    # "interleaved" when the list mixes two rankers; each quest's `team` says which.
    ranker: str
    # Set when the request carried a client_id: the served list was logged as
    # impressions under this id, and the app sends it back with later events.
    list_id: str | None = None
    quests: list[RankedQuest]


class ObservationIn(BaseModel):
    client_id: str = Field(pattern=CLIENT_ID, description="the id the report was sent with")
    inat_observation_id: int = Field(gt=0, lt=10**12)
    # False: the person is not taking part in the study; the API logs no event.
    research: bool = True


class ObservationOut(BaseModel):
    report_id: str
    inat_observation_id: int
    url: str


class EventIn(BaseModel):
    event: Literal["open", "start", "skip"]
    quest_id: str = Field(max_length=80)
    list_id: uuid.UUID | None = None


class EventsIn(BaseModel):
    client_id: str = Field(pattern=CLIENT_ID, description="random install id")
    events: list[EventIn] = Field(min_length=1, max_length=50)


class EventsOut(BaseModel):
    saved: int


def _p_detect(q: dict) -> float:
    """The detection rate the VOI model used for this quest."""
    return float(q.get("p_detect") or TYPICAL_DETECT)


def _with_links(q: dict) -> dict:
    return {**q, "gbif_url": f"https://www.gbif.org/species/{q['species_key']}"}


def get_experiments() -> list[Experiment]:
    return active()


Store = Annotated[QuestStore, Depends(get_store)]
Reports = Annotated[ReportStore, Depends(get_report_store)]
Events = Annotated[EventStore, Depends(get_event_store)]
Experiments = Annotated[list[Experiment], Depends(get_experiments)]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/regions")
def list_regions(store: Store) -> list[dict]:
    """Regions with quests: slug, name and bounding box."""
    return store.regions()


def _rank(
    region: RegionQuests,
    ranker: str | None,
    quests: list[dict],
    lat: float,
    lon: float,
    radius_km: float,
    groups: Sequence[str],
    limit: int,
    holders: dict[str, int] | None = None,
) -> tuple[str, list[dict]]:
    """Rank with the asked ranker, or the best available: learned -> voi -> weighted.
    Returns the ranker actually used. Every ranker keeps each quest's `why`.
    `holders` (coordination) is used by the VOI ranker only."""
    has_p_find = all(q.get("p_find") is not None for q in quests)
    if ranker in (None, "learned") and has_p_find:
        model = region.ranker()
        if model is not None:
            try:
                return "learned", rank_quests_learned(
                    quests, lat, lon, model, radius_km, groups, limit=limit
                )
            except Exception:  # noqa: BLE001 - a bad model must not break the list
                log.exception("learned ranker failed; serving voi")
    if ranker != "weighted" and has_p_find:
        return "voi", rank_quests_voi(
            quests, lat, lon, radius_km, groups, limit=limit, holders=holders
        )
    # Snapshot built without the find model: only the weighted score is possible.
    return "weighted", rank_quests(quests, lat, lon, radius_km, groups, limit=limit)


@app.get("/v1/quests", response_model=QuestList)
def list_quests(
    store: Store,
    reports: Reports,
    events: Events,
    experiments: Experiments,
    lat: Annotated[float, Query(ge=-90, le=90)],
    lon: Annotated[float, Query(ge=-180, le=180)],
    radius_km: Annotated[float, Query(gt=0, le=200)] = 25,
    limit: Annotated[int, Query(gt=0, le=200)] = 50,
    groups: Annotated[list[str] | None, Query(description="favourite taxon groups")] = None,
    ranker: Annotated[
        Literal["learned", "voi", "weighted"] | None,
        Query(
            description="learned: the LightGBM ranker trained on outcomes, served only when "
            "it beat voi offline; voi: expected information gain from the find model; "
            "weighted: the original transparent weighted score. Default: the best one the "
            "region has (learned, else voi, else weighted). A ranker the region cannot "
            "serve falls back down that list; the response says which one was used."
        ),
    ] = None,
    client_id: Annotated[
        str | None,
        Query(pattern=CLIENT_ID, description="random install id; logs the list as impressions"),
    ] = None,
) -> QuestList:
    try:
        region = store.pick(lat, lon)  # the region containing the person, or the nearest
    except LookupError as e:
        raise HTTPException(status_code=503, detail=str(e)) from None
    meta = region.meta()
    # Sorted by id so that ties rank the same whichever store answered.
    nearby = sorted(region.near(lat, lon, radius_km), key=lambda q: q["id"])
    done = reports.by_quest([q["id"] for q in nearby])
    # A species found on site fills the gap: drop the quest. Misses lower P(present).
    quests = [
        {**q, "misses": done.get(q["id"], {}).get("not_found", 0)}
        for q in nearby
        if not done.get(q["id"], {}).get("found")
    ]
    list_id = str(uuid.uuid4()) if client_id else None
    favourites = groups or ()
    has_p_find = bool(quests) and all(q.get("p_find") is not None for q in quests)
    interleave = next((e for e in experiments if e.kind == "interleave"), None)
    arms = arms_for(client_id, experiments) if client_id else {}
    holders = None
    if arms.get("coordination-2027") == "on" and has_p_find:
        # Quests others already chase are worth less: the crowd spreads over more gaps.
        holders = events.holders([q["id"] for q in quests], exclude=client_id)
    if interleave and client_id and ranker is None and has_p_find:
        # The experiment decides the ranking: both rankers, mixed into one list.
        lists = {}
        for name in interleave.arms:
            _, lists[name] = _rank(
                region, name, quests, lat, lon, radius_km, favourites, limit, holders
            )
        ranker = "interleaved"
        ranked = team_draft(lists, limit, list_rng(list_id))
    else:
        ranker, ranked = _rank(
            region, ranker, quests, lat, lon, radius_km, favourites, limit, holders
        )
    if client_id and ranked:
        # What the VOI model believed about each served quest, whichever ranker picked it.
        believed = (
            {c["id"]: c for c in voi_candidates(quests, lat, lon, radius_km, favourites)}
            if has_p_find
            else {}
        )
        events.add_many(
            [
                {
                    "client_id": client_id,
                    "list_id": list_id,
                    "event": "impression",
                    "quest_id": q["id"],
                    "region": q["region"],
                    "rank": i,
                    "ranker": q.get("team") or ranker,
                    "score": q["score"],
                    "arms": arms,
                    "p_present": believed.get(q["id"], {}).get("p_present"),
                    "p_detect": _p_detect(q) if has_p_find else None,
                    "info_gain": believed.get(q["id"], {}).get("info_gain"),
                    "distance_km": q["distance_km"],
                    "run_id": meta.get("run_id"),
                }
                for i, q in enumerate(ranked)
            ]
        )
    else:
        list_id = None
    return QuestList(
        region=meta["region"],
        generated_at=meta["generated_at"],
        source=meta["source"],
        count=len(ranked),
        ranker=ranker,
        list_id=list_id,
        quests=[RankedQuest(**_with_links(q)) for q in ranked],
    )


@app.get("/v1/quests/{quest_id}", response_model=Quest)
def get_quest(quest_id: str, store: Store) -> Quest:
    q = store.get(quest_id)
    if q is None:
        raise HTTPException(status_code=404, detail="quest not found")
    return Quest(**_with_links(q))


@app.post("/v1/reports", response_model=ReportOut, status_code=201)
def add_report(
    body: ReportIn, store: Store, reports: Reports, events: Events, experiments: Experiments
) -> ReportOut:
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

    if on_site and body.research:
        events.add_many(
            [
                {
                    "client_id": body.client_id,
                    "event": body.outcome,
                    "quest_id": q["id"],
                    "region": q["region"],
                    "arms": arms_for(body.client_id, experiments),
                }
            ]
        )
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


@app.post("/v1/events", response_model=EventsOut, status_code=201)
def add_events(body: EventsIn, store: Store, events: Events, experiments: Experiments) -> EventsOut:
    """Log what the person did with quests: opened, started (directions) or skipped.
    Impressions and search outcomes are logged by the API itself."""
    for e in body.events:
        if not QUEST_ID.match(e.quest_id) or store.get(e.quest_id) is None:
            raise HTTPException(status_code=404, detail=f"quest not found: {e.quest_id}")
    arms = arms_for(body.client_id, experiments)
    saved = events.add_many(
        [
            {
                "client_id": body.client_id,
                "arms": arms,
                "list_id": str(e.list_id) if e.list_id else None,
                "event": e.event,
                "quest_id": e.quest_id,
                "region": e.quest_id.split(":", 1)[0],
            }
            for e in body.events
        ]
    )
    return EventsOut(saved=saved)


@app.post("/v1/reports/{report_id}/observation", response_model=ObservationOut)
def link_observation(
    report_id: str,
    body: ObservationIn,
    reports: Reports,
    events: Events,
    experiments: Experiments,
) -> ObservationOut:
    """Complete a "found it" report with the iNaturalist observation the app uploaded.

    The app uploads the photo to the person's own iNaturalist account itself; only
    the observation id comes here. The nightly job then follows it to research grade."""
    report = reports.get(report_id)
    # The same random id the report was sent with: only that app session may link it.
    if report is None or report["client_id"] != body.client_id:
        raise HTTPException(status_code=404, detail="report not found")
    if report["outcome"] != "found":
        raise HTTPException(status_code=409, detail="only a find can be added to iNaturalist")
    linked = report.get("inat_observation_id")
    if linked and linked != body.inat_observation_id:
        raise HTTPException(status_code=409, detail="this find already has an observation")
    try:
        reports.link_observation(report_id, body.inat_observation_id)
    except ObservationTaken:
        raise HTTPException(
            status_code=409, detail="that observation already completes another find"
        ) from None
    if not linked and body.research:
        events.add_many(
            [
                {
                    "client_id": body.client_id,
                    "event": "uploaded",
                    "quest_id": report["quest_id"],
                    "region": report["region"],
                    "arms": arms_for(body.client_id, experiments),
                }
            ]
        )
    return ObservationOut(
        report_id=report_id,
        inat_observation_id=body.inat_observation_id,
        url=f"https://www.inaturalist.org/observations/{body.inat_observation_id}",
    )


# --- The web app -------------------------------------------------------------------
# In production the same server also serves the web app (`npx expo export -p web`),
# so the app and the API share one address. GAPQUEST_WEB_DIR points at that build.
# Declared last, so every API route above wins.

WEB_DIR = os.environ.get("GAPQUEST_WEB_DIR")


def _web_file(path: str) -> Path | None:
    """The build file for a URL path, or None. Never leaves WEB_DIR."""
    if not WEB_DIR:
        return None
    root = Path(WEB_DIR).resolve()
    target = (root / path).resolve()
    if target.is_relative_to(root) and target.is_file():
        return target
    return None


@app.get("/{path:path}", include_in_schema=False)
def web_app(path: str) -> FileResponse:
    """A file from the web build, or its index.html for app routes such as
    /inaturalist (the app has one page and routes in the browser)."""
    if path.startswith("v1/") or path == "v1" or not WEB_DIR:
        raise HTTPException(404, "Not found")
    found = _web_file(path) or _web_file("index.html")
    if found is None:
        raise HTTPException(404, "Not found")
    # Expo puts a content hash in bundle names, so those can be cached for good.
    cache = "public, max-age=31536000, immutable" if path.startswith("_expo/") else "no-cache"
    return FileResponse(found, headers={"Cache-Control": cache})
