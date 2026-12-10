"""HTTP API (FastAPI). Run with:  uvicorn nitobad.api:app --port 8000"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
from pathlib import Path
from typing import Annotated, Literal

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.background import BackgroundTask

from PIL import Image

from nitomatch.core.court import CourtSpec
from nitomatch.sports.football.api import build_router as football_router
from nitomatch.sports.football.app import App as FootballApp

from . import exchange, hud_preview, replay, service, sports
from .config import DATA_DIR, ROOT_DIR, env_raw, settings
from .export import match_document
from .court_detect import snap_corners
from .jobs import JobStore
from .pipeline import JobSettings, calibrate_camera, ensure_scene, preview_players
from .scoring import check_sequence, parse_scores
from .shuttle import ShuttleTracker
from .video import read_frame

app = FastAPI(title="NitoMatch", version="0.1.0-beta")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
store = JobStore()

# Run as the service of another server (service.py): every API route asks for its token,
# except the health check (Docker's, which says nothing of the videos).
SERVICE_TOKEN = service.token()


@app.middleware("http")
async def service_only(request: Request, call_next):
    path = request.url.path
    if (
        path.startswith("/api/")
        and path != "/api/health"
        and not service.allowed(request.headers.get("authorization"), SERVICE_TOKEN)
    ):
        return JSONResponse({"detail": "service token required"}, status_code=401)
    return await call_next(request)


# ---------------------------------------------------------------- other sports
# Football has its own engine and its own routes (/api/football/...). Its videos are used
# where they are: folders given in NITOMATCH_VIDEOS (several: separated like PATH entries). With
# NITOMATCH_VIDEOS_READONLY set, nothing is written in them: the results stay in the data folder.
football = FootballApp(
    DATA_DIR / "football",
    [f for f in (env_raw("VIDEOS") or "").split(os.pathsep) if f],
    videos_read_only=bool(env_raw("VIDEOS_READONLY")),
)
# one analysis at a time on the graphics card, whatever the sport
football.busy = lambda: store.running is not None
store.hold = football.computing
app.include_router(football_router(football))

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}


class Corners(BaseModel):
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    t: float = 0.0


class PreviewRequest(Corners):
    mode: Literal["singles", "doubles"] = "doubles"
    sport: str = "badminton"


class CameraRequest(Corners):
    focal: float | None = Field(default=None, gt=100, lt=20000)


Hex = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]
Corner = Literal["TL", "TR", "BL", "BR"]


class HudSettings(BaseModel):
    """Mirror of hud.HudOptions (same names and defaults)."""

    lang: Literal["fr", "en"] = "fr"
    # style
    theme: Literal["esport", "broadcast", "minimal"] = "esport"
    accent: Hex = "#4fd8ff"
    panel: Hex = "#0e1822"
    text: Hex = "#f5f5f5"
    shuttle_color: Hex = "#dcff5a"
    opacity: float = Field(default=0.8, ge=0.2, le=1.0)
    scale: float = Field(default=1.0, ge=0.6, le=1.6)
    color_by: Literal["player", "team"] = "player"
    player_colors: list[Hex] = Field(default_factory=list, max_length=4)
    team_colors: list[Hex] = Field(default_factory=lambda: ["#4fd8ff", "#ffb547"], min_length=2, max_length=2)
    # layers
    show_labels: bool = True
    show_rings: bool = True
    show_trails: bool = True
    show_skeleton: bool = False
    show_map: bool = True
    show_cards: bool = True
    show_topbar: bool = True
    show_shuttle: bool = False
    show_events: bool = True
    show_3d: bool = False
    # details
    show_rally_time: bool = True
    show_shot_count: bool = True
    show_shuttle_panel: bool = True
    show_score: bool = True
    show_energy: bool = True
    show_card_stats: bool = True
    show_shot_labels: bool = True
    show_shot_speed: bool = True
    show_landing: bool = True
    show_smash_radar: bool = True
    show_banner: bool = True
    show_reason: bool = True
    show_formation: bool = True
    show_rally_path: bool = True
    # layout
    topbar_pos: Literal["left", "center"] = "left"
    map_pos: Literal["auto", "TL", "TR", "BL", "BR"] = "auto"
    cards_pos: Literal["auto", "TL", "TR", "BL", "BR"] = "auto"
    # club
    club_name: str = Field(default="", max_length=40)
    logo: str = Field(default="", pattern=r"^[0-9a-f]{0,32}$")
    logo_pos: Corner = "TR"


# a person's box on a frame, [x1, y1, x2, y2] in video pixels
Box = Annotated[list[float], Field(min_length=4, max_length=4)]


class HudPreviewRequest(BaseModel):
    hud: HudSettings = Field(default_factory=HudSettings)
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    mode: Literal["singles", "doubles"] = "doubles"
    t: float = 0.0
    team_names: list[str] = Field(default_factory=lambda: ["", ""], max_length=2)
    player_names: list[str] = Field(default_factory=list, max_length=4)
    scene: Literal["rally", "point"] = "rally"
    player_boxes: list[Box] = Field(default_factory=list, max_length=4)  # as in StartRequest


class HudTemplate(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    hud: HudSettings


ShotName = Literal[
    "serve_short",
    "serve_long",
    "smash",
    "half_smash",
    "net_kill",
    "clear",
    "drop",
    "slice",
    "reverse_slice",
    "drive",
    "push",
    "block",
    "lift",
    "net_shot",
    "net_spin",
]  # events.SHOT_NAMES


class HitOverride(BaseModel):
    """What the owner says of a shot: its name, who played it (a field left out stays as found)."""

    shot: ShotName | None = None
    pid: int | None = Field(default=None, ge=0, le=3)


class StartRequest(BaseModel):
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    mode: Literal["singles", "doubles"] = "doubles"
    sport: str = "badminton"
    init_time: float = 0.0
    team_names: list[str] = Field(default_factory=lambda: ["", ""], max_length=2)
    player_names: list[str] = Field(default_factory=list, max_length=4)
    hud: HudSettings = Field(default_factory=HudSettings)
    shuttle: bool = True
    score_start: list[int] = Field(default_factory=lambda: [0, 0], min_length=2, max_length=2)
    rally_overrides: dict[str, Literal[-1, 0, 1]] = Field(default_factory=dict)
    hit_overrides: dict[str, HitOverride] = Field(default_factory=dict)
    focal: float | None = Field(default=None, gt=100, lt=20000)
    trim: list[float] | None = Field(default=None, min_length=2, max_length=2)
    score_final: list[int] | None = Field(default=None, min_length=2, max_length=2)
    score_sequence: str = Field(default="", max_length=4000)
    # racket hand of some players, by pid ("0".."3"), where the analysis got it wrong
    handed: dict[Literal["0", "1", "2", "3"], Literal["left", "right"]] = Field(default_factory=dict)
    # the players pointed at on the frame at init_time (see pipeline.preview_players), a box
    # per player in slot order; empty: found automatically
    player_boxes: list[Box] = Field(default_factory=list, max_length=4)


class CorrectRequest(BaseModel):
    """What the owner corrects once the analysis is done (jobs.CORRECTABLE). A field left out stays as it is;
    a field sent replaces the one of the result, whole."""

    rally_overrides: dict[str, Literal[-1, 0, 1]] | None = None
    hit_overrides: dict[str, HitOverride] | None = None
    team_names: list[str] | None = Field(default=None, max_length=2)
    player_names: list[str] | None = Field(default=None, max_length=4)
    score_start: list[int] | None = Field(default=None, min_length=2, max_length=2)
    score_final: list[int] | None = Field(default=None, min_length=2, max_length=2)
    score_sequence: str | None = Field(default=None, max_length=4000)
    handed: dict[Literal["0", "1", "2", "3"], Literal["left", "right"]] | None = None


def _job(job_id: str) -> dict:
    try:
        return store.get(job_id)
    except KeyError:
        raise HTTPException(404, "job not found")


def _job_sport(job: dict) -> sports.Sport:
    """The sport the job is analysed as: the one chosen when it was started."""
    return sports.sport((job.get("settings") or {}).get("sport") or "badminton")


def _job_spec(job: dict) -> CourtSpec:
    """The court of that sport."""
    return _job_sport(job).court


def _jpeg(frame, quality: int = 88) -> Response:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(500, "encoding failed")
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health() -> dict:
    from . import device

    chosen = device.current()
    return {
        "ok": True,
        # any graphics card PyTorch can use: NVIDIA, AMD, Intel or Apple (device.py)
        "gpu": chosen.accelerated,
        "device": chosen.name if chosen.accelerated else "cpu",
        "accelerator": chosen.kind,
        "pose_model": settings.pose_model,
        "shuttle_model": ShuttleTracker.available(),
    }


@app.get("/api/sports")
def list_sports() -> list[dict]:
    """The sports the engine can analyse, with their court and their scoring."""
    return [s.to_json() for s in sports.SPORTS.values()]


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    return store.list()


@app.post("/api/jobs")
def create_job(file: UploadFile = File(...)) -> dict:
    name = Path(file.filename or "video.mp4").name
    if Path(name).suffix.lower() not in VIDEO_EXT:
        raise HTTPException(400, "unsupported file type")
    try:
        return store.create(name, file.file)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


class RemoteVideo(BaseModel):
    url: str = Field(min_length=10, max_length=4096)
    filename: str = Field(default="video.mp4", min_length=1, max_length=200)


def _lent_video(url: str) -> None:
    """Videos lent through links: only for the app run as a service (service.py)."""
    if not SERVICE_TOKEN:
        raise HTTPException(404, "not found")
    if not service.link_ok(url):
        raise HTTPException(400, "not a web link")


@app.post("/api/jobs/remote")
def create_remote_job(req: RemoteVideo) -> dict:
    """A job on a video that stays on the server that lends it: read through the link, never
    copied."""
    _lent_video(req.url)
    name = Path(req.filename).name
    if Path(name).suffix.lower() not in VIDEO_EXT:
        raise HTTPException(400, "unsupported file type")
    try:
        return store.create_remote(name, req.url)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.put("/api/jobs/{job_id}/remote")
def renew_remote_video(job_id: str, req: RemoteVideo) -> dict:
    """A new link to the same video, the previous one having expired."""
    _lent_video(req.url)
    if not _job(job_id).get("video_url"):
        raise HTTPException(409, "the video of this job is not lent")
    store.update(job_id, video_url=req.url)
    return {"ok": True}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return _job(job_id)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    """Delete a job and its files. The job being analysed is cancelled first: `pending` is
    true then, and it leaves the list within seconds, once the analysis has stopped. 409 for
    an analysis that the command line is running (`--library`): it is stopped there."""
    _job(job_id)
    try:
        deleted = store.delete(job_id)
    except KeyError:
        raise HTTPException(404, "job not found")
    except RuntimeError as exc:  # analysed by another program (the command line)
        raise HTTPException(409, str(exc))
    return {"ok": True, "pending": not deleted}


@app.get("/api/jobs/{job_id}/thumbnail")
def thumbnail(job_id: str):
    _job(job_id)
    return FileResponse(store.dir(job_id) / "thumb.jpg", media_type="image/jpeg")


@app.get("/api/jobs/{job_id}/frame")
def frame(job_id: str, t: float = 0.0):
    _job(job_id)
    return _jpeg(read_frame(store.video_path(job_id), t))


@app.post("/api/jobs/{job_id}/court/snap")
def court_snap(job_id: str, req: Corners) -> dict:
    job = _job(job_id)
    return snap_corners(read_frame(store.video_path(job_id), req.t), req.corners, _job_spec(job))


@app.post("/api/jobs/{job_id}/court/camera")
def court_camera(job_id: str, req: CameraRequest) -> dict:
    """3D camera for these corners: focal length (auto from the net tape, or
    given), camera position and the projected net, to check the calibration."""
    job = _job(job_id)
    meta = job.get("meta") or {}
    cam = calibrate_camera(
        store.video_path(job_id),
        req.corners,
        int(meta["width"]),
        int(meta["height"]),
        req.focal,
        store.dir(job_id),
        spec=_job_spec(job),
    )
    return cam.to_json()


@app.post("/api/jobs/{job_id}/hud/preview")
def hud_preview_frame(job_id: str, req: HudPreviewRequest):
    """The real HUD drawn on a frame of the video, with a simulated rally (live preview)."""
    job = _job(job_id)
    fps = float((job.get("meta") or {}).get("fps") or 30.0)
    img = hud_preview.render(
        store.video_path(job_id),
        fps,
        req.corners,
        req.mode,
        req.t,
        req.team_names,
        req.player_names,
        req.hud.model_dump(),
        req.scene,
        req.player_boxes,
        spec=_job_spec(job),
        drag_l=_job_sport(job).flight.drag_l,
    )
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(500, "encoding failed")
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ------------------------------------------------------- HUD assets / templates
ASSETS_DIR = DATA_DIR / "assets"
TEMPLATES_FILE = DATA_DIR / "hud_templates.json"
_templates_lock = threading.Lock()


@app.post("/api/assets/logo")
def upload_logo(file: UploadFile = File(...)) -> dict:
    """Club logo for the HUD: stored once as PNG (transparency kept), referenced by its id."""
    raw = file.file.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(413, "logo too large (8 MB max)")
    try:
        im = Image.open(io.BytesIO(raw))
        if im.width * im.height > 40_000_000:
            raise ValueError("image too large")
        im = im.convert("RGBA")
    except Exception:
        raise HTTPException(400, "unsupported image (PNG, JPEG or WebP)")
    im.thumbnail((1024, 1024))
    out = io.BytesIO()
    im.save(out, "PNG")
    data = out.getvalue()
    asset_id = hashlib.sha1(data).hexdigest()[:16]
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / f"{asset_id}.png").write_bytes(data)
    return {"id": asset_id, "width": im.width, "height": im.height}


@app.get("/api/assets/{asset_id}.png")
def get_asset(asset_id: str):
    if not asset_id or len(asset_id) > 32 or any(c not in "0123456789abcdef" for c in asset_id):
        raise HTTPException(404, "not found")
    path = ASSETS_DIR / f"{asset_id}.png"
    if not path.exists():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


def _read_templates() -> list[dict]:
    if not TEMPLATES_FILE.exists():
        return []
    try:
        return json.loads(TEMPLATES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _write_templates(items: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TEMPLATES_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(TEMPLATES_FILE)


@app.get("/api/hud/templates")
def list_templates() -> list[dict]:
    return _read_templates()


@app.post("/api/hud/templates")
def save_template(req: HudTemplate) -> list[dict]:
    """Save (or replace) a named HUD, e.g. a club's colours and logo."""
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "empty name")
    with _templates_lock:
        items = [t for t in _read_templates() if t.get("name") != name]
        items.append({"name": name, "hud": req.hud.model_dump()})
        items.sort(key=lambda t: t["name"].lower())
        _write_templates(items)
        return items


@app.delete("/api/hud/templates/{name}")
def delete_template(name: str) -> list[dict]:
    with _templates_lock:
        items = [t for t in _read_templates() if t.get("name") != name]
        _write_templates(items)
        return items


@app.post("/api/jobs/{job_id}/players/preview")
def players_preview(job_id: str, req: PreviewRequest) -> dict:
    _job(job_id)
    return preview_players(store.video_path(job_id), req.corners, req.mode, req.t, req.sport)


@app.post("/api/jobs/{job_id}/start")
def start(job_id: str, req: StartRequest) -> dict:
    _job(job_id)
    try:
        sports.sport(req.sport)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    try:
        seq = parse_scores(req.score_sequence)
        check_sequence(seq, tuple(req.score_start))
    except ValueError as exc:
        raise HTTPException(400, f"score sequence: {exc}")
    try:
        return store.enqueue(job_id, req.model_dump())
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.post("/api/jobs/{job_id}/correct")
def correct(job_id: str, req: CorrectRequest) -> dict:
    """The results computed again with what the owner corrects: who won a rally, the name or the player of a
    shot, a player's racket hand, the names, the score. Nothing is detected again (the caches hold it) and the HUD video is not drawn:
    seconds, where an analysis takes minutes. The job answered is queued; once done, `video_stale` says whether
    its video still shows the previous results (POST .../render draws it again). 409 for a job without a
    result, or already being analysed."""
    job = _job(job_id)
    sent = req.model_dump(exclude_unset=True)
    # what is not nullable stays as it is when null is sent (only the final score can be taken back)
    changes = {k: v for k, v in sent.items() if v is not None or k == "score_final"}
    try:
        merged = StartRequest(**{**(job.get("settings") or {}), **changes}).model_dump()
        check_sequence(parse_scores(merged["score_sequence"]), tuple(merged["score_start"]))
    except ValidationError as exc:
        raise HTTPException(400, str(exc))
    except ValueError as exc:
        raise HTTPException(400, f"score sequence: {exc}")
    try:
        return store.correct(job_id, {k: merged[k] for k in changes})
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.post("/api/jobs/{job_id}/render")
def render(job_id: str) -> dict:
    """The HUD video drawn again from the results as they are now (after corrections). The job answered is
    queued; the previous video stays until the new one is complete. 409 for a job without a result."""
    _job(job_id)
    try:
        return store.redraw(job_id)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str) -> dict:
    """Stop the analysis of a job and answer the job as it is now. A job that waits leaves
    the queue at once (`cancelled`). The one being analysed stays `processing` with
    `cancelling` set for the few seconds the analysis takes to stop, then becomes `cancelled`,
    or `done` again when it had a result before this run (that result is kept). Nothing
    happens to a job that is not being analysed; 409 for an analysis that the command line
    is running (`--library`), which only that program can stop."""
    _job(job_id)
    try:
        return store.cancel(job_id)
    except KeyError:
        raise HTTPException(404, "job not found")
    except RuntimeError as exc:  # analysed by another program (the command line)
        raise HTTPException(409, str(exc))


@app.get("/api/jobs/{job_id}/video")
def output_video(job_id: str, download: bool = False):
    job = _job(job_id)
    path = store.dir(job_id) / "output.mp4"
    if not path.exists():
        raise HTTPException(404, "no output yet")
    name = f"{Path(job['filename']).stem}-hud.mp4" if download else None
    return FileResponse(path, media_type="video/mp4", filename=name)


@app.get("/api/jobs/{job_id}/source")
def source_video(job_id: str):
    job = _job(job_id)
    if job.get("video_url"):  # a lent video: its server shows it
        raise HTTPException(409, "the video of this job is not here")
    return FileResponse(store.video_path(job_id))


@app.get("/api/jobs/{job_id}/stats")
def stats(job_id: str):
    _job(job_id)
    path = store.dir(job_id) / "stats.json"
    if not path.exists():
        raise HTTPException(404, "no stats yet")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/jobs/{job_id}/match.json")
def match_file(job_id: str, download: bool = False):
    """The analysis in NitoMatch's public format (docs/match-format.md, schema/badminton.match.schema.json):
    for another app, a spreadsheet, a club's website. Built from the statistics when asked."""
    job = _job(job_id)
    path = store.dir(job_id) / "stats.json"
    if not path.exists():
        raise HTTPException(404, "no stats yet")
    document = match_document(
        json.loads(path.read_text(encoding="utf-8")), job.get("filename"), job.get("created_at"), app.version
    )
    headers = {"Content-Disposition": f'attachment; filename="nitomatch-badminton-{job_id}.json"'} if download else None
    return JSONResponse(document, headers=headers)


@app.get("/api/jobs/{job_id}/bundle")
def job_bundle(job_id: str, kind: Literal["setup", "results", "analysis"] = "setup"):
    """The analysis as one file for another computer (nitobad/exchange.py): its preparation, its results (the
    HUD video with them) or everything it wrote. Never the match video."""
    _job(job_id)
    try:
        path = exchange.export_job(store, job_id, kind, app.version)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return FileResponse(
        path,
        filename=f"nitomatch-badminton-{job_id}-{kind}.zip",
        media_type="application/zip",
        background=BackgroundTask(path.unlink, missing_ok=True),
    )


@app.put("/api/jobs/{job_id}/import")
async def job_import(job_id: str, request: Request) -> dict:
    """A bundle (the raw body of the request) brought into this analysis, which was opened by dropping the
    same video here: a preparation fills the set-up pages, results show at once. 400 for a file that is
    not one, or was made from another video; 409 while the video is being analysed."""
    _job(job_id)
    received = store.dir(job_id) / "import.zip.part"
    try:
        with received.open("wb") as out:
            async for chunk in request.stream():
                await run_in_threadpool(out.write, chunk)
        return await run_in_threadpool(exchange.import_into, store, job_id, received)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:  # not a bundle, another sport, another video
        raise HTTPException(400, str(exc))
    finally:
        received.unlink(missing_ok=True)


_scene_lock = threading.Lock()


@app.get("/api/jobs/{job_id}/replay")
def replay_scene(job_id: str, t0: float, t1: float):
    """Everything the analysis knows about [t0, t1] (s), in court metres, for the 3D replay."""
    job = _job(job_id)
    d = store.dir(job_id)
    path = d / "stats.json"
    if job["status"] != "done" or not path.exists():
        raise HTTPException(409, "the analysis is not finished")
    stats = json.loads(path.read_text(encoding="utf-8"))
    if not stats.get("events"):
        raise HTTPException(409, "no shuttle analysis for this video: the 3D replay needs it")
    if t1 <= t0:
        raise HTTPException(400, "t1 must be after t0")
    # jobs analysed before the replay existed: built once from the caches
    with _scene_lock:
        ok = ensure_scene(store.video_path(job_id), d, JobSettings.from_dict(job["settings"]))
    if not ok:
        raise HTTPException(409, "run the analysis again to enable the 3D replay")
    return JSONResponse(replay.build(d, stats, t0, t1))


class LentReplay(BaseModel):
    """The 3D replay of an analysis made elsewhere, from its files lent through links."""

    # the lender's name for these files: the same key, the same files (copied once)
    key: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    stats: str = Field(min_length=10, max_length=4096)
    scene: str = Field(min_length=10, max_length=4096)
    tracks: str = Field(min_length=10, max_length=4096)
    t0: float
    t1: float


LENT_DIR = DATA_DIR / "lent"
_lent_lock = threading.Lock()


@app.post("/api/replay/lent")
def lent_replay(req: LentReplay):
    """The same as /api/jobs/{id}/replay, for the app run as a service (service.py): the
    analysis was made by a worker, and the server lends what it made (stats.json, scene.npz,
    tracks.npz). They are copied once, then read again for each interval."""
    links = {"stats.json": req.stats, "scene.npz": req.scene, "tracks.npz": req.tracks}
    for url in links.values():
        _lent_video(url)
    if req.t1 <= req.t0:
        raise HTTPException(400, "t1 must be after t0")
    d = LENT_DIR / req.key
    with _lent_lock:
        service.prune_lent(LENT_DIR)
        try:
            service.fetch_lent(links, d)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, f"the analysis's files could not be read: {exc}")
    stats = json.loads((d / "stats.json").read_text(encoding="utf-8"))
    if not stats.get("events"):
        raise HTTPException(409, "no shuttle analysis for this video: the 3D replay needs it")
    return JSONResponse(replay.build(d, stats, req.t0, req.t1))


class LentVideo(BaseModel):
    """The match video an analysis made elsewhere was made from, as the server that lends it knows it."""

    name: str = Field("", max_length=255)
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    fps: float | None = None


class LentExport(BaseModel):
    """What leaves the app from an analysis made elsewhere: its match.json, or a bundle for another computer
    (`setup`: its settings; `results`: the settings, the statistics and the 3D scene, without the HUD video,
    which the server that lends the files has already)."""

    key: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    kind: Literal["match", "setup", "results"]
    stats: str | None = Field(None, min_length=10, max_length=4096)
    scene: str | None = Field(None, min_length=10, max_length=4096)
    tracks: str | None = Field(None, min_length=10, max_length=4096)
    settings: dict = Field(default_factory=dict)
    video: LentVideo = Field(default_factory=LentVideo)
    created_at: float | None = None


@app.post("/api/export/lent")
def lent_export(req: LentExport):
    """The same as /api/jobs/{id}/match.json and /api/jobs/{id}/bundle, for the app run as a service
    (service.py). The lent files are copied once, with those of the 3D replay (the same key)."""
    if not SERVICE_TOKEN:
        raise HTTPException(404, "not found")
    links = {
        name: url
        for name, url in (("stats.json", req.stats), ("scene.npz", req.scene), ("tracks.npz", req.tracks))
        if url and req.kind != "setup"
    }
    for url in links.values():
        _lent_video(url)
    if req.kind != "setup" and "stats.json" not in links:
        raise HTTPException(400, "the statistics are needed")
    if req.kind != "match" and not req.settings:
        raise HTTPException(400, "the settings of the analysis are needed")
    d = LENT_DIR / req.key
    with _lent_lock:
        service.prune_lent(LENT_DIR)
        try:
            service.fetch_lent(links, d)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, f"the analysis's files could not be read: {exc}")
    name = Path(req.video.name).name or None
    if req.kind == "match":
        stats = json.loads((d / "stats.json").read_text(encoding="utf-8"))
        return JSONResponse(match_document(stats, name, req.created_at, app.version))
    target = DATA_DIR / "exports" / f"lent-{req.key}-{req.kind}-{os.urandom(4).hex()}.zip"
    try:
        path = exchange.write_bundle(
            d,
            req.settings,
            req.kind,
            req.key,
            {**req.video.model_dump(), "name": name},
            req.created_at,
            app.version,
            target,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return FileResponse(
        path,
        filename=f"nitomatch-badminton-{req.key}-{req.kind}.zip",
        media_type="application/zip",
        background=BackgroundTask(path.unlink, missing_ok=True),
    )


# ------------------------------------------------- built frontend (optional)
DIST = ROOT_DIR / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        target = (DIST / path).resolve()
        if path and target.is_file() and DIST.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(DIST / "index.html")
