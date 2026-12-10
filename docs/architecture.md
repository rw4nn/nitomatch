# Multi-sport architecture

Status: **proposal** (November 2026) for the racket sports, of which the first pieces now exist
(section 7); **football joined in December 2026** with an engine of its own (section 6), and
**beach tennis** the same month as the first profile of the shared engine (section 7.1). This
document says what is shared between sports, what each sport must provide, and how to get
there without breaking the badminton engine.

## 1. What changes from one sport to another

The pipeline is the same for every sport:

```
video → court calibration → players (pose + tracking) → ball → hits / bounces / rallies
      → score → stats + coaching → HUD video
```

What differs is mostly **the ball and the rules**, not the players:

| | Badminton | Tennis | Padel | Squash | Table tennis | Volleyball |
|---|---|---|---|---|---|---|
| Players per side | 1–2 | 1–2 | 2 | 1 (shared court) | 1–2 | 6 (2 beach) |
| Court | 13.4 × 6.1, net 1.55 | 23.77 × 10.97, net 0.914 | 20 × 10, glass walls | 9.75 × 6.4, 4 walls | table 2.74 × 1.525 | 18 × 9, net 2.43 / 2.24 |
| Object | shuttle: huge drag, no bounce | ball: drag + spin, bounces | ball + wall rebounds | fast ball, walls | tiny, very fast, spin | large ball, floats |
| Rally ends | shuttle on the floor | 2nd bounce, out, net | 2nd bounce, out | 2nd bounce, tin, out | 2nd bounce, miss | ball on the floor, 4 touches |
| Scoring | rally point to 21 | points / games / sets / tie-break | tennis (+ golden point) | rally point to 11 | to 11, serve every 2 points | rally point to 25 (15), rotation |
| Players cross the net? | no | no | no | **yes, same court** | no | no |
| Camera | fixed, behind / side / corner | fixed, behind, high | behind the glass | behind the glass wall | side | side, high |

So "different ways of computing movements" splits into three layers:

1. **Player movement** — shared. Ground position from the ankles through the court
   homography, speed, distance, zones, heatmaps. Per sport: how many players per side,
   whether they stay on their side (net sports) or share the court (squash), how often
   they leave the ground (volleyball jumps: the current "short dip" filter must accept
   long airborne phases).
2. **Ball movement** — per sport. A tracker (TrackNet-family model trained for that
   ball) and a **flight model**: shuttle = gravity + quadratic drag, no spin; tennis /
   padel = drag + Magnus + bounces (+ walls for padel and squash); table tennis = strong
   spin, bounce on the table; volleyball = drag, near-zero spin floats.
3. **Game logic** — per sport. What a hit, a bounce and the end of a rally look like,
   shot types, the score state machine, coaching rules, HUD vocabulary.

## 2. Target layout

The layout below is the target: the badminton engine is still one package rather than a set of
`core/video.py`, `core/pose.py`, … modules. Section 7 says what exists today, and where a new
sport plugs in.

```
backend/nitomatch/
  core/                         sport-agnostic
    video.py                    decoding, frames, ffmpeg rendering
    pose.py                     YOLO pose (today detect.py)
    tracking.py                 N players per side or shared court (today tracker.py)
    court.py                    CourtModel: lines, keypoints, homography, snapping (court_detect.py)
    camera.py                   3D camera from the court + a known height (net, tin, table)
    flight.py                   physics integrator + batched fitting (today trajectory.py)
    decoder.py                  generic dynamic-programming score decoder (from scoring.py)
    movement.py                 speeds, distance, energy, zones, heatmaps (from analysis.py)
    coach.py                    rule engine over knowledge/<sport>/*.yaml
    hud/                        drawing primitives, layout, themes, cards, map
    replay.py                   3D replay data: lifted skeletons, ball in 3D, camera (today replay.py)
    jobs.py, api.py, pipeline.py
  sports/
    __init__.py                 registry: SPORTS = {"badminton": Badminton(), ...}
    base.py                     Sport protocol (below)
    badminton/
      court.py                  BWF court, net 1.55 / 1.524 m
      ball.py                   TrackNetV3 + InpaintNet
      physics.py                shuttle drag (terminal speed 6.7 m/s)
      events.py                 hits, landings, rallies (today events.py)
      rules.py                  rally point 21/30, service courts, doubles rotation
      hud.py                    score panel, shot labels
knowledge/
  badminton/  shots.yaml  positioning.yaml  coaching.yaml
  tennis/     ...
```

A `nitobad` compatibility package re-exports the old modules for a while, so existing
scripts, cached analyses (pickles) and `uvicorn nitobad.api:app` keep working.

## 3. The `Sport` contract

```python
class Sport(Protocol):
    id: str                                  # "badminton"
    formats: dict[str, Format]               # {"singles": Format(per_side=1), "doubles": Format(per_side=2)}
    court: CourtModel                        # dimensions, lines to snap to, 3D references, zones
    shared_court: bool                       # squash: players are not split by a net

    def ball_tracker(self, models_dir) -> BallTracker | None      # None: players only
    flight: FlightModel                      # simulate(p0, v0, t) + bounce / wall events
    events: EventRules                       # hit / bounce detection, rally start and end
    rules: ScoringRules                      # score state, transitions, game end, server rules
    shots: ShotTaxonomy                      # from knowledge/<id>/shots.yaml
    knowledge_dir: Path                      # coaching thresholds and texts
    hud: HudVocabulary                       # FR/EN labels, score panel renderer
```

The pipeline asks the sport for each piece and never tests `if sport == ...`.

### Score decoding for every sport

The badminton decoder (`scoring.py`) is a dynamic programme over
`(score A, score B, server, who stands right in each pair)` with costs for every clue
(winner evidence, service court, shuttle in hand, missed points, game end). The search is
generic; only **the state and its transitions** are badminton. `ScoringRules` provides:

- `initial_states(start_known, start_score)`
- `transitions(state, winner) -> [(next_state, cost)]` (game end, rotation, server change)
- `observation_cost(candidate, state)` for sport-specific clues (service court, rotation)

Rally-point sports (badminton, squash, table tennis, volleyball) share most of it. Tennis
and padel need a bigger state (points in game, games, sets, tie-break, server per game),
still small enough for the same search.

### Flight models

`core/flight.py` keeps the batched Levenberg–Marquardt fitter; the sport gives the
acceleration and the events:

| Object | Acceleration | Events |
|---|---|---|
| Shuttle | g − \|v\| v / L, L ≈ 4.6 m | floor = end of rally |
| Tennis / padel ball | g − k \|v\| v + Magnus (ω × v) | floor bounce (restitution, friction), padel glass |
| Squash ball | as tennis, low restitution | front / side / back walls |
| Table-tennis ball | strong drag and Magnus | table bounce, net |
| Volleyball | g − k \|v\| v | floor = end of rally, touches counted per side |

## 4. What each new sport needs (checklist)

1. **Court model** and its line drawing for snapping and the HUD map.
2. **Ball tracker** weights. TrackNet was first built for tennis; public weights exist
   for tennis and volleyball variants; table tennis usually needs high-fps video.
3. **Physics** constants and bounce / wall events.
4. **Events and rules** + unit tests of the score state machine (like `backend/tests`).
5. **Knowledge base** `knowledge/<sport>/` (shots, positioning, coaching, FR/EN).
6. **HUD**: score panel and labels; the 3D replay needs the court and net drawing of the
   sport (frontend `lib/replay3d.ts`), the rest (players, ball, cameras) is shared.
7. **A validation video** with its score sheet (and a few landing points), plus a
   robustness bench like the badminton one (noisy copies of the ball track).
8. Frontend: flip the sport to `available` in `frontend/src/lib/sports.ts`, add its
   wizard options (formats) and translations.

## 5. Migration plan

| Step | Content | Risk |
|---|---|---|
| 0 — done | NitoMatch name, website with sports (badminton active, others greyed), demo, install docs, licence, CI | none |
| 1 | `sport` field in jobs (default `badminton` for old jobs), `/api/sports`, app routes `/<sport>/…` | low |
| 2 | Move code to `nitomatch/core` + `sports/badminton`, `nitobad` shim; no behaviour change. Gate: same results on the test videos (score edits, bench mean / max) | medium |
| 3 | Extract `ScoringRules` from `scoring.py`, `FlightModel` from `trajectory.py`; same gate | medium |
| 4 | First new sport (suggested: **tennis**, then **padel** which reuses its scoring and most physics) | — |
| 5 | Volleyball (6 players a side, touches, rotation), squash (shared court), table tennis (high fps) | — |

Suggested order of sports: tennis → padel → table tennis → squash → volleyball, from the
most reusable to the most different. This is open for discussion in the issues.

## 6. Football: a sport with its own engine

Five-a-side football came from another project (NitoFoot) with a finished pipeline that has
little in common with a racket sport: one to N cameras fused in one pitch, ten players who
swap places and are named once per match, no net, no HUD video. It was not rewritten onto
the `Sport` contract above, which describes racket sports; it lives next to it:

```
backend/nitomatch/
  exchange.py                   match bundles (.zip), the same for every sport
  sports/football/
    cli.py, check.py ... minimap.py   the engine: one module per step, each usable alone
    app.py                      the application the interface drives (matches, jobs, naming, results)
    api.py                      its routes, /api/football/..., mounted by the app
    exchange.py                 what goes in a football bundle
frontend/src/football/          its screens (views, components, lib), on the app's own styles
```

What every sport shares today:

- **the app**: one server (`nitobad.api:app` mounts each sport's routes), one interface with a
  sport switch, both languages;
- **the page of a match** (`frontend/src/components/match/`, `lib/review.ts`): its head, its tabs,
  the video with a list beside it, a line of that list with its pencil, the frame of an editor,
  and the bar where corrections wait until "Recompute". Each sport fills them with its own list
  (actions, rallies) and its own editor; what is corrected and how it is computed again stays in
  each engine;
- **the graphics card**: one analysis at a time whatever the sport (the badminton worker waits
  while football computes and football refuses to start during a badminton analysis); the
  device and the video encoder come from `nitobad.device` and `nitobad.encoders`;
- **the match format**: `match.json`, one envelope, sport-specific fields
  ([match-format.md](match-format.md), `schema/`);
- **the bundles**: a match prepared on one computer, analysed on another, brought back.

What a team sport taught the proposal above: a sport may need several cameras (a list, never
"exactly two"), players that are not split by a net, identities that last a whole match, and a
match file that holds what is known before the analysis. When `nitobad` moves to
`nitomatch/core`, the device, encoder, job queue and exchange modules are the first to become
common; calibration and tracking will tell whether they can be.

## 7. Where the sports code is today (December 2026)

The layout of section 2 is still a target: the badminton engine is one package, not yet a
`core/video.py`, a `core/pose.py` and so on. What exists is the part a new sport plugs into,
and two sports plugged into it in the two ways section 6 describes.

```
backend/nitomatch/
  core/                     sport-agnostic: imports no sport, and nothing of nitobad
    court.py                CourtSpec, Segment: dimensions, net, painted lines
    flight.py               FlightSpec: the drag of the object in play
    scoring.py              Score, MatchFormat, play, match_from_rallies: the tennis-family
                            score state machine (points, games, sets, tie-breaks), from the
                            sequence of points a video decided
    sport.py                Sport, SPORTS, register(), sport(), knows(): the profiles by id,
                            loaded lazily from the sport packages
  sports/
    __init__.py             one package per sport
    beach_tennis/           a profile of the shared engine (7.1)
    football/               an engine of its own (6)
backend/nitobad/            the badminton engine, same behaviour as before
  courts.py                 BADMINTON, and CourtSpec/Segment re-exported from the core
  sports.py                 the badminton profile; it registers itself when imported
```

Two rules keep the cycle out:

- `nitomatch/core` imports no sport and nothing of `nitobad`, so it loads on its own;
- a sport package imports the core and never `nitobad`, so the core can load it — which it
  does lazily, the first time a profile is asked for — without importing the engine back.

A profile registers itself when its module is imported. `sport("beach_tennis")` therefore
resolves without anybody importing `nitomatch.sports.beach_tennis`, and `sport(None)` or
`sport("")` is badminton as it always was; the badminton profile is the engine's, registered
by `nitobad.sports` when it is imported, which the pipeline does before it asks for a profile.

### 7.1 A profile: what the sport changes, on the engine the others use

Beach tennis needed no pipeline of its own. Calibration, pose, tracking, movement, the HUD
video, the 3D replay, the jobs and the routes are the engine's. The sport brought what really
changes from badminton:

- **its court** — 16 × 8 m, a taut net at 1.70 m (1.80 m for men and U18 boys), four boundary
  lines and no service box (ITF Rule 1 and Appendix I);
- **its ball** — a `FlightSpec` of its own (L ≈ 49 m): it barely feels the air, where a shuttle
  drops out of it;
- **the rule of a point** (`rally.py`) — the ball is volleyed, so the first ground contact ends
  the point: inside the opponent's court the last hitter wins it, outside or in the net they
  lose it; no bounce phase exists;
- **its score** (`match.py`) — the tennis state machine with the beach tennis format: no-ad
  games, tie-break sets, a 10-point match tie-break in place of the deciding set;
- **its contacts** (`contacts.py`) — the rackets on the ball, read from the ball track.

There is no ball tracker for it yet, which is the other half of the reason not to fork the
pipeline: the ball comes from a track, or from a simulation in the tests, so there is no
per-sport step to carry. A tracker, when one exists, plugs into the shared ball step; the app
lists the sport as `preview` meanwhile.

To add a profile:

1. `nitomatch/sports/<sport>/court.py`: the `CourtSpec` (dimensions, net, lines) and the lines
   to draw.
2. `.../match.py` for a tennis-family score, or the sport's own rule of a point.
3. `.../sport.py`: the `Sport` profile — court, object, scoring, `FlightSpec`, and the format
   (`match`) when it is scored like tennis.
4. `.../__init__.py`: import them and call `core.sport.register(...)`; that is all it takes
   for `sport("<sport>")` and `/api/sports` to find the sport.
5. The events that are the sport's own (`rally.py`, `contacts.py` here), with their unit tests:
   none of it needs a GPU. The court and the rules get their own test files beside the
   badminton ones (`test_<sport>_court.py` next to `test_courts.py`).
6. Frontend: `frontend/src/lib/sports.ts` lists the sport with its `status`; `lib/sport.ts`
   already reads the sport from the address and from `meta.sport`, so the routes, the setup
   wizard and the HUD preview follow without more work.

### 7.2 An engine: its own pipeline, next to the others

Football is the other model, and section 6 says why: several cameras, identities that last a
whole match, a match file prepared before the analysis, no HUD video. None of that is a
variation on the racket pipeline, so `sports/football/` keeps its own steps (`cli.py`,
`app.py`, `api.py`, `exchange.py`, one module per step, each usable alone) and its own screens
under `frontend/src/football/`. What is shared is the shell: one server, one interface with a
sport switch, one analysis at a time on the graphics card, the device and encoder modules, the
match format and the bundles.

To add an engine: its own package with a `cli.py` for each step, an `app.py` the interface
drives, an `api.py` mounted by `nitobad.api`, an `exchange.py` for its bundles, its knowledge
under `knowledge/<sport>/` when it has coaching rules, its views under `frontend/src/<sport>/`,
and its tests under `backend/tests/<sport>/`.

**Which model?** A profile when the sport is the same work on another court, with another ball
and another score — a racket sport, one or two fixed cameras. An engine when the sport has a
subject matter of its own (a pitch, teams, identities, actions) that no racket-sport module
computes.
