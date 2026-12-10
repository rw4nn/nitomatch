import type { ReplayScene } from './replay'

export type JobStatus = 'uploaded' | 'queued' | 'processing' | 'done' | 'error' | 'cancelled'
export type Mode = 'singles' | 'doubles'
export type Point = [number, number]

export type HudTheme = 'esport' | 'broadcast' | 'minimal'
export type Corner = 'TL' | 'TR' | 'BL' | 'BR'

/** Mirror of backend hud.HudOptions (see lib/hud.ts for the defaults and presets). */
export interface HudSettings {
  lang: 'fr' | 'en'
  // style
  theme: HudTheme
  accent: string
  panel: string
  text: string
  shuttle_color: string
  opacity: number
  scale: number
  color_by: 'player' | 'team'
  player_colors: string[]
  team_colors: [string, string]
  // layers
  show_labels: boolean
  show_rings: boolean
  show_trails: boolean
  show_skeleton: boolean
  show_map: boolean
  show_cards: boolean
  show_topbar: boolean
  show_shuttle: boolean
  show_events: boolean
  show_3d: boolean
  // details
  show_rally_time: boolean
  show_shot_count: boolean
  show_shuttle_panel: boolean
  show_score: boolean
  show_energy: boolean
  show_card_stats: boolean
  show_shot_labels: boolean
  show_shot_speed: boolean
  show_landing: boolean
  show_smash_radar: boolean
  show_banner: boolean
  show_reason: boolean
  show_formation: boolean
  show_rally_path: boolean
  // layout
  topbar_pos: 'left' | 'center'
  map_pos: 'auto' | Corner
  cards_pos: 'auto' | Corner
  // club
  club_name: string
  logo: string
  logo_pos: Corner
}

export interface HudTemplate {
  name: string
  hud: HudSettings
}

export interface HudPreviewRequest {
  hud: HudSettings
  corners: Point[]
  mode: Mode
  t: number
  team_names: string[]
  player_names: string[]
  scene: 'rally' | 'point'
  /** as in JobSettings: the preview shows the players chosen at setup */
  player_boxes?: [number, number, number, number][]
}

export interface JobSettings {
  corners: Point[]
  mode: Mode
  /** which sport profile the analysis runs with (sports.ts); the server defaults to badminton */
  sport?: string
  init_time: number
  team_names: string[]
  player_names: string[]
  hud: HudSettings
  shuttle: boolean
  score_start: [number, number]
  rally_overrides: Record<string, -1 | 0 | 1>
  /** what the owner says of a shot, under the frame of its hit */
  hit_overrides?: Record<string, HitOverride>
  focal?: number | null
  /** [start, end] seconds of the video to analyse; null = all of it */
  trim?: [number, number] | null
  /** known final score (optional) */
  score_final?: [number, number] | null
  /** known scores of the game, one per point (optional), e.g. "1-0 1-1 2-1" */
  score_sequence?: string
  /** racket hands chosen by the user where the analysis got them wrong, by pid */
  handed?: Record<string, Hand>
  /** the players as shown at setup on the frame at init_time, a box per player in pid order
   * ([] or missing: found automatically) */
  player_boxes?: [number, number, number, number][]
}

/** What the owner says of a shot: its name, who played it (a field left out: as the rules found it). */
export interface HitOverride {
  shot?: Shot | null
  pid?: number | null
}

/** 3D camera from the court calibration (+ the projected net, to check it). */
export interface CameraInfo {
  f: number
  source: 'net' | 'homography' | 'manual' | 'default'
  corner_error: number
  position: [number, number, number]
  tape: Point[]
  posts: [Point, Point][]
}

export interface MemoryReport {
  /** system drive, e.g. "C:" */
  drive: string
  disk_free_gb: number | null
  disk_low: boolean
  /** Windows: RAM + page file still free */
  commit_free_gb: number | null
  /** true: Windows (RAM + page file) ran out, not the graphics card */
  system: boolean
}

export interface Job {
  id: string
  filename: string
  created_at: number
  updated_at: number
  started_at?: number
  finished_at?: number
  status: JobStatus
  stage: 'detect' | 'shuttle' | 'track' | 'render' | 'done' | null
  progress: number
  error: string | null
  /** set when the analysis ran out of memory: what to free (see backend memory.py) */
  error_memory?: MemoryReport | null
  meta: { fps: number; n_frames: number; width: number; height: number; duration_s: number }
  settings: JobSettings | null
  has_output: boolean
  /** the analysis was asked to stop and is about to (a few seconds) */
  cancelling?: boolean
  /** ... and the job will be deleted as soon as it has */
  deleting?: boolean
  /** while a new run is queued or processing: the settings of the result the job already has,
   *  which a cancel brings back */
  result_settings?: JobSettings | null
  /** when the last run was cancelled (cleared by the next start) */
  cancelled_at?: number | null
  /** ... and its settings, to start it again as it was */
  cancelled_settings?: JobSettings | null
  /** false: the run (queued, processing or last done) corrects the results without drawing the video */
  render?: boolean
  /** the run (queued, processing or last done) only draws the video again, from the results it has */
  redraw?: boolean
  /** the HUD video was drawn before the last corrections: it shows the previous results */
  video_stale?: boolean
  /** when the video on disk was drawn */
  video_at?: number | null
  /** why the last correction could not be computed (the result it was correcting is still shown) */
  correct_error?: string | null
}

export interface PreviewPlayer {
  pid: number
  side: number
  bbox: [number, number, number, number]
  conf: number
  court: Point
}

/** Somebody seen on the players' frame, player or not. */
export interface PreviewPerson {
  bbox: [number, number, number, number]
  conf: number
  court: Point
  /** the side whose player they could be; null: too far from the court to be followed */
  side: number | null
}

export interface PlayerStats {
  pid: number
  name: string
  team: string
  side: number
  color: string
  distance_m: number
  avg_speed_kmh: number
  max_speed_kmh: number
  time_moving_pct: number
  sprints: number
  energy_min: number
  energy_end: number
  detection_rate_pct: number
  zones: { front: number; mid: number; back: number }
  heatmap: { x0: number; y0: number; cell: number; nx: number; ny: number; values: number[][] }
  track: [number, number, number, number][]
}

/** shots shown; `detail` keeps the stroke the rules reason on (a half smash is a smash, a slice a drop...) */
export type Shot =
  | 'serve_short'
  | 'serve_long'
  | 'serve'
  | 'smash'
  | 'half_smash'
  | 'net_kill'
  | 'clear'
  | 'drop'
  | 'slice'
  | 'reverse_slice'
  | 'drive'
  | 'push'
  | 'block'
  | 'lift'
  | 'net_shot'
  | 'net_spin'
  | 'unknown'
/** how a shot was played; '' when the picture does not tell */
/** racket hand of a player */
export type Hand = 'right' | 'left'
export type Stroke = 'forehand' | 'backhand' | 'around_head' | ''
export type Course = 'straight' | 'middle' | 'cross' | ''
export type ContactHeight = 'high' | 'mid' | 'low' | 'very_low' | ''

export interface HitInfo {
  t: number
  frame: number
  pid: number
  side: number
  shot: Shot
  /** the stroke the rules found, before its finer name (smash for a half smash, drop for a slice...) */
  detail?: string
  /** side of the body the shuttle was taken on (analyses made before this was read: absent) */
  stroke?: Stroke
  /** where it was sent, across the court */
  course?: Course
  /** contact height against the net tape */
  height?: ContactHeight
  /** how high the hitter's feet were off the floor (m), 0 when not jumping */
  jump_m?: number
  speed_kmh: number
  contact: string
  direction: string
  inferred: boolean
  /** its name or its player comes from the owner */
  reviewed?: boolean
  flight_ok: boolean
  contact_z: number
  apex_m: number
  net_clear_m: number | null
  elevation_deg: number | null
}

export interface RallyInfo {
  index: number
  key: string
  start_t: number
  end_t: number
  duration_s: number
  shots: number
  winner_side: number
  /** what the detection said, under a manual correction (analyses made before it was kept: absent) */
  auto_winner_side?: number
  reason: 'winner' | 'out' | 'net' | 'undetermined' | 'manual' | 'cut'
  confident: boolean
  landing: [number, number] | null
  landing_in: boolean | null
  landing_source: 'seen' | '3d' | ''
  score_after: [number, number]
  hits: HitInfo[]
}

export interface EventStats {
  camera: CameraInfo | null
  flights_3d_pct: number
  landings_3d: number
  landings_seen: number
  shuttle_visible_pct: number
  score_start: [number, number]
  score_end: [number, number]
  rallies: RallyInfo[]
  rally_count: number
  shots_total: number
  avg_shots_per_rally: number
  longest_rally_shots: number
  points: [number, number]
  players: Record<
    string,
    {
      shots: number
      by_type: Partial<Record<Shot, number>>
      by_stroke?: Partial<Record<Exclude<Stroke, ''>, number>>
      /** racket hand, read from the wrist nearest to the shuttle on the player's hits */
      handed?: Hand
      smash_max_kmh: number
      smash_avg_kmh: number
      points_won: number
      errors: number
      net_clear_avg_m: number | null
      overhead_contact_avg_m: number | null
    }
  >
}

/** Text in both UI languages (the coaching texts come from knowledge/coaching.yaml). */
export type Text = Record<'fr' | 'en', string>
export type Confidence = 'high' | 'medium' | 'low'
/** who an advice is written for; estimated per player from the measures */
export type CoachLevel = 'beginner' | 'intermediate' | 'advanced'

export interface CoachItem {
  id: string
  kind: 'tip' | 'good'
  side: number
  pid: number
  title: Text
  text: Text
  /** advice for the player's estimated level */
  advice: Text | null
  /** the advice of every level, when it differs from one to the next */
  advice_levels?: Partial<Record<CoachLevel, Text>> | null
  confidence: Confidence
  score: number
  value: number | null
  /** moments of the video (s) the item is based on */
  evidence: number[]
}

export interface CoachCause {
  id: string
  /** side that should learn from it (-1: nobody in particular) */
  against: number
  pid: number
  t: number
  text: Text
}

export interface CoachPoint {
  rally: number
  key: string
  t: number
  start_t: number
  winner_side: number
  loser_side: number
  outcome:
    'winner' | 'winner_unseen' | 'forced_error' | 'unforced_error' | 'service_fault' | 'serve' | 'unknown' | 'manual'
  decider: number
  confidence: Confidence
  headline: Text
  causes: CoachCause[]
}

export interface CoachTally {
  winner: number
  forced_error: number
  unforced_error: number
  unknown: number
}

/** one line of a side's game plan: a weakness of the opponents to play on, or an own weapon to use */
export interface CoachPlan {
  id: string
  kind: 'exploit' | 'use'
  /** the player it is about (-1: the pair) */
  pid: number
  text: Text
  confidence: Confidence
  evidence: number[]
}

export interface CoachMetrics {
  return_lift_share?: number
  receive_depth_m?: number
  serve_depth_m?: number
  high_attack_share?: number
  smash_cross_share?: number
  drop_depth_m?: number
  front_contact_m?: number
  defence_depth_m?: number
  front_depth_m?: number
  error_rate?: number
  lift_depth_m?: number
  net_clear_m?: number
  serve_clear_m?: number
  overhead_contact_m?: number
  lifts_share?: number
  smash_max_kmh?: number
  winners?: number
  unforced?: number
  forced?: number
  hip_lowering?: number
  stance_m?: number
  split_step_rate?: number
  racket_up_rate?: number
  first_step_s?: number
  base_dist_m?: number
}

export interface CoachReport {
  version: number
  points: CoachPoint[]
  teams: {
    side: number
    name: string
    metrics: Record<string, number>
    items: CoachItem[]
    priorities: CoachItem[]
    strengths: CoachItem[]
    /** what to play against the other side (analyses made before the game plan have none) */
    plan?: CoachPlan[]
    level?: CoachLevel
    won: CoachTally
    lost: CoachTally
  }[]
  players: Record<
    string,
    {
      metrics: CoachMetrics
      /** estimated: from this player's measures; otherwise the pair's level */
      level?: { value: CoachLevel; estimated: boolean; score: number | null }
      items: CoachItem[]
    }
  >
}

export interface Stats {
  fps: number
  n_frames: number
  duration_s: number
  mode: Mode
  players: PlayerStats[]
  teams: {
    side: number
    name: string
    players: number[]
    distance_m: number
    formations_pct?: { transition: number; front_back: number; side_by_side: number }
  }[]
  events: EventStats | null
  coach?: CoachReport | null
  settings?: JobSettings
  /** how long the last run took: the analysis (from the caches or not), and drawing the video */
  timings?: { analyse_s: number; from_cache: boolean; render_s: number | null }
}

/** match.json, the part the app itself uses to write tables (schema/badminton.match.schema.json has it all). */
export interface MatchFile {
  format: string
  version: string
  sport: string
  match: { mode: string | null; score: { start: number[] | null; end: number[] | null } | null }
  teams: { id: string; name: string | null; points: number | null; distance_m: number | null }[]
  players: {
    id: string
    name: string | null
    team: string | null
    stats: Record<string, number | null>
    shots_by_type: Record<string, number> | null
  }[]
  events: Record<string, string | number | boolean | number[] | null>[]
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* not json */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

const post = (url: string, body: unknown) =>
  fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

/** Message of the error when a request got no answer at all: the server is not running. */
export const NO_ANSWER = 'network error'

export const api = {
  health: () =>
    fetch('/api/health').then((r) => json<{ ok: boolean; gpu: boolean; device: string; shuttle_model: boolean }>(r)),
  jobs: () => fetch('/api/jobs').then((r) => json<Job[]>(r)),
  /** everything the analysis knows about [t0, t1] (s) in 3D, for the replay */
  replay: (id: string, t0: number, t1: number) =>
    fetch(`/api/jobs/${id}/replay?t0=${t0.toFixed(2)}&t1=${t1.toFixed(2)}`).then((r) => json<ReplayScene>(r)),
  job: (id: string) => fetch(`/api/jobs/${id}`).then((r) => json<Job>(r)),
  /** `pending`: the job was being analysed; it is deleted once the analysis has stopped (seconds) */
  remove: (id: string) =>
    fetch(`/api/jobs/${id}`, { method: 'DELETE' }).then((r) => json<{ ok: boolean; pending: boolean }>(r)),
  /** Stop the analysis of a job (queued or processing); answers the job as it is afterwards. */
  cancel: (id: string) => fetch(`/api/jobs/${id}/cancel`, { method: 'POST' }).then((r) => json<Job>(r)),
  stats: (id: string) => fetch(`/api/jobs/${id}/stats`).then((r) => json<Stats>(r)),
  /** the analysis in NitoMatch's public format (docs/match-format.md) */
  matchFile: (id: string) => fetch(`/api/jobs/${id}/match.json`).then((r) => json<MatchFile>(r)),
  matchFileUrl: (id: string) => `/api/jobs/${id}/match.json?download=true`,
  /** the analysis as one file for another computer: its preparation, its results or everything */
  bundleUrl: (id: string, kind: 'setup' | 'results' | 'analysis') => `/api/jobs/${id}/bundle?kind=${kind}`,
  /** a bundle brought into this analysis (the same video, dropped here): answers the job as it is then */
  importBundle: (id: string, file: File) =>
    fetch(`/api/jobs/${id}/import`, { method: 'PUT', body: file }).then((r) => json<Job>(r)),
  snap: (id: string, corners: Point[], t: number) =>
    post(`/api/jobs/${id}/court/snap`, { corners, t }).then((r) =>
      json<{ corners: Point[]; score: number; score_before: number }>(r),
    ),
  camera: (id: string, corners: Point[], focal: number | null) =>
    post(`/api/jobs/${id}/court/camera`, { corners, focal }).then((r) => json<CameraInfo>(r)),
  preview: (id: string, corners: Point[], mode: Mode, t: number) =>
    post(`/api/jobs/${id}/players/preview`, { corners, mode, t }).then((r) =>
      json<{ ok: boolean; players: PreviewPlayer[]; detections?: PreviewPerson[] }>(r),
    ),
  start: (id: string, settings: JobSettings) => post(`/api/jobs/${id}/start`, settings).then((r) => json<Job>(r)),
  /** the results computed again with what the owner corrects (seconds: the video is not drawn again) */
  correct: (id: string, changes: Partial<JobSettings>) =>
    post(`/api/jobs/${id}/correct`, changes).then((r) => json<Job>(r)),
  /** the HUD video drawn again from the corrected results */
  redraw: (id: string) => post(`/api/jobs/${id}/render`, {}).then((r) => json<Job>(r)),
  /** The real HUD on a frame of the video (JPEG blob), for the live preview. */
  async hudPreview(id: string, req: HudPreviewRequest, signal?: AbortSignal): Promise<Blob> {
    const r = await fetch(`/api/jobs/${id}/hud/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
      signal,
    })
    if (!r.ok) await json(r)
    return r.blob()
  },
  async uploadLogo(file: File): Promise<{ id: string; width: number; height: number }> {
    const form = new FormData()
    form.append('file', file)
    return json(await fetch('/api/assets/logo', { method: 'POST', body: form }))
  },
  assetUrl: (assetId: string) => `/api/assets/${assetId}.png`,
  templates: () => fetch('/api/hud/templates').then((r) => json<HudTemplate[]>(r)),
  saveTemplate: (name: string, hud: HudSettings) =>
    post('/api/hud/templates', { name, hud }).then((r) => json<HudTemplate[]>(r)),
  deleteTemplate: (name: string) =>
    fetch(`/api/hud/templates/${encodeURIComponent(name)}`, { method: 'DELETE' }).then((r) => json<HudTemplate[]>(r)),
  frameUrl: (id: string, t: number) => `/api/jobs/${id}/frame?t=${t.toFixed(2)}`,
  thumbUrl: (id: string) => `/api/jobs/${id}/thumbnail`,
  videoUrl: (id: string, v?: number) => `/api/jobs/${id}/video${v ? `?v=${v}` : ''}`,
  downloadUrl: (id: string) => `/api/jobs/${id}/video?download=true`,

  /** Upload with progress (fetch has no upload progress events). */
  upload(file: File, onProgress: (frac: number) => void): Promise<Job> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      const form = new FormData()
      form.append('file', file)
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText))
        // what the interface's own server answers when it cannot reach the API
        else if (xhr.status >= 502 && xhr.status <= 504) reject(new Error(NO_ANSWER))
        else {
          let msg = `${xhr.status}`
          try {
            msg = JSON.parse(xhr.responseText).detail ?? msg
          } catch {
            /* ignore */
          }
          reject(new Error(msg))
        }
      }
      xhr.onerror = () => reject(new Error(NO_ANSWER))
      xhr.open('POST', '/api/jobs')
      xhr.send(form)
    })
  },
}

export function fmtDuration(s: number): string {
  const m = Math.floor(s / 60)
  const sec = Math.floor(s % 60)
  return `${m}:${sec.toString().padStart(2, '0')}`
}
