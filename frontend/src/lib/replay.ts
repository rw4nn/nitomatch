/**
 * 3D replay of a moment of a match: data sent by GET /api/jobs/:id/replay (backend
 * nitobad/replay.py), or built from the synthetic match in the demo (lib/sim/replay.ts).
 * Court metres, x across (0..6.1), y along (0..13.4, net at 6.7), z up.
 */
import type { Mode, Text } from './api'

export type V3 = [number, number, number]

export interface ReplayPlayer {
  pid: number
  name: string
  side: number
  color: string
  /** ground position per frame */
  pos: ([number, number] | null)[]
  /** 17 COCO keypoints x 3 per frame (null for an unseen keypoint), null without a skeleton */
  joints: ((number | null)[] | null)[]
}

export interface ReplayHit {
  t: number
  pid: number
  side: number
  shot: string
  speed_kmh: number
  inferred: boolean
}

export interface ReplayRally {
  index: number
  key: string
  start_t: number
  end_t: number
  winner_side: number
  reason: string
  landing: [number, number] | null
  landing_in: boolean | null
  landing_t: number | null
  score_before: [number, number]
  score_after: [number, number]
  headline: Text | null
}

/** where a shuttle position comes from */
export const SRC = { none: 0, fit: 1, plane: 2, rough: 3, interp: 4 } as const

export interface ReplayScene {
  version: number
  /** the sport the scene was built for (sports.ts) */
  sport: string
  /** frames per second of the arrays */
  fps: number
  /** video time of frame 0 (s) */
  t0: number
  n: number
  mode: Mode
  teams: string[]
  court: { width: number; length: number; net_y: number; net_post_h: number; net_center_h: number }
  /** the camera that filmed the video */
  camera: { position: V3; target: V3; up: V3; fov: number; aspect: number } | null
  players: ReplayPlayer[]
  shuttle: (V3 | null)[]
  shuttle_src: number[]
  hits: ReplayHit[]
  rallies: ReplayRally[]
  quality: { joints_pct: number; shuttle_fit_pct: number; shuttle_est_pct: number }
  /** demo: built from the synthetic match */
  simulated?: boolean
}

export interface ReplayRequest {
  t0: number
  t1: number
  /** rally the interval was opened from */
  rally?: number
}

// ------------------------------------------------------------------ helpers
export const BONES: [number, number][] = [
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
]

const lerp = (a: number, b: number, u: number) => a + (b - a) * u

/**
 * Joints with every keypoint filled for every frame that has a skeleton: unseen keypoints
 * take their last / next seen position relative to the hips, or a default body shape.
 * Frames without any skeleton reuse the nearest one (moved with the player) up to 1 s away.
 */
export function resolveJoints(p: ReplayPlayer, fps: number): (Float32Array | null)[] {
  const n = p.joints.length
  const out: (Float32Array | null)[] = new Array(n).fill(null)
  const centre = (j: (number | null)[]) => [
    ((j[33] ?? 0) + (j[36] ?? 0)) / 2,
    ((j[34] ?? 0) + (j[37] ?? 0)) / 2,
    ((j[35] ?? 0) + (j[38] ?? 0)) / 2,
  ]
  // relative offsets of each keypoint to the hip centre, last seen
  const rel: (number[] | null)[] = new Array(17).fill(null)
  const fill = (i: number) => {
    const j = p.joints[i]
    if (!j) return
    const c = centre(j)
    const f = new Float32Array(51)
    for (let k = 0; k < 17; k++) {
      const x = j[k * 3]
      if (x !== null && j[k * 3 + 1] !== null && j[k * 3 + 2] !== null) {
        f[k * 3] = x
        f[k * 3 + 1] = j[k * 3 + 1] as number
        f[k * 3 + 2] = j[k * 3 + 2] as number
        rel[k] = [x - c[0], (j[k * 3 + 1] as number) - c[1], (j[k * 3 + 2] as number) - c[2]]
      } else {
        const r = rel[k] ?? DEFAULT_REL[k]
        f[k * 3] = c[0] + r[0]
        f[k * 3 + 1] = c[1] + r[1]
        f[k * 3 + 2] = c[2] + r[2]
      }
    }
    out[i] = f
  }
  for (let i = 0; i < n; i++) fill(i)
  // frames without a skeleton: nearest one, moved to the current position
  const maxGap = Math.round(fps)
  for (let i = 0; i < n; i++) {
    if (out[i]) continue
    let best = -1
    for (let d = 1; d <= maxGap; d++) {
      if (i - d >= 0 && p.joints[i - d]) {
        best = i - d
        break
      }
      if (i + d < n && p.joints[i + d]) {
        best = i + d
        break
      }
    }
    const pos = p.pos[i]
    if (best < 0 || !pos || !out[best] || !p.pos[best]) continue
    const src = out[best] as Float32Array
    const dx = pos[0] - (p.pos[best] as [number, number])[0]
    const dy = pos[1] - (p.pos[best] as [number, number])[1]
    const f = new Float32Array(51)
    for (let k = 0; k < 17; k++) {
      f[k * 3] = src[k * 3] + dx
      f[k * 3 + 1] = src[k * 3 + 1] + dy
      f[k * 3 + 2] = src[k * 3 + 2]
    }
    out[i] = f
  }
  return out
}

/** a standing body around the hip centre (x across, y along, z up), facing +y */
const DEFAULT_REL: number[][] = [
  [0, 0.08, 0.66],
  [-0.03, 0.06, 0.69],
  [0.03, 0.06, 0.69],
  [-0.07, 0, 0.67],
  [0.07, 0, 0.67],
  [-0.19, 0, 0.5],
  [0.19, 0, 0.5],
  [-0.24, 0.05, 0.22],
  [0.24, 0.05, 0.22],
  [-0.24, 0.15, 0.02],
  [0.24, 0.15, 0.02],
  [-0.11, 0, 0],
  [0.11, 0, 0],
  [-0.13, 0.08, -0.45],
  [0.13, 0.08, -0.45],
  [-0.15, 0, -0.85],
  [0.15, 0, -0.85],
]

/** default skeleton at a ground position (no keypoints at all) */
export function standingJoints(x: number, y: number, facing: number): Float32Array {
  const f = new Float32Array(51)
  for (let k = 0; k < 17; k++) {
    const r = DEFAULT_REL[k]
    f[k * 3] = x + r[0]
    f[k * 3 + 1] = y + r[1] * facing
    f[k * 3 + 2] = 0.92 + r[2]
  }
  return f
}

export function lerpArr(a: Float32Array, b: Float32Array, u: number, out: Float32Array): Float32Array {
  for (let i = 0; i < a.length; i++) out[i] = lerp(a[i], b[i], u)
  return out
}
