/**
 * Sports NitoMatch knows about. Badminton and five-a-side football have an analysis engine.
 * Beach tennis runs the whole app — court calibration, players, HUD, 3D — but its ball is not
 * tracked yet, so its events and score stay empty: `preview` says so. The others are listed
 * (greyed out) so the site shows where the project is going. Adding a sport means adding its
 * engine on the backend and its screens here: see docs/architecture.md.
 */
export type SportId =
  'badminton' | 'football' | 'beach_tennis' | 'tennis' | 'padel' | 'squash' | 'table_tennis' | 'volleyball'

/** available: everything works · preview: the app runs, part of the analysis is missing */
export type SportStatus = 'available' | 'preview' | 'planned'

export interface Sport {
  id: SportId
  status: SportStatus
  /** route of the analysis app for this sport */
  route?: string
  /** players per side */
  formats: string
  /** what is tracked besides the players */
  object: 'shuttle' | 'ball'
  /** how points are scored, as the backend names it (absent for a sport that counts goals) */
  scoring?: 'rally21' | 'tennis'
}

export type AvailableSport = Sport & { route: string }

/** the sport whose app was opened last on this browser: where "Open the app" goes */
const LAST_KEY = 'nitomatch.sport'
export function rememberSport(id: SportId): void {
  try {
    localStorage.setItem(LAST_KEY, id)
  } catch {
    /* storage unavailable */
  }
}
export function lastSport(): AvailableSport {
  let id: string | null = null
  try {
    id = localStorage.getItem(LAST_KEY)
  } catch {
    /* storage unavailable */
  }
  return AVAILABLE.find((s) => s.id === id) ?? AVAILABLE[0]
}

export const SPORTS: Sport[] = [
  {
    id: 'badminton',
    status: 'available',
    route: '/badminton',
    formats: '1v1 · 2v2',
    object: 'shuttle',
    scoring: 'rally21',
  },
  { id: 'football', status: 'available', route: '/football', formats: '5v5', object: 'ball' },
  {
    id: 'beach_tennis',
    status: 'preview',
    route: '/beach-tennis',
    formats: '2v2 · 1v1',
    object: 'ball',
    scoring: 'tennis',
  },
  { id: 'tennis', status: 'planned', formats: '1v1 · 2v2', object: 'ball', scoring: 'tennis' },
  { id: 'padel', status: 'planned', formats: '2v2', object: 'ball', scoring: 'tennis' },
  { id: 'squash', status: 'planned', formats: '1v1', object: 'ball', scoring: 'rally21' },
  { id: 'table_tennis', status: 'planned', formats: '1v1 · 2v2', object: 'ball', scoring: 'rally21' },
  { id: 'volleyball', status: 'planned', formats: '6v6 · 2v2', object: 'ball', scoring: 'rally21' },
]

/** the sports whose app can be opened today (a preview counts), each with its address */
export const AVAILABLE = SPORTS.filter((s): s is AvailableSport => s.status !== 'planned' && !!s.route)

export function sportById(id: string): Sport | undefined {
  return SPORTS.find((s) => s.id === id)
}
