<script setup lang="ts">
import { computed, nextTick, onMounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute, useRouter } from 'vue-router'
import CourtCanvas from '../components/CourtCanvas.vue'
import HudDesigner from '../components/HudDesigner.vue'
import HudPreview from '../components/HudPreview.vue'
import {
  api,
  type CameraInfo,
  type HudPreviewRequest,
  type HudSettings,
  type Job,
  type Mode,
  type Point,
  type PreviewPerson,
  type PreviewPlayer,
} from '../lib/api'
import { defaultHud, playerColors, withDefaults } from '../lib/hud'
import { type Box, others, replace, restore } from '../lib/pick'
import { useSport } from '../lib/sport'
import { badStep, parseScores } from '../lib/score'

const { t, tm, n, locale } = useI18n()
const route = useRoute()
const router = useRouter()
const { id: sportId, names: sportRoutes } = useSport()
const id = route.params.id as string

type Step = 'clip' | 'court' | 'players' | 'hud' | 'run'
const STEPS: Step[] = ['clip', 'court', 'players', 'hud', 'run']
const step = ref<Step>('clip')

const job = ref<Job | null>(null)
const loadError = ref('')
const time = ref(0)
const frameTime = ref(0)
const corners = ref<Point[]>([])
const mode = ref<Mode>('doubles')
const teamNames = ref<string[]>(['', ''])
const playerNames = ref<string[]>(['', '', '', ''])
const hud = reactive<HudSettings>(defaultHud((locale.value as 'fr' | 'en') ?? 'fr'))
const scene = ref<'rally' | 'point'>('rally')
const shuttle = ref(true)
const shuttleModel = ref(true)
const scoreStart = ref<[number, number]>([0, 0])
/** optional: only a part of the video is analysed */
const trim = ref<[number, number] | null>(null)
/** optional known score: nothing, the final score, or every score of the game */
const scoreMode = ref<'none' | 'final' | 'sequence'>('none')
const scoreFinal = ref<[number, number]>([21, 0])
const scoreSequence = ref('')
const overrides = ref<Record<string, -1 | 0 | 1>>({})
const camera = ref<CameraInfo | null>(null)
const cameraBusy = ref(false)
const autoFocal = ref<number | null>(null) // focal length found automatically
const manualFocal = ref<number | null>(null) // user adjustment (null = automatic)
const players = ref<PreviewPlayer[] | null>(null)
/** everybody seen on the players' frame: the user can point at the right person */
const people = ref<PreviewPerson[]>([])
/** a player's box clicked: the next person clicked takes its place */
const selectedSlot = ref<number | null>(null)
/** players chosen earlier (an earlier run, a draft), put back once found again on their frame */
interface Picked {
  t: number
  corners: Point[]
  mode: Mode
  boxes: Box[]
}
const savedRef = ref<Picked | null>(null)
// the players shown are the choice from now on (kept in the draft)
watch(players, (now) => {
  if (now)
    savedRef.value = { t: frameTime.value, corners: corners.value, mode: mode.value, boxes: now.map((p) => p.bbox) }
})
const otherPeople = computed(() =>
  step.value === 'players' && players.value ? others(people.value, players.value) : [],
)
function pickOther(i: number) {
  const person = otherPeople.value[i]
  if (!players.value || !person) return
  players.value = replace(players.value, person, selectedSlot.value)
  selectedSlot.value = null
}
function pickPlayer(pid: number) {
  selectedSlot.value = selectedSlot.value === pid ? null : pid
}
/** the players shown, or else those chosen earlier for this very frame, court and format (a
 * reload, then straight to the launch) */
const playerBoxes = computed<Box[]>(() => {
  if (players.value) return players.value.map((p) => p.bbox)
  const s = savedRef.value
  const same =
    s && s.t === frameTime.value && s.mode === mode.value && JSON.stringify(s.corners) === JSON.stringify(corners.value)
  return same ? s.boxes : []
})
const previewFailed = ref(false)
const busy = ref<'snap' | 'detect' | 'start' | null>(null)
const message = ref('')
const error = ref('')

const cornerLabels = computed(() => tm('setup.cornerNames') as unknown as string[])
const frameSrc = computed(() => api.frameUrl(id, frameTime.value))
const nPlayers = computed(() => (mode.value === 'singles' ? 2 : 4))
const colorsNow = computed(() => playerColors(hud, mode.value))
const colored = computed(() =>
  (players.value ?? []).map((p) => ({
    ...p,
    color: colorsNow.value[p.pid] ?? '#fff',
    name: playerNames.value[p.pid]?.trim() || defaultName(p.pid),
  })),
)

// a bundle made on another computer from this same video (the Export tab of its results): a preparation fills
// these pages, results open at once
const bundleInput = ref<HTMLInputElement>()
const importing = ref(false)
const importError = ref('')
async function importBundle(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file) return
  importing.value = true
  importError.value = ''
  try {
    const imported = await api.importBundle(id, file)
    // what was typed here before gives way to what was brought
    try {
      localStorage.removeItem(DRAFT_KEY)
    } catch {
      /* no storage */
    }
    draftReady = false
    if (imported.status === 'done') router.push({ name: 'job', params: { id } })
    else location.reload()
  } catch (e) {
    importError.value = (e as Error).message
  } finally {
    importing.value = false
  }
}

function defaultName(pid: number) {
  const per = nPlayers.value / 2
  return pid < per ? `A${pid + 1}` : `B${pid - per + 1}`
}

onMounted(async () => {
  try {
    const j = await api.job(id)
    job.value = j
    // a run that was cancelled: its settings were typed last, they are the ones to carry on from
    const s = j.cancelled_settings ?? j.settings
    time.value = s?.init_time ?? Math.min(3, j.meta.duration_s / 2)
    frameTime.value = time.value
    if (s) {
      corners.value = s.corners
      mode.value = s.mode
      teamNames.value = [...s.team_names, '', ''].slice(0, 2)
      playerNames.value = [...s.player_names, '', '', '', ''].slice(0, 4)
      Object.assign(hud, withDefaults(s.hud, hud.lang))
      shuttle.value = s.shuttle ?? true
      scoreStart.value = s.score_start ?? [0, 0]
      overrides.value = s.rally_overrides ?? {}
      manualFocal.value = s.focal ?? null
      trim.value = s.trim ?? null
      if (s.player_boxes?.length)
        savedRef.value = { t: time.value, corners: s.corners, mode: s.mode, boxes: s.player_boxes }
      if (s.score_sequence) {
        scoreMode.value = 'sequence'
        scoreSequence.value = s.score_sequence
      } else if (s.score_final) {
        scoreMode.value = 'final'
        scoreFinal.value = s.score_final
      }
      visited.value = new Set<Step>(STEPS) // settings of an earlier run: every step was done
    }
    restoreDraft()
    draftReady = true
    api
      .health()
      .then((h) => (shuttleModel.value = h.shuttle_model))
      .catch(() => {})
  } catch (e) {
    loadError.value = (e as Error).message
  }
})

// ------------------------------------------------------------- draft
// what was entered is kept in the browser until the analysis starts (reload, closed tab)
const DRAFT_KEY = `nitobad:draft:${id}`
let draftReady = false
let draftTimer: number | undefined
interface Draft {
  step: Step
  time: number
  corners: Point[]
  mode: Mode
  teamNames: string[]
  playerNames: string[]
  hud: HudSettings
  shuttle: boolean
  scoreStart: [number, number]
  focal: number | null
  trim?: [number, number] | null
  scoreMode?: 'none' | 'final' | 'sequence'
  scoreFinal?: [number, number]
  scoreSequence?: string
  picked?: Picked | null
}
function restoreDraft() {
  try {
    const raw = localStorage.getItem(DRAFT_KEY)
    if (!raw) return
    const d = JSON.parse(raw) as Draft
    time.value = frameTime.value = d.time
    corners.value = d.corners
    mode.value = d.mode
    teamNames.value = d.teamNames
    playerNames.value = d.playerNames
    Object.assign(hud, withDefaults(d.hud, hud.lang))
    shuttle.value = d.shuttle
    scoreStart.value = d.scoreStart
    manualFocal.value = d.focal
    trim.value = d.trim ?? trim.value
    scoreMode.value = d.scoreMode ?? scoreMode.value
    scoreFinal.value = d.scoreFinal ?? scoreFinal.value
    scoreSequence.value = d.scoreSequence ?? scoreSequence.value
    if (d.picked) savedRef.value = d.picked
    if (d.corners.length === 4 || d.step === 'clip') {
      visited.value = new Set<Step>(STEPS.slice(0, STEPS.indexOf(d.step) + 1))
      step.value = d.step
    }
  } catch {
    /* no storage or a corrupt draft: start from the saved settings */
  }
}
watch(
  () => [
    step.value,
    time.value,
    corners.value,
    mode.value,
    teamNames.value,
    playerNames.value,
    { ...hud },
    shuttle.value,
    scoreStart.value,
    manualFocal.value,
    trim.value,
    scoreMode.value,
    scoreFinal.value,
    scoreSequence.value,
    playerBoxes.value,
  ],
  () => {
    if (!draftReady) return
    clearTimeout(draftTimer)
    draftTimer = window.setTimeout(() => {
      const d: Draft = {
        step: step.value,
        time: time.value,
        corners: corners.value,
        mode: mode.value,
        teamNames: teamNames.value,
        playerNames: playerNames.value,
        hud: { ...hud },
        shuttle: shuttle.value,
        scoreStart: scoreStart.value,
        focal: manualFocal.value,
        trim: trim.value,
        scoreMode: scoreMode.value,
        scoreFinal: scoreFinal.value,
        scoreSequence: scoreSequence.value,
        picked: savedRef.value,
      }
      try {
        localStorage.setItem(DRAFT_KEY, JSON.stringify(d))
      } catch {
        /* storage full or blocked: the draft is only a convenience */
      }
    }, 300)
  },
  { deep: true },
)
function clearDraft() {
  try {
    localStorage.removeItem(DRAFT_KEY)
  } catch {
    /* ignore */
  }
}

// ------------------------------------------------------------- steps
const stepIndex = computed(() => STEPS.indexOf(step.value))
const visited = ref(new Set<Step>(['court']))
watch(step, (s) => visited.value.add(s))
// a new step starts at the top of the panel
const sideBody = ref<HTMLElement | null>(null)
watch(step, () => nextTick(() => sideBody.value?.scrollTo({ top: 0 })))
const done = computed<Record<Step, boolean>>(() => ({
  clip: visited.value.has('court'),
  court: corners.value.length === 4,
  players: !!players.value,
  hud: visited.value.has('hud'),
  run: false,
}))
const canOpen = (s: Step) => s === 'clip' || s === 'court' || corners.value.length === 4
function go(s: Step) {
  if (canOpen(s)) step.value = s
}
const next = () => go(STEPS[Math.min(STEPS.length - 1, stepIndex.value + 1)])
const prev = () => go(STEPS[Math.max(0, stepIndex.value - 1)])

// debounce frame reloads while scrubbing
let timer: number | undefined
watch(time, (v) => {
  clearTimeout(timer)
  timer = window.setTimeout(() => (frameTime.value = v), 180)
})
// any change to what identifies players invalidates the preview
watch([corners, frameTime, mode], () => {
  players.value = null
  people.value = []
  selectedSlot.value = null
  previewFailed.value = false
})

// 3D camera check: recomputed (debounced) when the corners or the focal change
let camTimer: number | undefined
let camSeq = 0
async function refreshCamera(focal: number | null) {
  if (corners.value.length !== 4) {
    camera.value = null
    return
  }
  const seq = ++camSeq
  cameraBusy.value = true
  try {
    if (autoFocal.value === null && focal !== null) {
      autoFocal.value = (await api.camera(id, corners.value, null)).f
    }
    const c = await api.camera(id, corners.value, focal)
    if (seq !== camSeq) return
    camera.value = c
    if (focal === null) autoFocal.value = c.f
  } catch {
    if (seq === camSeq) camera.value = null
  } finally {
    if (seq === camSeq) cameraBusy.value = false
  }
}
watch(
  corners,
  (now, before) => {
    // new corners: the automatic focal must be found again
    if (before && JSON.stringify(now) !== JSON.stringify(before)) {
      autoFocal.value = null
      if (before.length === 4) manualFocal.value = null
    }
    clearTimeout(camTimer)
    camTimer = window.setTimeout(() => refreshCamera(manualFocal.value), 400)
  },
  { immediate: true },
)
watch(manualFocal, (f) => {
  clearTimeout(camTimer)
  camTimer = window.setTimeout(() => refreshCamera(f), 250)
})
const focalRange = computed(() => {
  const f0 = autoFocal.value ?? camera.value?.f ?? 1000
  return { min: Math.round(f0 * 0.6), max: Math.round(f0 * 1.6) }
})

// live HUD preview request (the backend draws the real HUD on the current frame)
const previewRequest = computed<HudPreviewRequest | null>(() =>
  corners.value.length === 4
    ? {
        hud: { ...hud, team_colors: [...hud.team_colors] as [string, string], player_colors: [...hud.player_colors] },
        corners: corners.value,
        mode: mode.value,
        t: frameTime.value,
        team_names: teamNames.value,
        player_names: playerNames.value.slice(0, nPlayers.value),
        scene: scene.value,
        player_boxes: playerBoxes.value,
      }
    : null,
)

function fmt(s: number) {
  const m = Math.floor(s / 60)
  return `${m}:${(s % 60).toFixed(1).padStart(4, '0')}`
}

// ------------------------------------------------------------- extract (optional)
const duration = computed(() => job.value?.meta.duration_s ?? 0)
/** part of the video the frame slider moves in (the extract, once chosen) */
const range = computed<[number, number]>(() =>
  step.value !== 'clip' && trim.value ? trim.value : [0, Math.max(0, duration.value - 0.1)],
)
function setTrim(which: 0 | 1, value: number) {
  const cur: [number, number] = trim.value ? [...trim.value] : [0, duration.value]
  cur[which] = Math.min(Math.max(0, value), duration.value)
  if (cur[1] - cur[0] < 2) return
  trim.value = cur[0] <= 0.05 && cur[1] >= duration.value - 0.05 ? null : cur
}
watch(trim, (tr) => {
  if (tr && (time.value < tr[0] || time.value > tr[1])) time.value = Math.min(tr[1], tr[0] + 3)
})
const trimStyle = computed(() => {
  const d = Math.max(duration.value, 1)
  const [a, b] = trim.value ?? [0, d]
  return { left: `${(a / d) * 100}%`, width: `${((b - a) / d) * 100}%` }
})

// ------------------------------------------------------------- known score (optional)
const parsedSequence = computed(() => parseScores(scoreSequence.value))
const sequenceError = computed(() => {
  if (scoreMode.value !== 'sequence') return ''
  const p = parsedSequence.value
  if (p.error) return t('setup.score.badToken', { tok: p.error })
  const k = badStep(p.scores, scoreStart.value)
  if (k >= 0) {
    const prev = k ? p.scores[k - 1] : scoreStart.value
    return t('setup.score.badStep', { s: p.scores[k].join('-'), prev: prev.join('-') })
  }
  return ''
})

async function snap() {
  busy.value = 'snap'
  error.value = ''
  try {
    const r = await api.snap(id, corners.value, frameTime.value)
    corners.value = r.corners
    message.value = t('setup.snapDone', {
      before: Math.round(r.score_before * 100),
      after: Math.round(r.score * 100),
    })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = null
  }
}

/** Find the players on the current frame; if someone is hidden, try a little later
 * (then earlier) in the video and move the frame there. */
const movedTo = ref<number | null>(null)
// a function, not two statements in the template: written without semicolons (Prettier),
// they would no longer parse there
function retryDetect() {
  previewFailed.value = false
  detect()
}

async function detect() {
  if (corners.value.length !== 4 || busy.value) return
  busy.value = 'detect'
  error.value = ''
  movedTo.value = null
  const base = frameTime.value
  const max = Math.max(0, (job.value?.meta.duration_s ?? 0) - 0.1)
  try {
    for (const off of [0, 1, 2, -1, 3, 5, -2, 8]) {
      const t = Math.min(max, Math.max(0, base + off))
      if (off !== 0 && t === base) continue
      if (off !== 0) {
        time.value = t
        frameTime.value = t
      }
      const r = await api.preview(id, corners.value, mode.value, t)
      if (r.ok) {
        people.value = r.detections ?? []
        const s = savedRef.value
        const same =
          s && s.t === t && s.mode === mode.value && JSON.stringify(s.corners) === JSON.stringify(corners.value)
        players.value = same ? restore(r.players, people.value, s.boxes) : r.players
        previewFailed.value = false
        if (off !== 0) movedTo.value = t
        return
      }
    }
    // nobody found anywhere near: back to the frame chosen by the user
    time.value = frameTime.value = base
    await nextTick() // let the "frame changed" reset run first
    previewFailed.value = true
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = null
  }
}
// detection runs by itself on the players step (and again when the frame, the court or the mode change)
let detectTimer: number | undefined
watch([step, corners, frameTime, mode], () => {
  clearTimeout(detectTimer)
  if (step.value !== 'players' || corners.value.length !== 4) return
  detectTimer = window.setTimeout(() => {
    if (!players.value && !previewFailed.value && !busy.value) detect()
  }, 350)
})
/** Where each team really is on the image: the half whose back line was clicked
 * first is team A, whatever the order (nearer back line = longer in the image;
 * for a side view, left or right). */
const sideWhere = computed<[string, string] | null>(() => {
  const c = corners.value
  if (c.length !== 4) return null
  const len = (p: Point, q: Point) => Math.hypot(p[0] - q[0], p[1] - q[1])
  const la = len(c[0], c[1])
  const lb = len(c[2], c[3])
  if (la > lb * 1.15) return ['near', 'far']
  if (lb > la * 1.15) return ['far', 'near']
  return (c[0][0] + c[1][0]) / 2 < (c[2][0] + c[3][0]) / 2 ? ['left', 'right'] : ['right', 'left']
})
function teamHeader(side: number) {
  const team = t(side === 0 ? 'setup.teamA' : 'setup.teamB')
  const w = sideWhere.value
  return w ? t('setup.teamWhere', { team, where: t(`setup.where.${w[side]}`) }) : team
}
/** player slot whose name is being typed: highlighted on the image */
const focusedSlot = ref<number | null>(null)

async function start() {
  busy.value = 'start'
  error.value = ''
  // corrections only make sense for the rallies and players detected with the same court/mode
  const same =
    JSON.stringify(corners.value) === JSON.stringify(job.value?.settings?.corners) &&
    mode.value === job.value?.settings?.mode
  try {
    await api.start(id, {
      corners: corners.value,
      mode: mode.value,
      sport: sportId.value,
      init_time: frameTime.value,
      team_names: teamNames.value,
      player_names: playerNames.value.slice(0, nPlayers.value),
      hud: { ...hud },
      shuttle: shuttle.value && shuttleModel.value,
      focal: manualFocal.value,
      trim: trim.value,
      score_final: scoreMode.value === 'final' ? [scoreFinal.value[0] | 0, scoreFinal.value[1] | 0] : null,
      score_sequence: scoreMode.value === 'sequence' ? scoreSequence.value : '',
      score_start: [Math.max(0, scoreStart.value[0] | 0), Math.max(0, scoreStart.value[1] | 0)],
      rally_overrides: same ? overrides.value : {},
      handed: same ? (job.value?.settings?.handed ?? {}) : {},
      // the analysis starts from the very people shown (corrected by a click or not)
      player_boxes: playerBoxes.value,
    })
    clearDraft()
    router.push({ name: sportRoutes.value.job, params: { id } })
  } catch (e) {
    error.value = (e as Error).message
    busy.value = null
  }
}

const shownCount = computed(
  () =>
    (['show_topbar', 'show_labels', 'show_cards', 'show_shuttle', 'show_events', 'show_map'] as const).filter(
      (k) => hud[k],
    ).length,
)
</script>

<template>
  <main class="container">
    <div v-if="loadError" class="error-box">{{ loadError }}</div>
    <template v-else-if="job">
      <div class="head">
        <RouterLink :to="{ name: 'home' }" class="btn ghost sm">← {{ t('job.back') }}</RouterLink>
        <div class="title-wrap">
          <div class="kicker">{{ t('setup.title') }}</div>
          <h1 class="title" :title="job.filename">{{ job.filename }}</h1>
        </div>
        <!-- a preparation or an analysis of this same video, made on another computer -->
        <button class="btn sm" :disabled="importing" :title="t('exchange.importHelp')" @click="bundleInput?.click()">
          {{ importing ? t('exchange.importing') : t('exchange.import') }}
        </button>
        <input ref="bundleInput" type="file" accept=".zip,application/zip" hidden @change="importBundle" />
      </div>
      <div v-if="importError" class="error-box import-error">{{ importError }}</div>

      <!-- stepper -->
      <ol class="stepper">
        <li v-for="(s, k) in STEPS" :key="s">
          <button
            :class="{ on: step === s, done: done[s] && step !== s }"
            :disabled="!canOpen(s)"
            :aria-current="step === s ? 'step' : undefined"
            @click="go(s)"
          >
            <span class="num">{{ done[s] && step !== s ? '✓' : k + 1 }}</span>
            <span class="lbl">{{ t(`setup.steps.${s}`) }}</span>
          </button>
        </li>
      </ol>

      <div class="layout">
        <section class="stage-col">
          <div class="panel hud stage-panel">
            <HudPreview
              v-if="(step === 'hud' || step === 'run') && previewRequest"
              v-model:scene="scene"
              :job-id="id"
              :request="previewRequest"
              :width="job.meta.width"
              :height="job.meta.height"
            />
            <img v-else-if="step === 'clip'" :src="frameSrc" class="clip-frame" :alt="t('setup.clip.frame')" />
            <CourtCanvas
              v-else
              v-model:corners="corners"
              :src="frameSrc"
              :width="job.meta.width"
              :height="job.meta.height"
              :players="step === 'players' ? colored : []"
              :highlight="focusedSlot"
              :others="otherPeople"
              :selected="selectedSlot"
              :corner-labels="cornerLabels"
              :net3d="shuttle ? camera : null"
              :adjust="step === 'court'"
              @pick-other="pickOther"
              @pick-player="pickPlayer"
            />
            <div class="scrub">
              <span class="small muted">{{ t('setup.frameAt', { t: fmt(time) }) }}</span>
              <input v-model.number="time" type="range" :min="range[0]" :max="range[1]" step="0.1" />
            </div>
            <div v-if="step === 'clip'" class="trimbar" :title="t('setup.clip.bar')">
              <div class="kept" :style="trimStyle" />
              <div class="cursor" :style="{ left: `${(time / Math.max(duration, 1)) * 100}%` }" />
            </div>
            <p class="small muted hint">{{ step === 'hud' ? t('hud.frameHint') : t('setup.frameHint') }}</p>
          </div>
        </section>

        <aside class="side">
          <!-- the step content scrolls; the buttons stay at the same place whatever the step -->
          <div ref="sideBody" class="side-body">
            <!-- 0. extract (optional) -->
            <div v-if="step === 'clip'" class="panel step">
              <h3>{{ t('setup.stepClip') }}</h3>
              <p class="small muted">{{ t('setup.clip.help') }}</p>
              <div class="clip-row">
                <span class="small">{{ t('setup.clip.start') }}</span>
                <b>{{ fmt(trim ? trim[0] : 0) }}</b>
                <button class="btn sm" @click="setTrim(0, time)">
                  {{ t('setup.clip.startHere', { t: fmt(time) }) }}
                </button>
              </div>
              <div class="clip-row">
                <span class="small">{{ t('setup.clip.end') }}</span>
                <b>{{ fmt(trim ? trim[1] : duration) }}</b>
                <button class="btn sm" @click="setTrim(1, time)">
                  {{ t('setup.clip.endHere', { t: fmt(time) }) }}
                </button>
              </div>
              <p class="small" :class="trim ? 'ok' : 'muted'">
                {{
                  trim ? t('setup.clip.kept', { d: fmt(trim[1] - trim[0]) }) : t('setup.clip.all', { d: fmt(duration) })
                }}
              </p>
              <button v-if="trim" class="btn sm ghost" @click="trim = null">{{ t('setup.clip.reset') }}</button>
            </div>

            <!-- 1. court -->
            <div v-if="step === 'court'" class="panel step">
              <h3>{{ t('setup.step1') }}</h3>
              <p class="small muted">{{ t('setup.step1Help') }}</p>
              <div class="row">
                <span class="badge" :class="corners.length === 4 ? 'done' : 'uploaded'">
                  {{ t('setup.placed', { n: corners.length }) }}
                </span>
              </div>
              <div class="row">
                <button class="btn sm" :disabled="corners.length !== 4 || !!busy" @click="snap">
                  {{ busy === 'snap' ? t('setup.snapping') : t('setup.snap') }}
                </button>
                <button class="btn sm ghost" :disabled="!corners.length || !!busy" @click="corners = []">
                  {{ t('setup.reset') }}
                </button>
              </div>
              <p v-if="corners.length === 4" class="small muted">{{ t('setup.dragHint') }}</p>
              <p v-if="message" class="small ok">{{ message }}</p>
              <div v-if="corners.length === 4 && shuttle && shuttleModel" class="cam">
                <div class="small cam-title"><span class="net-swatch" />{{ t('setup.cam.title') }}</div>
                <p class="small muted">{{ t('setup.cam.help') }}</p>
                <p v-if="camera" class="small">
                  {{
                    t('setup.cam.info', {
                      h: n(camera.position[2], { maximumFractionDigits: 1 }),
                      f: Math.round(camera.f),
                    })
                  }}
                  <span class="muted">· {{ t('setup.cam.src.' + camera.source) }}</span>
                </p>
                <p v-else-if="cameraBusy" class="small muted">{{ t('setup.cam.loading') }}</p>
                <div v-if="camera" class="focal">
                  <span class="small muted">{{ t('setup.cam.lower') }}</span>
                  <input
                    type="range"
                    :min="focalRange.min"
                    :max="focalRange.max"
                    step="2"
                    :value="manualFocal ?? autoFocal ?? camera.f"
                    @input="manualFocal = Number(($event.target as HTMLInputElement).value)"
                  />
                  <span class="small muted">{{ t('setup.cam.higher') }}</span>
                  <button class="btn sm ghost" :disabled="manualFocal === null" @click="manualFocal = null">
                    {{ t('setup.cam.auto') }}
                  </button>
                </div>
              </div>
            </div>

            <!-- 2. players -->
            <div v-if="step === 'players'" class="panel step">
              <h3>{{ t('setup.step2') }}</h3>
              <div class="row between">
                <span class="small muted">{{ t('setup.mode') }}</span>
                <div class="seg">
                  <button :class="{ on: mode === 'singles' }" @click="mode = 'singles'">
                    {{ t('setup.singles') }}
                  </button>
                  <button :class="{ on: mode === 'doubles' }" @click="mode = 'doubles'">
                    {{ t('setup.doubles') }}
                  </button>
                </div>
              </div>
              <p v-if="busy === 'detect'" class="small muted">{{ t('setup.detecting') }}</p>
              <div v-else-if="previewFailed" class="error-box small">
                {{ t('setup.detectFail') }}
                <button class="btn sm" @click="retryDetect">{{ t('setup.detectRetry') }}</button>
              </div>
              <template v-else-if="players">
                <p class="small ok">{{ t('setup.detectOk', { n: players.length }) }}</p>
                <p v-if="movedTo !== null" class="small muted">{{ t('setup.detectMoved', { t: fmt(movedTo) }) }}</p>
                <p v-if="otherPeople.length" class="small pick-hint">
                  {{
                    selectedSlot !== null
                      ? t('setup.pick.selected')
                      : t(nPlayers === 4 ? 'setup.pick.hintDoubles' : 'setup.pick.hint')
                  }}
                </p>
              </template>

              <p class="small muted">{{ t('setup.sideHint') }}</p>
              <div v-for="side in [0, 1]" :key="side" class="team">
                <div class="small muted">{{ teamHeader(side) }}</div>
                <input v-model="teamNames[side]" type="text" :placeholder="t('setup.teamName')" maxlength="24" />
                <div
                  v-for="pid in nPlayers / 2"
                  :key="pid"
                  class="player"
                  :style="{ '--c': colorsNow[side * (nPlayers / 2) + pid - 1] }"
                >
                  <span class="swatch" />
                  <input
                    v-model="playerNames[side * (nPlayers / 2) + pid - 1]"
                    type="text"
                    maxlength="16"
                    :placeholder="defaultName(side * (nPlayers / 2) + pid - 1)"
                    @focus="focusedSlot = side * (nPlayers / 2) + pid - 1"
                    @blur="focusedSlot = null"
                  />
                </div>
              </div>
            </div>

            <!-- 3. HUD designer -->
            <div v-if="step === 'hud'" class="panel step">
              <h3>{{ t('setup.step3') }}</h3>
              <p class="small muted">{{ t('hud.intro') }}</p>
              <HudDesigner v-model="hud" :mode="mode" :team-names="teamNames" :player-names="playerNames" />
            </div>

            <!-- 4. shuttle, score, start -->
            <div v-if="step === 'run'" class="panel step">
              <h3>{{ t('setup.step4') }}</h3>
              <label class="check small">
                <input v-model="shuttle" type="checkbox" :disabled="!shuttleModel" />
                {{ t('setup.shuttle') }}
              </label>
              <p class="small muted">{{ shuttleModel ? t('setup.shuttleHelp') : t('setup.shuttleMissing') }}</p>
              <div class="row between">
                <span class="small muted">{{ t('setup.scoreStart') }}</span>
                <div class="score-in">
                  <input v-model.number="scoreStart[0]" type="number" min="0" max="30" :aria-label="t('setup.teamA')" />
                  <span>-</span>
                  <input v-model.number="scoreStart[1]" type="number" min="0" max="30" :aria-label="t('setup.teamB')" />
                </div>
              </div>
              <div class="known">
                <div class="row between">
                  <span class="small">{{ t('setup.score.title') }}</span>
                  <div class="seg">
                    <button
                      v-for="k in ['none', 'final', 'sequence'] as const"
                      :key="k"
                      :class="{ on: scoreMode === k }"
                      @click="scoreMode = k"
                    >
                      {{ t(`setup.score.${k}`) }}
                    </button>
                  </div>
                </div>
                <p class="small muted">{{ t('setup.score.help') }}</p>
                <div v-if="scoreMode === 'final'" class="row between">
                  <span class="small muted">{{ t('setup.score.finalLabel') }}</span>
                  <div class="score-in">
                    <input
                      v-model.number="scoreFinal[0]"
                      type="number"
                      min="0"
                      max="30"
                      :aria-label="t('setup.teamA')"
                    />
                    <span>-</span>
                    <input
                      v-model.number="scoreFinal[1]"
                      type="number"
                      min="0"
                      max="30"
                      :aria-label="t('setup.teamB')"
                    />
                  </div>
                </div>
                <template v-if="scoreMode === 'sequence'">
                  <textarea
                    v-model="scoreSequence"
                    rows="5"
                    :placeholder="t('setup.score.placeholder')"
                    spellcheck="false"
                  />
                  <p v-if="sequenceError" class="small error-text">{{ sequenceError }}</p>
                  <p v-else-if="parsedSequence.scores.length" class="small ok">
                    {{
                      t('setup.score.parsed', {
                        n: parsedSequence.scores.length,
                        last: parsedSequence.scores[parsedSequence.scores.length - 1].join('-'),
                      })
                    }}
                  </p>
                </template>
              </div>
              <dl class="summary small">
                <dt>{{ t('setup.sum.mode') }}</dt>
                <dd>
                  {{ t(`setup.${mode}`) }} · {{ teamNames[0] || t('setup.teamA') }} /
                  {{ teamNames[1] || t('setup.teamB') }}
                </dd>
                <template v-if="trim">
                  <dt>{{ t('setup.sum.clip') }}</dt>
                  <dd>{{ fmt(trim[0]) }} → {{ fmt(trim[1]) }}</dd>
                </template>
                <dt>{{ t('setup.sum.hud') }}</dt>
                <dd>
                  {{ t(`hud.themes.${hud.theme}`) }} · {{ t('setup.sum.elements', { n: shownCount }) }}
                  <template v-if="hud.club_name"> · {{ hud.club_name }}</template>
                  <button class="link" @click="go('hud')">{{ t('setup.sum.edit') }}</button>
                </dd>
              </dl>
            </div>

            <div v-if="error" class="error-box small">{{ error }}</div>
          </div>
          <div class="nav">
            <!-- always laid out (hidden on the first step) so "next" keeps its size -->
            <button class="btn" :class="{ hidden: stepIndex === 0 }" :disabled="stepIndex === 0" @click="prev">
              ← {{ t('setup.prev') }}
            </button>
            <button v-if="step !== 'run'" class="btn primary" :disabled="!canOpen(STEPS[stepIndex + 1])" @click="next">
              {{ corners.length !== 4 ? t('setup.needCorners') : t('setup.next') }} →
            </button>
            <button
              v-else
              class="btn primary big"
              :disabled="corners.length !== 4 || !!busy || !!sequenceError"
              @click="start"
            >
              {{ busy === 'start' ? t('setup.starting') : t('setup.start') }}
            </button>
          </div>
        </aside>
      </div>
    </template>
  </main>
</template>

<style scoped>
.head {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-bottom: 14px;
  min-width: 0;
}
.title-wrap {
  flex: 1;
}
.import-error {
  margin-bottom: 14px;
}
.head > div {
  min-width: 0;
}
.title {
  font-size: 22px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.stepper {
  list-style: none;
  margin: 0 0 16px;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
}
.stepper button {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 12px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--muted);
  font: inherit;
  font-weight: 600;
  cursor: pointer;
  text-align: left;
}
.stepper button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.stepper .num {
  flex: none;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  border: 1px solid currentColor;
  font-size: 13px;
}
.stepper .lbl {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.stepper button.on {
  color: var(--text);
  border-color: var(--accent);
  box-shadow: inset 0 -2px 0 var(--accent);
}
.stepper button.on .num {
  background: var(--accent);
  border-color: var(--accent);
  color: #04121c;
}
.stepper button.done {
  color: var(--accent-2);
}
.layout {
  display: grid;
  /* same width on every step (the HUD designer needs the most): the buttons never shift */
  grid-template-columns: minmax(0, 1fr) 380px;
  gap: 18px;
  align-items: start;
}
.stage-panel {
  padding: 10px;
}
.scrub {
  display: grid;
  grid-template-columns: auto 1fr;
  align-items: center;
  gap: 12px;
  padding: 10px 4px 0;
}
.hint {
  margin: 6px 4px 0;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 14px;
  position: sticky;
  top: 70px;
  /* a fixed height: the step buttons at its bottom never move when the step changes */
  height: clamp(420px, calc(100vh - 240px), 760px);
}
.side-body {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.step {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.step h3 {
  font-size: 16px;
}
.step p {
  margin: 0;
}
.row {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  align-items: center;
}
.row.between {
  justify-content: space-between;
}
.ok {
  color: var(--accent-2);
}
.pick-hint {
  margin: 0;
  padding: 8px 10px;
  border-left: 3px solid var(--accent);
  background: rgba(79, 216, 255, 0.07);
  border-radius: 4px;
}
.team {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding-top: 6px;
  border-top: 1px solid var(--line);
}
.player {
  display: grid;
  grid-template-columns: 10px 1fr;
  gap: 8px;
  align-items: center;
}
.swatch {
  width: 10px;
  height: 28px;
  border-radius: 2px;
  background: var(--c);
}
.player input {
  border-left: 2px solid var(--c);
}
.nav {
  flex: none;
  display: flex;
  gap: 8px;
  justify-content: flex-end;
}
.nav .btn {
  min-height: 46px;
}
.nav .btn.primary {
  flex: 1;
}
.nav .btn.hidden {
  visibility: hidden;
}
.btn.big {
  min-height: 46px;
  font-size: 16px;
}
.cam {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding-top: 8px;
  border-top: 1px solid var(--line);
}
.cam-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 600;
}
.net-swatch {
  width: 18px;
  border-top: 2px dashed #4fd8ff;
}
.focal {
  display: grid;
  grid-template-columns: auto 1fr auto auto;
  align-items: center;
  gap: 8px;
}
.score-in {
  display: flex;
  align-items: center;
  gap: 6px;
}
.score-in input {
  width: 56px;
  min-height: 34px;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: #0b1520;
  color: var(--text);
  font: inherit;
  text-align: center;
}
.clip-frame {
  display: block;
  width: 100%;
  border-radius: var(--radius);
  background: #000;
}
.trimbar {
  position: relative;
  height: 10px;
  margin: 8px 4px 0;
  border-radius: 99px;
  background: #0b1520;
  border: 1px solid var(--line);
}
.trimbar .kept {
  position: absolute;
  top: 0;
  bottom: 0;
  border-radius: 99px;
  background: var(--accent);
  opacity: 0.6;
}
.trimbar .cursor {
  position: absolute;
  top: -4px;
  bottom: -4px;
  width: 2px;
  background: #fff;
}
.clip-row {
  display: grid;
  grid-template-columns: 1fr auto auto;
  align-items: center;
  gap: 10px;
}
.known {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--line);
}
.known textarea {
  width: 100%;
  border-radius: var(--radius);
  border: 1px solid var(--line);
  background: #0b1520;
  color: var(--text);
  font: inherit;
  font-size: 13px;
  padding: 8px;
  resize: vertical;
}
.error-text {
  color: #ffc9cb;
}
.summary {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 4px 12px;
  margin: 4px 0 0;
  padding-top: 8px;
  border-top: 1px solid var(--line);
}
.summary dt {
  color: var(--muted);
}
.summary dd {
  margin: 0;
}
.link {
  border: 0;
  background: none;
  color: var(--accent);
  font: inherit;
  cursor: pointer;
  padding: 0 0 0 6px;
}
@media (max-width: 960px) {
  .layout {
    grid-template-columns: 1fr;
  }
  .side {
    position: static;
    height: auto;
  }
  .side-body {
    overflow: visible;
  }
}
@media (max-width: 560px) {
  .stepper .lbl {
    display: none;
  }
  .stepper button {
    justify-content: center;
  }
}
</style>
