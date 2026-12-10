<script setup lang="ts">
import { computed, defineAsyncComponent, onBeforeUnmount, onMounted, reactive, ref, shallowRef } from 'vue'
import { useI18n } from 'vue-i18n'
import FootballHeroPreview from '../components/FootballHeroPreview.vue'
import SimPlayer from '../components/SimPlayer.vue'
import SportIcon from '../components/SportIcon.vue'
import { defaultHud, playerColors } from '../lib/hud'
import type { ReplayScene } from '../lib/replay'
import { REPO_URL, VERSION_LABEL } from '../lib/site'
import { SPORTS } from '../lib/sports'

const { t, tm, locale } = useI18n()

// the hero plays a fake match with the "TV" look of the real HUD
const heroHud = computed(() => {
  const h = reactive(defaultHud(locale.value as 'fr' | 'en'))
  Object.assign(h, {
    show_cards: false,
    show_skeleton: false,
    show_trails: false,
    show_3d: true,
    map_pos: 'BR',
    show_formation: false,
    show_shuttle: true,
    scale: 1.05,
  })
  return h
})

// the hero turns between its screens: the badminton HUD, a football match from above, a football player's card.
// Each stays 6 s, then fades into the next; a dot under the frame jumps to a screen.
const SCREENS = ['badminton', 'footMatch', 'footPlayer'] as const
const SCREEN_MS = 6000
const screen = ref(0)
let rotate: ReturnType<typeof setInterval> | undefined
const startRotation = () => {
  clearInterval(rotate)
  rotate = setInterval(() => (screen.value = (screen.value + 1) % SCREENS.length), SCREEN_MS)
}
const showScreen = (i: number) => {
  screen.value = i
  startRotation()
}
onMounted(startRotation)
onBeforeUnmount(() => clearInterval(rotate))

// 3D replay showcase: three.js is only loaded when the section scrolls into view
const Replay3D = defineAsyncComponent(() => import('../components/Replay3D.vue'))
const replayBox = ref<HTMLElement>()
const replayScene = shallowRef<ReplayScene | null>(null)
let io: IntersectionObserver | null = null
onMounted(() => {
  io = new IntersectionObserver(
    async (es) => {
      if (!es.some((e) => e.isIntersecting) || replayScene.value) return
      io?.disconnect()
      const [{ buildMatch }, { simReplay }] = await Promise.all([
        import('../lib/sim/match'),
        import('../lib/sim/replay'),
      ])
      const m = buildMatch({ mode: 'doubles', seed: 21, level: 'pro', startScore: [14, 13], rallies: 7 })
      const r = m.rallies[1] ?? m.rallies[0]
      const names = ['Léa', 'Malik', 'Inès', 'Tom']
      replayScene.value = simReplay(
        m,
        r.serve - 1,
        r.end + 1.5,
        names,
        ['Volants', 'Smash Club'],
        playerColors(defaultHud(), 'doubles'),
        'broadcast',
      )
    },
    { rootMargin: '200px' },
  )
  if (replayBox.value) io.observe(replayBox.value)
})
onBeforeUnmount(() => io?.disconnect())

const steps = ['film', 'calibrate', 'analyse', 'share'] as const
const features = ['players', 'shuttle', 'score', 'stats', 'coach', 'hud'] as const
const openList = computed(() => tm('landing.openList') as string[])
const install = `git clone ${REPO_URL}.git nitomatch
cd nitomatch
.\\setup.ps1     # Windows (Linux / macOS: ./setup.sh)
.\\start.ps1     # → http://localhost:5173`
</script>

<template>
  <main class="landing">
    <!-- ================================================== hero -->
    <section class="hero">
      <div class="hero-bg" aria-hidden="true">
        <div class="court-lines" />
        <div class="glow g1" />
        <div class="glow g2" />
      </div>
      <div class="hero-inner">
        <div class="hero-copy">
          <span class="pill"><i class="dot" />{{ VERSION_LABEL }} · {{ t('landing.pill') }}</span>
          <h1>
            {{ t('landing.title1') }}<br />
            <span class="grad">{{ t('landing.title2') }}</span>
          </h1>
          <p class="lead">{{ t('landing.lead') }}</p>
          <div class="ctas">
            <RouterLink to="/demo" class="btn primary lg">{{ t('landing.ctaDemo') }} →</RouterLink>
            <RouterLink to="/docs" class="btn lg">{{ t('landing.ctaInstall') }}</RouterLink>
          </div>
          <ul class="facts">
            <li>
              <b>17</b><span>{{ t('landing.fact1') }}</span>
            </li>
            <li>
              <b>3D</b><span>{{ t('landing.fact2') }}</span>
            </li>
            <li>
              <b>0</b><span>{{ t('landing.fact3') }}</span>
            </li>
          </ul>
        </div>
        <div class="hero-visual">
          <div class="frame">
            <span class="corner tl" /><span class="corner br" />
            <div class="screens">
              <div class="scr" :class="{ on: screen === 0 }" :aria-hidden="screen !== 0">
                <SimPlayer
                  :hud="heroHud"
                  camera="broadcast"
                  :seed="21"
                  level="pro"
                  :start-score="[14, 13]"
                  :rallies="7"
                  :teams="['Volants', 'Smash Club']"
                />
              </div>
              <div class="scr" :class="{ on: screen === 1 }" :aria-hidden="screen !== 1">
                <FootballHeroPreview view="match" :active="screen === 1" />
              </div>
              <div class="scr" :class="{ on: screen === 2 }" :aria-hidden="screen !== 2">
                <FootballHeroPreview view="player" :active="screen === 2" />
              </div>
            </div>
            <Transition name="fade" mode="out-in">
              <span :key="screen" class="live"><i />{{ t(`landing.screens.${SCREENS[screen]}.badge`) }}</span>
            </Transition>
          </div>
          <div class="hero-foot">
            <div class="dots" role="tablist">
              <button
                v-for="(s, i) in SCREENS"
                :key="s"
                type="button"
                role="tab"
                :aria-selected="screen === i"
                :aria-label="t(`landing.screens.${s}.badge`)"
                :class="{ on: screen === i }"
                @click="showScreen(i)"
              >
                <i :key="screen === i ? `run${screen}` : s" />
              </button>
            </div>
            <Transition name="fade" mode="out-in">
              <p :key="screen" class="caption small muted">{{ t(`landing.screens.${SCREENS[screen]}.caption`) }}</p>
            </Transition>
          </div>
        </div>
      </div>
    </section>

    <!-- ================================================== sports -->
    <section id="sports" class="block">
      <div class="head">
        <span class="kicker">{{ t('landing.sportsKicker') }}</span>
        <h2>{{ t('landing.sportsTitle') }}</h2>
        <p class="muted">{{ t('landing.sportsLead') }}</p>
      </div>
      <div class="sports">
        <template v-for="s in SPORTS" :key="s.id">
          <RouterLink v-if="s.status !== 'planned'" :to="s.route!" class="sport on">
            <SportIcon :id="s.id" :size="44" />
            <div class="s-body">
              <div class="s-name">
                {{ t(`sports.${s.id}.name`) }}
                <span class="badge" :class="s.status === 'available' ? 'done' : 'uploaded'">{{
                  t(s.status === 'available' ? 'landing.available' : 'landing.preview')
                }}</span>
              </div>
              <p class="small muted">{{ t(`sports.${s.id}.desc`) }}</p>
              <span class="s-meta small">{{ s.formats }}</span>
            </div>
            <span class="go" aria-hidden="true">→</span>
          </RouterLink>
          <div v-else class="sport off" :aria-disabled="true">
            <SportIcon :id="s.id" :size="44" />
            <div class="s-body">
              <div class="s-name">
                {{ t(`sports.${s.id}.name`) }} <span class="badge">{{ t('landing.soon') }}</span>
              </div>
              <p class="small muted">{{ t(`sports.${s.id}.desc`) }}</p>
              <span class="s-meta small">{{ s.formats }}</span>
            </div>
          </div>
        </template>
      </div>
      <p class="small muted center">
        {{ t('landing.sportsHelp') }}
        <a :href="`${REPO_URL}/blob/main/docs/architecture.md`" target="_blank" rel="noopener">{{
          t('landing.sportsHelpLink')
        }}</a>
      </p>
    </section>

    <!-- ================================================== how -->
    <section class="block">
      <div class="head">
        <span class="kicker">{{ t('landing.howKicker') }}</span>
        <h2>{{ t('landing.howTitle') }}</h2>
      </div>
      <ol class="steps">
        <li v-for="(s, k) in steps" :key="s" class="panel hud">
          <span class="num">{{ String(k + 1).padStart(2, '0') }}</span>
          <h3>{{ t(`landing.how.${s}.title`) }}</h3>
          <p class="small muted">{{ t(`landing.how.${s}.text`) }}</p>
        </li>
      </ol>
    </section>

    <!-- ================================================== features -->
    <section class="block">
      <div class="head">
        <span class="kicker">{{ t('landing.featKicker') }}</span>
        <h2>{{ t('landing.featTitle') }}</h2>
      </div>
      <div class="features">
        <article v-for="f in features" :key="f" class="feature">
          <span class="f-icon" :class="f" aria-hidden="true" />
          <h3>{{ t(`landing.feat.${f}.title`) }}</h3>
          <p class="small muted">{{ t(`landing.feat.${f}.text`) }}</p>
        </article>
      </div>
    </section>

    <!-- ================================================== 3D replay -->
    <section class="block split replay">
      <div ref="replayBox" class="replay-box panel hud">
        <Replay3D v-if="replayScene" :scene="replayScene" compact />
        <div v-else class="replay-ph" />
      </div>
      <div>
        <span class="kicker">{{ t('landing.replayKicker') }}</span>
        <h2>{{ t('landing.replayTitle') }}</h2>
        <p class="muted">{{ t('landing.replayText') }}</p>
        <ul class="checks">
          <li v-for="(item, k) in tm('landing.replayList') as string[]" :key="k">{{ item }}</li>
        </ul>
        <RouterLink to="/demo" class="btn primary">{{ t('landing.replayCta') }} →</RouterLink>
      </div>
    </section>

    <!-- ================================================== local & open source -->
    <section class="block split">
      <div>
        <span class="kicker">{{ t('landing.openKicker') }}</span>
        <h2>{{ t('landing.openTitle') }}</h2>
        <ul class="checks">
          <li v-for="(item, k) in openList" :key="k">{{ item }}</li>
        </ul>
        <div class="ctas">
          <a :href="REPO_URL" target="_blank" rel="noopener" class="btn">{{ t('landing.ctaRepo') }}</a>
          <a :href="`${REPO_URL}/blob/main/CONTRIBUTING.md`" target="_blank" rel="noopener" class="btn ghost">{{
            t('landing.ctaContribute')
          }}</a>
        </div>
      </div>
      <div class="panel hud install">
        <div class="kicker">{{ t('landing.installKicker') }}</div>
        <pre><code>{{ install }}</code></pre>
        <p class="small muted">{{ t('landing.installNote') }}</p>
        <RouterLink to="/docs" class="btn primary sm">{{ t('landing.installDocs') }} →</RouterLink>
      </div>
    </section>
  </main>
</template>

<style scoped>
.landing {
  overflow-x: hidden;
}
/* ---------------------------------------------------------------- hero */
.hero {
  position: relative;
  padding: 56px 16px 72px;
}
.hero-bg {
  position: absolute;
  inset: 0;
  pointer-events: none;
  overflow: hidden;
}
.court-lines {
  position: absolute;
  left: 50%;
  bottom: -40%;
  width: 1600px;
  height: 900px;
  transform: translateX(-50%) perspective(900px) rotateX(62deg);
  background:
    linear-gradient(90deg, transparent 49.8%, rgba(79, 216, 255, 0.18) 49.8% 50.2%, transparent 50.2%),
    linear-gradient(transparent 49.7%, rgba(79, 216, 255, 0.14) 49.7% 50.3%, transparent 50.3%),
    repeating-linear-gradient(90deg, rgba(232, 238, 244, 0.06) 0 2px, transparent 2px 160px),
    repeating-linear-gradient(0deg, rgba(232, 238, 244, 0.06) 0 2px, transparent 2px 150px);
  mask-image: radial-gradient(closest-side, #000 30%, transparent 100%);
}
.glow {
  position: absolute;
  border-radius: 50%;
  filter: blur(90px);
  opacity: 0.55;
}
.g1 {
  width: 520px;
  height: 520px;
  right: 6%;
  top: -120px;
  background: #1a6d9a;
}
.g2 {
  width: 380px;
  height: 380px;
  left: -80px;
  top: 220px;
  background: #1c5e48;
  opacity: 0.4;
}
.hero-inner {
  position: relative;
  max-width: 1280px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: minmax(0, 5fr) minmax(0, 7fr);
  gap: 48px;
  align-items: center;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.04em;
  padding: 5px 12px;
  border-radius: 99px;
  border: 1px solid rgba(79, 216, 255, 0.35);
  background: rgba(79, 216, 255, 0.08);
  color: var(--accent);
}
.dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--accent-2);
  box-shadow: 0 0 10px var(--accent-2);
}
h1 {
  font-size: clamp(38px, 5.4vw, 66px);
  line-height: 1.02;
  letter-spacing: -0.01em;
  margin: 18px 0 18px;
}
.grad {
  background: linear-gradient(90deg, var(--accent), var(--accent-2));
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.lead {
  font-size: 18px;
  color: #b9c8d6;
  margin: 0 0 26px;
  max-width: 34em;
}
.ctas {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}
.btn.lg {
  min-height: 46px;
  padding: 0 22px;
  font-size: 16px;
}
.facts {
  list-style: none;
  padding: 0;
  margin: 34px 0 0;
  display: flex;
  gap: 28px;
  flex-wrap: wrap;
}
.facts li {
  display: flex;
  flex-direction: column;
}
.facts b {
  font-size: 28px;
  color: var(--text);
}
.facts span {
  font-size: 13px;
  color: var(--muted);
  max-width: 11em;
}
.hero-visual {
  min-width: 0;
}
.frame {
  position: relative;
  padding: 8px;
  border-radius: 12px;
  background: linear-gradient(160deg, rgba(79, 216, 255, 0.35), rgba(92, 242, 166, 0.12) 40%, rgba(34, 56, 76, 0.6));
  box-shadow:
    0 30px 80px rgba(0, 0, 0, 0.55),
    0 0 0 1px rgba(79, 216, 255, 0.15);
  transform: perspective(1400px) rotateY(-6deg) rotateX(2deg);
  transform-origin: left center;
}
.frame :deep(.screen) {
  border-radius: 7px;
}
.corner {
  position: absolute;
  width: 22px;
  height: 22px;
  border: 3px solid var(--accent);
  z-index: 1;
}
.corner.tl {
  top: -6px;
  left: -6px;
  border-right: 0;
  border-bottom: 0;
}
.corner.br {
  bottom: -6px;
  right: -6px;
  border-left: 0;
  border-top: 0;
}
.live {
  position: absolute;
  left: 20px;
  bottom: 20px;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.12em;
  padding: 3px 8px;
  border-radius: 4px;
  background: rgba(5, 9, 13, 0.75);
  color: #fff;
}
.live i {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #ff4d5a;
  animation: blink 1.2s infinite;
}
/* the hero's screens: all in one place, the current one faded in */
.screens {
  display: grid;
}
.scr {
  grid-area: 1 / 1;
  opacity: 0;
  transform: scale(0.985);
  transition:
    opacity 0.8s ease,
    transform 0.8s ease;
  pointer-events: none;
}
.scr.on {
  opacity: 1;
  transform: none;
  pointer-events: auto;
}
.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.4s ease;
}
.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
.hero-foot {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-top: 14px;
}
.hero-foot .caption {
  margin: 0;
}
.dots {
  display: flex;
  gap: 6px;
  flex: none;
}
.dots button {
  position: relative;
  width: 22px;
  height: 4px;
  padding: 0;
  border: 0;
  border-radius: 2px;
  background: rgba(255, 255, 255, 0.18);
  overflow: hidden;
  cursor: pointer;
}
.dots button.on {
  width: 34px;
}
.dots button.on i {
  position: absolute;
  inset: 0;
  background: var(--accent);
  transform-origin: left;
  animation: fill 6s linear forwards;
}
@keyframes fill {
  from {
    transform: scaleX(0);
  }
}
@media (prefers-reduced-motion: reduce) {
  .scr {
    transition: none;
  }
  .dots button.on i {
    animation: none;
  }
}
@keyframes blink {
  50% {
    opacity: 0.25;
  }
}
.caption {
  margin: 14px 4px 0;
  text-align: right;
}

/* ---------------------------------------------------------------- blocks */
.block {
  max-width: 1280px;
  margin: 0 auto;
  padding: 56px 16px;
}
.head {
  max-width: 720px;
  margin-bottom: 28px;
}
.head h2,
.split h2 {
  font-size: clamp(26px, 3.2vw, 36px);
  margin: 8px 0 10px;
}
.head p {
  margin: 0;
}
.center {
  text-align: center;
  margin-top: 18px;
}

.sports {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
}
.sport {
  position: relative;
  display: flex;
  gap: 16px;
  align-items: flex-start;
  padding: 20px;
  border-radius: 10px;
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--text);
}
.sport.on {
  border-color: rgba(92, 242, 166, 0.45);
  background: linear-gradient(150deg, rgba(92, 242, 166, 0.12), rgba(79, 216, 255, 0.06) 50%, var(--panel));
  transition:
    transform 0.15s,
    border-color 0.15s;
}
.sport.on:hover {
  transform: translateY(-2px);
  border-color: var(--accent-2);
}
.sport.on svg {
  color: var(--accent-2);
  flex: none;
}
.sport.off {
  opacity: 0.5;
  filter: grayscale(1);
  cursor: not-allowed;
}
.sport.off svg {
  color: var(--muted);
  flex: none;
}
.s-body {
  min-width: 0;
}
.s-name {
  font-weight: 700;
  font-size: 18px;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.s-body p {
  margin: 6px 0 8px;
}
.s-meta {
  color: var(--dim);
  font-weight: 600;
  letter-spacing: 0.06em;
}
.go {
  margin-left: auto;
  font-size: 22px;
  color: var(--accent-2);
}

.steps {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
}
.steps h3 {
  margin: 10px 0 6px;
  font-size: 18px;
}
.steps p {
  margin: 0;
}
.num {
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.1em;
  color: var(--accent);
}

.features {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 26px 28px;
}
.feature h3 {
  font-size: 17px;
  margin: 12px 0 6px;
}
.feature p {
  margin: 0;
}
.f-icon {
  display: block;
  width: 38px;
  height: 38px;
  border-radius: 9px;
  border: 1px solid var(--line);
  background: var(--panel-2) center / 22px no-repeat;
}
.f-icon.players {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%234fd8ff' stroke-width='2' stroke-linecap='round'%3E%3Ccircle cx='12' cy='4' r='2'/%3E%3Cpath d='M12 6v7l-4 7M12 13l4 7M6 9l6-1 6 1'/%3E%3C/svg%3E");
}
.f-icon.shuttle {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23dcff5a' stroke-width='2' stroke-linecap='round'%3E%3Cpath d='M3 19 Q10 2 21 12' stroke-dasharray='2 3'/%3E%3Ccircle cx='21' cy='13' r='2' fill='%23dcff5a'/%3E%3C/svg%3E");
}
.f-icon.score {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%235cf2a6' stroke-width='2' stroke-linecap='round'%3E%3Crect x='3' y='5' width='18' height='14' rx='2'/%3E%3Cpath d='M12 5v14M7 10v4M17 10h-2v4h2'/%3E%3C/svg%3E");
}
.f-icon.stats {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23b48cff' stroke-width='2' stroke-linecap='round'%3E%3Cpath d='M4 20V10M10 20V4M16 20v-7M22 20H2'/%3E%3C/svg%3E");
}
.f-icon.coach {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23ffb547' stroke-width='2' stroke-linecap='round'%3E%3Cpath d='M4 5h16v10H9l-5 4z'/%3E%3Cpath d='M8 9h8M8 12h5'/%3E%3C/svg%3E");
}
.f-icon.hud {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%234fd8ff' stroke-width='2' stroke-linecap='round'%3E%3Cpath d='M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4'/%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3C/svg%3E");
}

.split {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 40px;
  align-items: center;
}
.checks {
  list-style: none;
  padding: 0;
  margin: 18px 0 24px;
  display: grid;
  gap: 10px;
}
.checks li {
  position: relative;
  padding-left: 28px;
  color: #c4d2df;
}
.checks li::before {
  content: '';
  position: absolute;
  left: 0;
  top: 3px;
  width: 16px;
  height: 16px;
  border-radius: 4px;
  background: rgba(92, 242, 166, 0.15)
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M4 8.5l2.5 2.5L12 5' fill='none' stroke='%235cf2a6' stroke-width='2' stroke-linecap='round'/%3E%3C/svg%3E")
    center / 14px no-repeat;
}
.replay-box {
  padding: 8px;
  min-width: 0;
}
.replay-ph {
  aspect-ratio: 16 / 9;
  border-radius: var(--radius);
  background: #0c141c;
}
.install pre {
  margin: 12px 0;
  padding: 14px;
  border-radius: var(--radius);
  background: #060c12;
  border: 1px solid var(--line);
  overflow-x: auto;
  font-size: 13px;
  line-height: 1.6;
}
.install code {
  font-family: ui-monospace, 'Cascadia Code', Consolas, monospace;
  color: #cfe3f2;
}

@media (max-width: 980px) {
  .hero-inner {
    grid-template-columns: 1fr;
    gap: 36px;
  }
  .frame {
    transform: none;
  }
  .sports,
  .features {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .steps {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .split {
    grid-template-columns: 1fr;
  }
}
@media (max-width: 600px) {
  .hero {
    padding: 32px 16px 48px;
  }
  .sports,
  .features,
  .steps {
    grid-template-columns: 1fr;
  }
  .block {
    padding: 40px 16px;
  }
  .lead {
    font-size: 16px;
  }
}
</style>
