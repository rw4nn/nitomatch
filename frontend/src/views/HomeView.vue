<script setup lang="ts">
import { onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { api, fmtDuration, NO_ANSWER, type Job } from '../lib/api'
import { useSport } from '../lib/sport'

const { t, d } = useI18n()
const router = useRouter()
const { names: sportRoutes } = useSport()
const jobs = ref<Job[]>([])
const dragging = ref(false)
const uploading = ref<number | null>(null)
const error = ref('')
const input = ref<HTMLInputElement>()
let timer: number | undefined
let soon: number | undefined

async function refresh() {
  try {
    jobs.value = await api.jobs()
  } catch {
    /* server offline: header shows it */
  }
  // an analysis that is stopping is gone within seconds: do not wait for the next round
  clearTimeout(soon)
  if (jobs.value.some((j) => j.cancelling)) soon = window.setTimeout(refresh, 1000)
}

async function handle(files: FileList | null | undefined) {
  const file = files?.[0]
  if (!file) return
  error.value = ''
  uploading.value = 0
  try {
    const job = await api.upload(file, (f) => (uploading.value = f))
    router.push({ name: sportRoutes.value.setup, params: { id: job.id } })
  } catch (e) {
    // no answer at all: the server is not running (yet), which "network error" does not tell
    const msg = (e as Error).message
    error.value = msg === NO_ANSWER ? t('app.offlineHint') : t('home.uploadError', { msg })
  } finally {
    uploading.value = null
  }
}

function onDrop(e: DragEvent) {
  dragging.value = false
  handle(e.dataTransfer?.files)
}

function open(job: Job) {
  router.push({
    name: job.status === 'uploaded' ? sportRoutes.value.setup : sportRoutes.value.job,
    params: { id: job.id },
  })
}

const active = (job: Job) => job.status === 'queued' || job.status === 'processing'

async function remove(job: Job) {
  // the job being analysed is cancelled first, then deleted (the server does both)
  if (!confirm(t(job.status === 'processing' ? 'home.confirmDeleteRunning' : 'home.confirmDelete'))) return
  await api.remove(job.id).catch((e) => alert(e.message))
  refresh()
}

async function cancel(job: Job) {
  if (!confirm(t('home.confirmCancel', { name: job.filename }))) return
  await api.cancel(job.id).catch((e) => alert(e.message))
  refresh()
}

onMounted(() => {
  refresh()
  timer = window.setInterval(refresh, 3000)
})
onUnmounted(() => {
  clearInterval(timer)
  clearTimeout(soon)
})
</script>

<template>
  <main class="container">
    <section class="hero">
      <div class="kicker">BADMINTON · HUD · STATS</div>
      <h1>{{ t('home.title') }}</h1>
      <p class="muted lead">{{ t('home.subtitle') }}</p>
    </section>

    <section
      class="panel hud drop"
      :class="{ dragging }"
      @dragover.prevent="dragging = true"
      @dragleave.prevent="dragging = false"
      @drop.prevent="onDrop"
    >
      <template v-if="uploading === null">
        <svg viewBox="0 0 24 24" width="40" height="40" aria-hidden="true" class="icon">
          <path
            d="M12 16V4m0 0-5 5m5-5 5 5M4 20h16"
            fill="none"
            stroke="currentColor"
            stroke-width="1.8"
            stroke-linecap="round"
            stroke-linejoin="round"
          />
        </svg>
        <div class="drop-title">{{ t('home.drop') }}</div>
        <div class="muted small">{{ t('home.or') }}</div>
        <button class="btn primary" @click="input?.click()">{{ t('home.browse') }}</button>
        <div class="muted small">{{ t('home.formats') }}</div>
        <input
          ref="input"
          type="file"
          accept="video/*"
          hidden
          @change="handle(($event.target as HTMLInputElement).files)"
        />
      </template>
      <template v-else>
        <div class="drop-title">{{ t('home.uploading', { pct: Math.round(uploading * 100) }) }}</div>
        <div class="progress wide"><div :style="{ width: `${uploading * 100}%` }" /></div>
      </template>
      <div v-if="error" class="error-box">{{ error }}</div>
    </section>

    <section class="recent">
      <h2>{{ t('home.recent') }}</h2>
      <p v-if="!jobs.length" class="muted">{{ t('home.empty') }}</p>
      <div class="cards">
        <article v-for="job in jobs" :key="job.id" class="panel card" @click="open(job)">
          <div class="thumb">
            <img :src="api.thumbUrl(job.id)" alt="" loading="lazy" />
            <span class="badge" :class="job.status">{{
              t(`status.${job.cancelling ? 'cancelling' : job.status}`)
            }}</span>
            <div v-if="job.status === 'processing'" class="progress thin">
              <div :style="{ width: `${job.progress * 100}%` }" />
            </div>
          </div>
          <div class="info">
            <div class="fname" :title="job.filename">{{ job.filename }}</div>
            <div class="muted small">
              {{ d(new Date(job.created_at * 1000), { dateStyle: 'medium', timeStyle: 'short' } as any) }} ·
              {{ fmtDuration(job.meta.duration_s) }} · {{ job.meta.width }}×{{ job.meta.height }}
            </div>
          </div>
          <div class="actions">
            <button class="btn sm">{{ t('home.open') }}</button>
            <button v-if="active(job)" class="btn sm ghost danger" :disabled="job.cancelling" @click.stop="cancel(job)">
              {{ t('home.cancel') }}
            </button>
            <button class="btn sm ghost danger" :disabled="job.deleting" @click.stop="remove(job)">
              {{ t('home.delete') }}
            </button>
          </div>
        </article>
      </div>
    </section>
  </main>
</template>

<style scoped>
.hero {
  padding: 24px 0 20px;
  max-width: 760px;
}
.hero h1 {
  font-size: clamp(28px, 4vw, 42px);
  margin: 6px 0 10px;
}
.lead {
  font-size: 17px;
  margin: 0;
}
.drop {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  padding: 40px 16px;
  text-align: center;
  border-style: dashed;
  transition:
    border-color 0.15s,
    background 0.15s;
}
.drop.dragging {
  border-color: var(--accent);
  background: rgba(79, 216, 255, 0.06);
}
.icon {
  color: var(--accent);
}
.drop-title {
  font-size: 20px;
  font-weight: 700;
}
.progress.wide {
  width: min(420px, 100%);
}
.recent {
  margin-top: 36px;
}
.recent h2 {
  margin-bottom: 14px;
}
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 16px;
}
.card {
  padding: 0;
  overflow: hidden;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  transition: border-color 0.15s;
}
.card:hover {
  border-color: var(--accent);
}
.thumb {
  position: relative;
  aspect-ratio: 16 / 9;
  background: #000;
}
.thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.thumb .badge {
  position: absolute;
  top: 8px;
  left: 8px;
  background: rgba(10, 18, 26, 0.85);
}
.progress.thin {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 4px;
  border: 0;
  border-radius: 0;
}
.info {
  padding: 12px 14px 4px;
  min-width: 0;
}
.fname {
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.actions {
  display: flex;
  gap: 8px;
  padding: 10px 14px 14px;
  margin-top: auto;
}
</style>
