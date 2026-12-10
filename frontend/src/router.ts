import { createRouter, createWebHistory, type RouteRecordRaw } from 'vue-router'
import LandingView from './views/LandingView.vue'
import { SITE } from './lib/site'
import { rememberSport, type SportId } from './lib/sports'

// on the public website there is no backend: the app pages explain how to install it
const localOnly = () => import('./views/LocalOnlyView.vue')

// The build of the website reads the one-word addresses below (vite.config.ts, sitePages)
// to write a file per page, so that a direct link to /docs answers 200 on GitHub Pages.
// Keep each of them on the line of its "path" or "alias" key, as a quoted string.

const pages: RouteRecordRaw[] = [
  { path: '/', name: 'landing', component: LandingView },
  { path: '/demo', name: 'demo', component: () => import('./views/DemoView.vue') },
  { path: '/legal', alias: '/mentions-legales', name: 'legal', component: () => import('./views/LegalView.vue') },
  { path: '/docs', name: 'docs', component: () => import('./views/DocsView.vue') },
  {
    path: '/badminton',
    name: 'home',
    component: SITE ? localOnly : () => import('./views/HomeView.vue'),
    meta: { app: true, sport: 'badminton' },
  },
  {
    path: '/badminton/jobs/:id/setup',
    name: 'setup',
    component: SITE ? localOnly : () => import('./views/SetupView.vue'),
    meta: { app: true, sport: 'badminton' },
  },
  {
    path: '/badminton/jobs/:id',
    name: 'job',
    component: SITE ? localOnly : () => import('./views/JobView.vue'),
    meta: { app: true, sport: 'badminton' },
  },
  // football: its matches, a new one step by step, then a match and its tabs (analysis, players,
  // questions, results, export, video; calibrate/<camera> and tag are reached from them)
  {
    path: '/football',
    name: 'football-home',
    component: SITE ? localOnly : () => import('./football/views/FootballHome.vue'),
    meta: { app: true, sport: 'football' },
  },
  {
    path: '/football/new',
    name: 'football-new',
    component: SITE ? localOnly : () => import('./football/views/NewMatch.vue'),
    meta: { app: true, sport: 'football' },
  },
  {
    path: '/football/matches/:id/:tab?/:arg?',
    name: 'football-match',
    component: SITE ? localOnly : () => import('./football/views/FootballMatch.vue'),
    meta: { app: true, sport: 'football' },
  },
  // the same app for a second sport: same views, its own court, ball and score
  {
    path: '/beach-tennis',
    name: 'beach-home',
    component: SITE ? localOnly : () => import('./views/HomeView.vue'),
    meta: { app: true, sport: 'beach_tennis' },
  },
  {
    path: '/beach-tennis/jobs/:id/setup',
    name: 'beach-setup',
    component: SITE ? localOnly : () => import('./views/SetupView.vue'),
    meta: { app: true, sport: 'beach_tennis' },
  },
  {
    path: '/beach-tennis/jobs/:id',
    name: 'beach-job',
    component: SITE ? localOnly : () => import('./views/JobView.vue'),
    meta: { app: true, sport: 'beach_tennis' },
  },
  // links of the first versions
  { path: '/jobs/:id/setup', redirect: (to) => `/badminton/jobs/${to.params.id}/setup` },
  { path: '/jobs/:id', redirect: (to) => `/badminton/jobs/${to.params.id}` },
]

export const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  scrollBehavior(to, _from, saved) {
    if (saved) return saved
    if (to.hash) return { el: to.hash, top: 72, behavior: 'smooth' }
    return { top: 0 }
  },
  routes: [...pages, { path: '/:pathMatch(.*)*', redirect: '/' }],
})

// "Open the app" goes back to the sport used last
router.afterEach((to) => {
  if (to.meta.sport) rememberSport(to.meta.sport as SportId)
})
