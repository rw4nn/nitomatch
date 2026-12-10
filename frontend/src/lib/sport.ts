/**
 * Which sport's app the page belongs to. Routes say it (`meta.sport`, the backend's sport id);
 * the address is the fallback for a route that does not. The views are shared, so only the
 * sport profile, the route names and the texts change from one sport to another.
 */
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import { sportById, type Sport, type SportId } from './sports'

export interface SportRoutes {
  home: string
  setup: string
  job: string
}

const ROUTES: Record<string, SportRoutes> = {
  badminton: { home: 'home', setup: 'setup', job: 'job' },
  beach_tennis: { home: 'beach-home', setup: 'beach-setup', job: 'beach-job' },
}

export function useSport() {
  const route = useRoute()
  const id = computed<SportId>(() => {
    const fromMeta = route.meta.sport as SportId | undefined
    if (fromMeta) return fromMeta
    return route.path.startsWith('/beach-tennis') ? 'beach_tennis' : 'badminton'
  })
  const sport = computed<Sport>(() => sportById(id.value) as Sport)
  const base = computed(() => sport.value.route ?? '/badminton')
  const names = computed<SportRoutes>(() => ROUTES[id.value] ?? ROUTES.badminton)
  return { sport, id, base, names }
}
