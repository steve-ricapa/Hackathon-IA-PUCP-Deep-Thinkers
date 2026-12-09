import { useEffect, useRef, useState } from 'react'
import * as Cesium from 'cesium'
import { createGeoViewer, installViewport, orientView, regionalView, setRealTerrain } from './geoViewer'
import { addWindParticles } from './windParticles'
import { replayWeather, type WeatherArchive } from './replayWeather'

type Domain = { bounds: { south: number; north: number; west: number; east: number }; model_grid: { rows: number; cols: number } }
type Readiness = { ready: boolean; model_available: boolean; engine_available: boolean; missing: string[]; engine: string; warning: string }
type Selection = { lat: number; lon: number }
type WeatherField = { variable: string; unit: string; time: string; resolution_km: number; latitudes: number[]; longitudes: number[]; values: number[][]; elevation_m: number[][]; wind_u?: number[][] | null; wind_v?: number[][] | null; direction_to_deg: number[][] | null; metadata: { source: string; spatial_resolution?: string } }
type Geometry = { type: string; coordinates: number[][][][] }
type SimResult = { id: string; mode: string; engine: string; assumptions: string; area_note: string; weather?: { source: string; time?: string; times_used?: string[]; archive?: WeatherArchive; hourly?: { time: string; u_mean_ms: number; v_mean_ms: number }[]; u_mean_ms?: number; v_mean_ms?: number; u_ms?: number; v_ms?: number }; frames: { elapsed_seconds: number; enclosed_area_m2: number; geometry: Geometry }[] }
type Arrival = { features: { geometry: Geometry; properties: { elapsed_seconds: number } }[] }
type Overlap = { elapsed_seconds: number; area_m2: number; symmetric_difference_m2: number }
type ComparisonResult = { signature: string; gfs: SimResult; ai: SimResult; weather_differences: WeatherDelta[]; intersections: Overlap[] }
type Hotspots = { message: string; features: { geometry: { coordinates: [number, number] }; properties: { observed_at: string; satellite: string; confidence: string } }[] }
type Exposure = { note: string; source?: string; license?: string; items: { name: string; kind: string; intersecting_length_m?: number }[] }
type SavedScenario = { id: string; created_at: string; mode: string; engine: string }
type WeatherDelta = { time: string; delta_rh_percent_points: number; delta_t_c: number; delta_u_ms: number; delta_v_ms: number; delta_vpd_kpa: number }
const scenarioLabel = (mode: string) => mode === 'gfs_experimental' ? 'GFS' : mode === 'ai_v19_experimental' ? 'IA v19' : mode === 'ai_v17_experimental' ? 'IA v17' : 'Sintético'
const durationLabel = (seconds: number, exact = false) => [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, ...(exact ? [seconds % 60] : [])].map(n => String(n).padStart(2, '0')).join(':')
const arrivalColors = ['#f7e4a0', '#f3be66', '#ed914b', '#d96537', '#af462c', '#802f24']
const arrivalStep = (seconds: number, horizon: number) => Math.min(arrivalColors.length - 1, Math.max(0, Math.ceil(seconds * arrivalColors.length / horizon) - 1))
const simulationTime = (start: string | undefined, elapsed: number) => {
  if (!start || !/^\d{10}$/.test(start)) return `+${elapsed} s`
  const date = new Date(Date.UTC(+start.slice(0, 4), +start.slice(4, 6) - 1, +start.slice(6, 8), +start.slice(8, 10)) + elapsed * 1000)
  return `${date.toISOString().slice(0, 16).replace('T', ' ')} UTC · +${elapsed} s`
}

const api = async <T,>(url: string, init?: RequestInit): Promise<T> => {
  const response = await fetch(url, init)
  const body = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(response.status === 422 && typeof body.detail === 'string' ? body.detail : 'No se pudo completar la operación. Intenta de nuevo.')
  return body as T
}

export default function App() {
  const mapRef = useRef<HTMLDivElement>(null)
  const compassRef = useRef<HTMLSpanElement>(null)
  const scaleRef = useRef<HTMLDivElement>(null)
  const weatherOverlay = useRef<Cesium.ImageryLayer | null>(null)
  const fronts = useRef(new Map<number, Cesium.Entity[]>())
  const viewerRef = useRef<Cesium.Viewer | null>(null)
  const terrainReady = useRef<Promise<unknown> | null>(null)
  const framing = useRef(0)
  const [domain, setDomain] = useState<Domain | null>(null)
  const [ready, setReady] = useState<Readiness | null>(null)
  const [weatherAvailable, setWeatherAvailable] = useState(false)
  const [weatherSource, setWeatherSource] = useState<'gfs' | 'ai'>('gfs')
  const [weatherHour, setWeatherHour] = useState(0)
  const [weatherCount, setWeatherCount] = useState(24)
  const [weatherOffset, setWeatherOffset] = useState(0)
  const [weatherField, setWeatherField] = useState<WeatherField | null>(null)
  const [nextWind, setNextWind] = useState<WeatherField | null>(null)
  const windFraction = useRef(0)
  const [selection, setSelection] = useState<Selection>({ lat: -9.548, lon: -77.551 })
  const [layer, setLayer] = useState('terrain')
  const [source, setSource] = useState<'ai_3km' | 'gfs_27km' | 'technical'>('ai_3km')
  const [fireModel, setFireModel] = useState<'Rothermel' | 'WindDriven'>('Rothermel')
  const [hours, setHours] = useState(3)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const [resultType, setResultType] = useState('')
  const [resultDraft, setResultDraft] = useState('')
  const [firmsConfigured, setFirmsConfigured] = useState(false)
  const [simulation, setSimulation] = useState<SimResult | null>(null)
  const [comparison, setComparison] = useState<SimResult | null>(null)
  const [weatherDeltas, setWeatherDeltas] = useState<WeatherDelta[]>([])
  const [intersections, setIntersections] = useState<Overlap[]>([])
  const [arrivalVisible, setArrivalVisible] = useState(false)
  const [hotspots, setHotspots] = useState<Hotspots | null>(null)
  const [exposure, setExposure] = useState<{ id: string; elapsed: number; result: Exposure } | null>(null)
  const [signature, setSignature] = useState('')
  const [replayId, setReplayId] = useState('')
  const [replayMode, setReplayMode] = useState(false)
  const [replayInput, setReplayInput] = useState('')
  const [savedScenarios, setSavedScenarios] = useState<SavedScenario[]>([])
  const [frameIndex, setFrameIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [playbackRate, setPlaybackRate] = useState(1)
  const [weatherOpacity, setWeatherOpacity] = useState(.45)
  const [rightOpen, setRightOpen] = useState(false)
  const [controlsOpen, setControlsOpen] = useState(true)
  const [terrainStatus, setTerrainStatus] = useState('Cargando configuración de terreno…')
  const [showWind, setShowWind] = useState(true)
  const [windDensity, setWindDensity] = useState(100)
  const draft = JSON.stringify([selection.lat, selection.lon, source, source === 'technical' ? 0 : hours, fireModel])
  const simulated = !!simulation?.frames.length
  const previousResult = !!resultDraft && resultDraft !== draft

  useEffect(() => {
    let alive = true
    Promise.all([
      api<Domain>('/api/v1/domain'),
      api<Readiness>('/api/v1/readiness'),
    ]).then(([d, r]) => { if (alive) { setDomain(d); setReady(r); if (r.model_available) setSource(s => s === 'technical' ? 'ai_3km' : s) } })
      .catch((error: Error) => { if (alive) setNotice(error.message) })
    return () => { alive = false }
  }, [])

  useEffect(() => { api<SavedScenario[]>('/api/v1/simulations').then(setSavedScenarios).catch(() => {}) }, [])
  useEffect(() => { api<{ configured: boolean }>('/api/v1/hotspots/status').then(s => setFirmsConfigured(s.configured)).catch(() => {}) }, [])

  async function fitScenario(result: SimResult) {
    const viewer = viewerRef.current
    const ring = result.frames.at(-1)?.geometry.coordinates[0]?.[0]
    if (!viewer || !ring || ring.length < 3) return
    const ticket = ++framing.current
    await terrainReady.current
    if (viewer.isDestroyed() || ticket !== framing.current) return
    const coordinates = result.frames.at(-1)!.geometry.coordinates.flatMap(p => p.flatMap(r => r.map(([lon, lat]) => Cesium.Cartographic.fromDegrees(lon, lat))))
    if (viewer.terrainProvider.availability) {
      try { await Cesium.sampleTerrainMostDetailed(viewer.terrainProvider, coordinates) } catch { /* use the loaded surface */ }
    }
    if (viewer.isDestroyed() || ticket !== framing.current) return
    const points = coordinates.map(c => Cesium.Cartesian3.fromRadians(c.longitude, c.latitude, c.height || viewer.scene.globe.getHeight(c) || 0))
    const sphere = Cesium.BoundingSphere.fromPoints(points)
    viewer.camera.flyToBoundingSphere(sphere, { duration: 1.2, offset: new Cesium.HeadingPitchRange(Cesium.Math.toRadians(25), Cesium.Math.toRadians(-51), Math.max(1400, sphere.radius * 4)) })
  }

  async function openScenario(id: string) {
    if (!id) return
    try {
      const result = await api<SimResult>(`/api/v1/simulations/${id}`)
      setWeatherDeltas([])
      setIntersections([])
      setSignature(''); setComparison(null)
      setReplayMode(false); setReplayId('')
      setSimulation(result); setFrameIndex(0);  setPlaying(false)
      setResultType('Guardado'); setResultDraft(''); setArrivalVisible(false); fitScenario(result); setNotice('Resultado guardado · no se recalculó la simulación.')
    } catch (error) { setNotice((error as Error).message) }
  }

  async function openComparison(id: string) {
    setSignature('')
    setReplayId('')
    setWeatherDeltas([])
    setIntersections([])
    if (!id) { setComparison(null); return }
    try { setComparison(await api<SimResult>(`/api/v1/simulations/${id}`)) }
    catch (error) { setNotice((error as Error).message) }
  }

  useEffect(() => {
    if (!mapRef.current || viewerRef.current) return
    const viewer = createGeoViewer(mapRef.current)
    const disposeViewport = installViewport(viewer, mapRef.current, compassRef.current, scaleRef.current)
    const abortTerrain = new AbortController()
    let removeTerrainError: (() => void) | undefined
    viewer.scene.globe.baseColor = Cesium.Color.fromCssColorString('#e9ecef')
    viewer.scene.backgroundColor = Cesium.Color.fromCssColorString('#f7f8fa')
    viewer.scene.globe.depthTestAgainstTerrain = true
    regionalView(viewer)
    terrainReady.current = setRealTerrain(viewer, abortTerrain.signal).then(status => {
      if (abortTerrain.signal.aborted || !status) return
      setTerrainStatus(status)
      removeTerrainError = viewer.terrainProvider.errorEvent.addEventListener(() => setTerrainStatus(`${status} · algunas teselas no están disponibles`))
    })
    const handler = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas)
    handler.setInputAction((event: { position: Cesium.Cartesian2 }) => {
      const ray = viewer.camera.getPickRay(event.position)
      const point = ray && viewer.scene.globe.pick(ray, viewer.scene)
      if (!point) return
      const c = Cesium.Cartographic.fromCartesian(point)
      setSelection({ lat: Cesium.Math.toDegrees(c.latitude), lon: Cesium.Math.toDegrees(c.longitude) })
    }, Cesium.ScreenSpaceEventType.LEFT_CLICK)
    viewerRef.current = viewer
    return () => { abortTerrain.abort(); disposeViewport(); removeTerrainError?.(); handler.destroy(); viewer.destroy(); viewerRef.current = null }
  }, [])

  useEffect(() => {
    const viewer = viewerRef.current
    if (!viewer) return
    const b = domain?.bounds
    const inside = !!b && selection.lat >= b.south && selection.lat <= b.north && selection.lon >= b.west && selection.lon <= b.east
    viewer.entities.removeById('selected-location')
    viewer.entities.removeById('model-domain')
    viewer.entities.add({
      id: 'selected-location',
      position: Cesium.Cartesian3.fromDegrees(selection.lon, selection.lat),
      point: { pixelSize: 9, color: Cesium.Color.fromCssColorString('#2875b8'), outlineColor: Cesium.Color.WHITE, outlineWidth: 2, heightReference: Cesium.HeightReference.CLAMP_TO_GROUND },
      label: { text: inside ? 'Área de estudio' : 'Fuera de cobertura IA', font: '12px Inter, sans-serif', pixelOffset: new Cesium.Cartesian2(0, -18), fillColor: Cesium.Color.fromCssColorString('#20242a'), showBackground: true, backgroundColor: Cesium.Color.WHITE.withAlpha(.9) },
    })
    if (b) viewer.entities.add({
      id: 'model-domain',
      rectangle: { coordinates: Cesium.Rectangle.fromDegrees(b.west, b.south, b.east, b.north), material: Cesium.Color.fromCssColorString('#2875b8').withAlpha(.035), outline: true, outlineColor: Cesium.Color.fromCssColorString('#2875b8').withAlpha(.5), outlineWidth: 1 },
    })
  }, [selection, domain])

  useEffect(() => {
    const viewer = viewerRef.current
    if (!viewer) return
    if (!weatherField) return
    const { latitudes, longitudes, values, variable } = weatherField
    const edges = (axis: number[]) => [axis[0]! - (axis[1]! - axis[0]!) / 2, ...axis.slice(1).map((x, i) => (axis[i]! + x) / 2), axis.at(-1)! + (axis.at(-1)! - axis.at(-2)!) / 2]
    const latEdges = edges(latitudes), lonEdges = edges(longitudes)
    const finite = values.flat().filter(Number.isFinite)
    if (!finite.length) return
    const low = Math.min(...finite), high = Math.max(...finite), span = high - low || 1
    const ramps: Record<string, string[]> = {
      T: ['#2c7bb6', '#abd9e9', '#ffffbf', '#fdae61', '#d7191c'],
      RH: ['#f7fbff', '#9ecae1', '#4292c6', '#084594'],
      VPD: ['#f7fbff', '#fdae61', '#b2182b'],
      wind_speed: ['#f7fbff', '#9ecae1', '#fdae61', '#b2182b'],
    }
    const stops = (ramps[variable] || ramps.T).map(c => Cesium.Color.fromCssColorString(c))
    const pickColor = (x: number) => {
      const t = Math.max(0, Math.min(.999999, (x - low) / span)) * (stops.length - 1)
      const i = Math.floor(t)
      return Cesium.Color.lerp(stops[i], stops[i + 1], t - i, new Cesium.Color())
    }
    const raster = document.createElement('canvas')
    // Replicate each input cell on the texture; no change to the underlying grid.
    const block = 8
    raster.width = longitudes.length * block; raster.height = latitudes.length * block
    const ctx = raster.getContext('2d')!
    for (let r = 0; r < latitudes.length; r++) for (let c = 0; c < longitudes.length; c++) {
      const value = values[r]?.[c]
      if (!Number.isFinite(value)) continue
      ctx.fillStyle = pickColor(value).toCssColorString()
      ctx.fillRect(c * block, (latitudes.length - r - 1) * block, block, block)
    }
    const rectangle = Cesium.Rectangle.fromDegrees(lonEdges[0], latEdges[0], lonEdges.at(-1)!, latEdges.at(-1)!)
    const overlay = Cesium.ImageryLayer.fromProviderAsync(Cesium.SingleTileImageryProvider.fromUrl(raster.toDataURL(), { rectangle }), { alpha: weatherOpacity })
    viewer.imageryLayers.add(overlay)
    weatherOverlay.current = overlay
    viewer.scene.requestRender()
    return () => { weatherOverlay.current = null; if (!viewer.isDestroyed()) { viewer.imageryLayers.remove(overlay); viewer.scene.requestRender() } }
  }, [weatherField])

  useEffect(() => {
    if (weatherOverlay.current) weatherOverlay.current.alpha = weatherOpacity
    viewerRef.current?.scene.requestRender()
  }, [weatherOpacity, weatherField])

  useEffect(() => {
    if (replayMode || layer !== 'wind' || !weatherField || weatherHour >= weatherCount - 1) { setNextWind(null); return }
    const abort = new AbortController()
    const endpoint = weatherSource === 'gfs' ? '/api/v1/weather/gfs-grid/field' : '/api/v1/weather/field'
    api<WeatherField>(`${endpoint}?variable=wind_speed&time_index=${weatherHour + 1 + weatherOffset}`, { signal: abort.signal })
      .then(next => {
        const parse = (t: string) => Date.UTC(+t.slice(0, 4), +t.slice(4, 6) - 1, +t.slice(6, 8), +t.slice(8, 10))
        setNextWind(parse(next.time) - parse(weatherField.time) === 3600000 && JSON.stringify(next.latitudes) === JSON.stringify(weatherField.latitudes) && JSON.stringify(next.longitudes) === JSON.stringify(weatherField.longitudes) ? next : null)
      }).catch(() => { if (!abort.signal.aborted) setNextWind(null) })
    return () => abort.abort()
  }, [layer, weatherField, weatherHour, weatherCount, weatherSource, weatherOffset, replayMode])

  useEffect(() => {
    const viewer = viewerRef.current
    if (!viewer || !weatherField || weatherField.variable !== 'wind_speed' || !showWind) return
    return addWindParticles(viewer, weatherField, nextWind, () => windFraction.current, windDensity)
  }, [weatherField, nextWind, showWind, windDensity])

  useEffect(() => {
    if (layer === 'terrain') { setWeatherField(null); return }
    if (replayMode) {
      const archived = (weatherSource === 'ai' ? comparison : simulation)?.weather
      const elapsed = simulation?.frames[frameIndex]?.elapsed_seconds ?? 0
      const index = Math.min(Math.floor(elapsed / 3600), (archived?.times_used?.length ?? 1) - 1)
      const time = archived?.times_used?.[index]
      const variable = layer === 'temperature' ? 'T' : layer === 'humidity' ? 'RH' : layer === 'vpd' ? 'VPD' : 'wind_speed'
      setWeatherField(archived?.archive && time ? replayWeather(archived.archive, index, variable, time, archived.source) : null)
      return
    }
    if (!weatherAvailable) { setWeatherField(null); return }
    const variable = layer === 'temperature' ? 'T' : layer === 'humidity' ? 'RH' : layer === 'vpd' ? 'VPD' : 'wind_speed'
    const endpoint = weatherSource === 'gfs' ? '/api/v1/weather/gfs-grid/field' : '/api/v1/weather/field'
    const abort = new AbortController()
    api<WeatherField>(`${endpoint}?variable=${variable}&time_index=${weatherOffset + weatherHour}`, { signal: abort.signal })
      .then(field => { if (!abort.signal.aborted) setWeatherField(field) }).catch((error: Error) => { if (!abort.signal.aborted) { setWeatherField(null); setNotice(error.message) } })
    return () => abort.abort()
  }, [layer, weatherAvailable, weatherSource, weatherHour, weatherOffset, replayMode, simulation, comparison, replayMode ? Math.floor((simulation?.frames[frameIndex]?.elapsed_seconds ?? 0) / 3600) : 0])

  useEffect(() => {
    if (!playing || !simulation) return
    const timer = window.setInterval(() => {
      if (!document.hidden) setFrameIndex(i => i >= simulation.frames.length - 1 ? 0 : i + 1)
    }, 1000 / playbackRate)
    return () => window.clearInterval(timer)
  }, [playing, simulation, playbackRate])

  useEffect(() => {
    if (replayMode || !simulation || !weatherAvailable || !simulation.weather?.time || !weatherField) return
    if ((simulation.mode === 'gfs_experimental' && weatherSource !== 'gfs') || (simulation.mode === 'ai_v19_experimental' && weatherSource !== 'ai')) return
    const hour = Math.min(weatherCount - 1, Math.floor((simulation.frames[frameIndex]?.elapsed_seconds ?? 0) / 3600))
    // Only synchronize when both layers refer to the same initial forecast.
    if (weatherHour === 0 && weatherField.time !== simulation.weather.time) return
    setWeatherHour(hour)
  }, [simulation, frameIndex, weatherAvailable, weatherCount, weatherHour, weatherField, weatherSource, replayMode])

  useEffect(() => {
    const viewer = viewerRef.current
    return () => {
      if (viewer && !viewer.isDestroyed()) fronts.current.forEach(group => group.forEach(e => viewer.entities.remove(e)))
      fronts.current.clear()
    }
  }, [simulation, comparison, arrivalVisible])

  useEffect(() => {
    const viewer = viewerRef.current
    if (!viewer) return
    const cache = fronts.current
    cache.forEach(group => group.forEach(e => { e.show = false }))
    const frame = simulation?.frames[frameIndex]
    if (!frame) return
    const existing = cache.get(frameIndex)
    if (existing) {
      existing.forEach(e => { e.show = true }); cache.delete(frameIndex); cache.set(frameIndex, existing)
      viewer.scene.requestRender(); return
    }
    const added: Cesium.Entity[] = []
    const add = (entity: Cesium.Entity.ConstructorOptions) => added.push(viewer.entities.add(entity))
    for (const [age, index] of [frameIndex - 3, frameIndex - 6].entries()) {
      const prior = simulation?.frames[index]
      prior?.geometry.coordinates.forEach((polygon, i) => polygon.forEach((ring, j) => {
        add({ id: `sim-front-${frameIndex}-history-${age}-${i}-${j}`, polyline: {
          positions: Cesium.Cartesian3.fromDegreesArray(ring.flat()), width: 1,
          clampToGround: true, material: Cesium.Color.fromCssColorString('#ffb46e').withAlpha(age === 0 ? .42 : .22),
        } })
      }))
    }
    const draw = (current: typeof frame, name: string, color: string) => current.geometry.coordinates.forEach((polygon, i) => {
      const ring = polygon[0]
      if (!ring) return
      add({ id: `sim-front-${frameIndex}-${name}-${i}`,
        polygon: { show: !arrivalVisible, hierarchy: new Cesium.PolygonHierarchy(Cesium.Cartesian3.fromDegreesArray(ring.flat()), polygon.slice(1).map(hole => new Cesium.PolygonHierarchy(Cesium.Cartesian3.fromDegreesArray(hole.flat())))), material: Cesium.Color.fromCssColorString(color).withAlpha(.14), classificationType: Cesium.ClassificationType.TERRAIN, zIndex: 2 },
      })
      polygon.forEach((border, j) => add({ id: `sim-front-${frameIndex}-${name}-${i}-edge-${j}`, polyline: { positions: Cesium.Cartesian3.fromDegreesArray(border.flat()), width: 2, clampToGround: true, material: Cesium.Color.fromCssColorString(color) } }))
    })
    if (simulation) draw(frame, 'a', '#ed792f')
    const other = [...(comparison?.frames ?? [])].reverse().find(f => f.elapsed_seconds <= frame.elapsed_seconds)
    if (comparison && other && frame.elapsed_seconds <= comparison.frames.at(-1)!.elapsed_seconds) draw(other, 'b', '#42a5d7')
    cache.set(frameIndex, added)
    if (cache.size > 8) {
      const oldest = cache.keys().next().value!
      cache.get(oldest)!.forEach(e => viewer.entities.remove(e)); cache.delete(oldest)
    }
    viewer.scene.requestRender()
  }, [simulation, comparison, frameIndex, arrivalVisible])

  const scenarioId = simulation?.id
  useEffect(() => {
    const viewer = viewerRef.current
    if (!viewer || !arrivalVisible || !scenarioId) return
    const abort = new AbortController()
    const entities: Cesium.Entity[] = []
    const arrivalPath = replayMode ? `/api/v1/replays/${replayId}/arrival` : `/api/v1/simulations/${scenarioId}/arrival`
    api<Arrival>(arrivalPath, { signal: abort.signal }).then(({ features }) => {
      if (abort.signal.aborted || viewer.isDestroyed()) return
      const last = simulation?.frames.at(-1)?.elapsed_seconds || 1
      for (const feature of features) {
        const color = Cesium.Color.fromCssColorString(arrivalColors[arrivalStep(feature.properties.elapsed_seconds, last)])
        for (const [outer, ...holes] of feature.geometry.coordinates) {
          entities.push(viewer.entities.add({ polygon: {
            hierarchy: new Cesium.PolygonHierarchy(Cesium.Cartesian3.fromDegreesArray(outer.flat()), holes.map(r => new Cesium.PolygonHierarchy(Cesium.Cartesian3.fromDegreesArray(r.flat())))),
            material: color.withAlpha(.30), classificationType: Cesium.ClassificationType.TERRAIN,
          } }))
        }
      }
      viewer.scene.requestRender()
    }).catch((error: Error) => { if (!abort.signal.aborted) setNotice(error.message) })
    return () => { abort.abort(); if (!viewer.isDestroyed()) entities.forEach(entity => viewer.entities.remove(entity)) }
  }, [arrivalVisible, scenarioId, replayMode, replayId])

  useEffect(() => {
    const viewer = viewerRef.current
    if (!viewer || !hotspots) return
    const points = hotspots.features.map(({ geometry: { coordinates: [lon, lat] } }) => viewer.entities.add({
      position: Cesium.Cartesian3.fromDegrees(lon, lat), point: { pixelSize: 6, color: Cesium.Color.GOLD, outlineColor: Cesium.Color.BLACK, outlineWidth: 1, heightReference: Cesium.HeightReference.CLAMP_TO_GROUND },
    }))
    return () => { if (!viewer.isDestroyed()) points.forEach(p => viewer.entities.remove(p)) }
  }, [hotspots])

  const inDomain = !!domain && selection.lat >= domain.bounds.south && selection.lat <= domain.bounds.north && selection.lon >= domain.bounds.west && selection.lon <= domain.bounds.east
  const selectedWeather = weatherField ? (() => {
    const row = weatherField.latitudes.reduce((best, value, index) => Math.abs(value - selection.lat) < Math.abs(weatherField.latitudes[best]! - selection.lat) ? index : best, 0)
    const col = weatherField.longitudes.reduce((best, value, index) => Math.abs(value - selection.lon) < Math.abs(weatherField.longitudes[best]! - selection.lon) ? index : best, 0)
    return { value: weatherField.values[row]?.[col], direction: weatherField.direction_to_deg?.[row]?.[col] }
  })() : null
  const currentSeconds = simulation?.frames[frameIndex]?.elapsed_seconds ?? 0
  const selectedHourText = simulationTime(simulation?.weather?.time, Math.floor(currentSeconds / 3600) * 3600).slice(0, 13).replace(/[- ]/g, '')
  windFraction.current = simulation && weatherField?.time === selectedHourText && weatherHour === Math.floor(currentSeconds / 3600) ? (currentSeconds % 3600) / 3600 : 0
  const comparisonFrame = comparison && currentSeconds <= (comparison.frames.at(-1)?.elapsed_seconds ?? 0) ? [...comparison.frames].reverse().find(f => f.elapsed_seconds <= currentSeconds) : undefined
  const windAt = (result: SimResult, seconds: number) => {
    const w = result.weather
    const hour = w?.hourly?.[Math.min(Math.floor(seconds / 3600), w.hourly.length - 1)]
    return hour ? [hour.u_mean_ms, hour.v_mean_ms] : seconds <= 3600 && w ? [w.u_mean_ms ?? w.u_ms, w.v_mean_ms ?? w.v_ms] : undefined
  }
  const windA = simulation && windAt(simulation, currentSeconds), windB = comparison && windAt(comparison, currentSeconds)

  async function refreshWeather() {
    setBusy(true); setNotice('Consultando GFS y preparando meteorología…')
    try {
      if (source === 'gfs_27km') {
        const result = await api<{ shape: number[]; valid_from: string; valid_to: string }>('/api/v1/weather/gfs-grid/refresh', { method: 'POST' })
        setWeatherSource('gfs'); setWeatherCount(result.shape[0]!); setWeatherOffset(0); setWeatherHour(0); setWeatherAvailable(true); setLayer('temperature'); setReplayMode(false)
        setNotice(`GFS convencional · ${result.valid_from}–${result.valid_to} UTC · grilla 17×13 de ~27 km. No es salida IA.`)
        return
      }
      const result = await api<{ metadata: { valid_from: string; valid_to: string; latency_seconds: number; forecast_start_index: number; prediction_shape: number[] }; cached: boolean }>('/api/v1/weather/refresh?hours=24', { method: 'POST' })
      setWeatherAvailable(true)
      setReplayMode(false)
      setWeatherSource('ai')
      setLayer('temperature')
      setWeatherOffset(result.metadata.forecast_start_index); setWeatherCount(Math.min(24, result.metadata.prediction_shape[0] - result.metadata.forecast_start_index)); setWeatherHour(0)
      setNotice(`Meteorología de modelo lista · ${result.metadata.valid_from}–${result.metadata.valid_to} UTC · ${result.cached ? 'caché' : `${result.metadata.latency_seconds.toFixed(1)} s de inferencia`}`)
    } catch (error) { setNotice((error as Error).message) }
    finally { setBusy(false) }
  }

  async function runScenario() {
    setBusy(true); setNotice('Validando recursos y configuración…')
    try {
      const result = await api<SimResult>('/api/v1/simulations', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ latitude: selection.lat, longitude: selection.lon, duration_hours: hours, source, model: fireModel }) })
      setWeatherDeltas([])
      setIntersections([])
      setSignature(''); setComparison(null); setReplayId(''); setReplayMode(false)
      setSimulation(result); setFrameIndex(0);  setNotice(source === 'technical' ? 'Prueba técnica sintética completada · no es un pronóstico.' : `Escenario experimental ${source === 'ai_3km' ? 'IA v19' : 'GFS'} completado · no es un pronóstico.`)
      setResultType('Completado'); setResultDraft(draft); setArrivalVisible(false); setPlaying(false); fitScenario(result)
      api<SavedScenario[]>('/api/v1/simulations').then(setSavedScenarios).catch(() => {})
    } catch (error) { setNotice((error as Error).message) }
    finally { setBusy(false) }
  }

  async function runComparison() {
    setBusy(true); setNotice('Ejecutando comparación con la misma configuración física…')
    try {
      const result = await api<ComparisonResult & { replay_id: string }>('/api/v1/comparisons/gfs-v19', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ latitude: selection.lat, longitude: selection.lon, duration_hours: hours, source: 'gfs_27km', model: fireModel }),
      })
      setSimulation(result.gfs); setComparison(result.ai); setFrameIndex(0);  setPlaying(false)
      setWeatherDeltas(result.weather_differences)
      setIntersections(result.intersections)
      setSignature(result.signature)
      setReplayId(result.replay_id); setReplayMode(false)
      setNotice(`Comparación GFS/IA v19 · firma ${result.signature.slice(0, 16)}… · diferencias no implican mayor precisión.`)
      setResultType('Comparación'); setResultDraft(draft); setArrivalVisible(false); fitScenario(result.gfs)
      api<SavedScenario[]>('/api/v1/simulations').then(setSavedScenarios).catch(() => {})
    } catch (error) { setNotice((error as Error).message) }
    finally { setBusy(false) }
  }

  async function openReplay(requestedId = replayInput) {
    try {
      const id = requestedId.trim()
      if (!/^[a-f0-9]{64}$/.test(id)) throw new Error('Introduce un identificador de reproducción válido.')
      const { comparison: record } = await api<{ comparison: ComparisonResult }>(`/api/v1/replays/${id}`)
      setSimulation(record.gfs); setComparison(record.ai); setSignature(record.signature)
      setIntersections(record.intersections); setWeatherDeltas(record.weather_differences); setReplayId(id)
      setReplayMode(true); setWeatherAvailable(true); setWeatherSource('gfs'); setLayer('terrain')
       setFrameIndex(0); setPlaying(false); setNotice('Reproducción almacenada · sin inferencia en tiempo real.')
      setLayer('terrain'); setResultType('Comparación guardada'); setResultDraft(''); setArrivalVisible(false); fitScenario(record.gfs)
    } catch (error) { setNotice((error as Error).message) }
  }

  useEffect(() => {
    const demo = new URLSearchParams(window.location.search).get('demo')
    if (demo) { setReplayInput(demo); void openReplay(demo) }
  }, [])

  return <main className="app-shell">
    <header className="topbar">
      <div className="product-title">Simulador de incendios forestales</div>
      <div className="top-meta"><span>Áncash · Perú</span><i />{ready?.model_available ? <span className="status-dot">Modelo listo</span> : <span className="status-muted">Modelo incompleto</span>}</div>
      <button className="top-toggle" onClick={() => setControlsOpen(v => !v)} aria-expanded={controlsOpen}>Escenario</button>
      <button className="source-button" onClick={() => setRightOpen(v => !v)}>Fuentes y supuestos</button>
    </header>
    <section className={`workspace ${rightOpen ? '' : 'no-info'} ${controlsOpen ? '' : 'no-controls'}`}>
      {controlsOpen && <aside className="control-panel">
        <div className="section-kicker">ESCENARIO</div>
        <h1>Explorar propagación</h1>
        <p className="subtle">Elige una ubicación en el mapa para definir el punto hipotético de inicio.</p>
        <div className="field-row"><label>Centro del escenario</label><span>{selection.lat.toFixed(4)}°, {selection.lon.toFixed(4)}°</span></div>
        <div className="field-row"><label>Fuente meteorológica</label></div>
        <div className="segmented" role="group" aria-label="Fuente meteorológica">
          <button className={source === 'gfs_27km' ? 'selected' : ''} onClick={() => setSource('gfs_27km')}>GFS · ~27 km</button>
          <button className={source === 'ai_3km' ? 'selected' : ''} onClick={() => setSource('ai_3km')}>Modelo · ~3 km</button>
        </div>
        {source === 'technical' ? <div className="field-row"><label>Duración de prueba</label><span>6 minutos</span></div> : <><div className="field-row"><label htmlFor="duration">Horizonte</label><span>{hours} horas</span></div>
        <input id="duration" className="range" type="range" min="1" max="24" value={hours} onChange={e => setHours(Number(e.target.value))} /></>}
        <details className="advanced"><summary>Opciones técnicas</summary><button className="text-action" onClick={() => setSource('technical')}>Modo sintético</button><label htmlFor="fire-model">Motor de propagación</label><select id="fire-model" value={fireModel} onChange={e => setFireModel(e.target.value as 'Rothermel' | 'WindDriven')}><option value="Rothermel">Rothermel · experimental</option><option value="WindDriven">WindDriven · diagnóstico</option></select><p>En el piloto de Huaraz, Rothermel usa Copernicus DSM y cobertura WorldCover de 2021; fuera del piloto se usa el DEM oficial y combustible uniforme. Correspondencia de combustible supuesta y no calibrada; T y RH no intervienen en la propagación.</p></details>
        <button className="primary-action" disabled={!inDomain || busy || (source === 'ai_3km' && !ready?.model_available)} onClick={runScenario}>{busy ? 'Preparando…' : source === 'technical' ? 'Ejecutar prueba técnica' : source === 'ai_3km' ? 'Ejecutar escenario IA v19' : 'Ejecutar escenario GFS'}</button>
        <button className="text-action" disabled={!inDomain || busy || !ready?.model_available} onClick={runComparison}>Comparar GFS vs. IA v19</button>
        {!inDomain && <div className="inline-warning">Ubicación fuera del dominio de la IA. El área no se extrapola.</div>}
        {ready && !ready.model_available && <div className="inline-warning">La meteorología IA todavía no está preparada.</div>}
        {source !== 'technical' && <button className="text-action" onClick={refreshWeather} disabled={busy || !inDomain}>{source === 'gfs_27km' ? 'Consultar GFS convencional' : 'Actualizar GFS e inferencia IA'}</button>}
        {weatherAvailable && <div>{!replayMode && <><div className="field-row"><label htmlFor="weather-hour">Hora meteorológica · {weatherSource === 'gfs' ? 'GFS' : 'IA'}</label><span>{weatherField?.time ?? 'UTC'}</span></div><input id="weather-hour" className="range" type="range" min="0" max={weatherCount - 1} value={weatherHour} onChange={e => setWeatherHour(Number(e.target.value))} /></>}<label htmlFor="weather-opacity">Transparencia</label><input id="weather-opacity" className="range" type="range" min="0.1" max="0.8" step="0.05" value={weatherOpacity} onChange={e => setWeatherOpacity(Number(e.target.value))} /></div>}
        {layer === 'wind' && showWind && <div className="field-row"><label htmlFor="wind-density">Calidad del viento</label><select id="wind-density" value={windDensity} onChange={e => setWindDensity(Number(e.target.value))}><option value={40}>Baja</option><option value={100}>Media</option><option value={180}>Alta</option></select></div>}
        {simulation && <div className="scenario-result"><strong>{previousResult ? 'Resultado anterior · borrador modificado' : resultType}</strong><p>Área encerrada al instante seleccionado</p><p><i style={{ background: '#ed792f' }} />{scenarioLabel(simulation.mode)} · {((simulation.frames[frameIndex]?.enclosed_area_m2 ?? 0) / 10000).toFixed(2)} ha</p>{comparisonFrame && <p><i style={{ background: '#42a5d7' }} />{scenarioLabel(comparison!.mode)} · {(comparisonFrame.enclosed_area_m2 / 10000).toFixed(2)} ha</p>}{signature && <p>La diferencia no mide precisión predictiva.</p>}</div>}
        {notice && <div className="notice" role="status">{notice}</div>}
        <details className="advanced"><summary>Reproducción local</summary>
          <label>Identificador <input value={replayInput} onChange={e => setReplayInput(e.target.value)} /></label>
          <button className="text-action" disabled={busy} onClick={() => void openReplay()}>Abrir reproducción</button>
          {replayId && <><a download={`${replayId}.json`} href={`/api/v1/replays/${replayId}`}>Exportar archivo privado</a></>}
          {replayMode && <label>Meteorología almacenada <select value={weatherSource} onChange={e => setWeatherSource(e.target.value === 'ai' ? 'ai' : 'gfs')}><option value="gfs">GFS</option><option value="ai">IA v19</option></select></label>}
        </details>
        {savedScenarios.length > 0 && <div className="field-row"><label htmlFor="saved">Simulaciones guardadas</label><select id="saved" defaultValue="" onChange={e => openScenario(e.target.value)}><option value="">Seleccionar…</option>{savedScenarios.map(s => <option key={s.id} value={s.id}>{s.created_at?.slice(0, 16)} · {scenarioLabel(s.mode)}</option>)}</select></div>}
        {simulation && savedScenarios.length > 0 && <div className="field-row"><label htmlFor="compare">Superponer escenario B</label><select id="compare" defaultValue="" onChange={e => openComparison(e.target.value)}><option value="">Ninguno</option>{savedScenarios.filter(s => s.id !== simulation.id).map(s => <option key={s.id} value={s.id}>{s.created_at?.slice(0, 16)} · {scenarioLabel(s.mode)}</option>)}</select></div>}
        <div className="panel-bottom">Herramienta experimental. No usar para evacuación ni combate.</div>
      </aside>}

      <div className="map-column">
        <div className="map-toolbar">
          <div className="layer-switch" aria-label="Capas"><button className={layer === 'terrain' ? 'active' : ''} onClick={() => setLayer('terrain')}>Terreno</button><button className={layer === 'temperature' ? 'active' : ''} disabled={!weatherAvailable} onClick={() => setLayer('temperature')}>Temperatura</button><button className={layer === 'humidity' ? 'active' : ''} disabled={!weatherAvailable} onClick={() => setLayer('humidity')}>Humedad</button><button className={layer === 'vpd' ? 'active' : ''} disabled={!weatherAvailable} onClick={() => setLayer('vpd')}>VPD</button><button className={layer === 'wind' ? 'active' : ''} disabled={!weatherAvailable} onClick={() => setLayer('wind')}>Viento</button></div>
          <div className="map-resolution">{weatherField ? `${weatherField.latitudes.length} × ${weatherField.longitudes.length} · ~${weatherField.resolution_km} km` : domain ? `${domain.model_grid.rows} × ${domain.model_grid.cols} · ~3 km` : 'Dominio cargando'}</div>
          {layer === 'wind' && <button className="source-button" onClick={() => setShowWind(v => !v)}>{showWind ? 'Ocultar viento' : 'Mostrar viento'}</button>}
          <button className="source-button" onClick={() => { ++framing.current; if (viewerRef.current) regionalView(viewerRef.current) }}>Vista regional</button>
        </div>
        <div className="map" ref={mapRef} />
        <button className="map-compass" title="Clic: norte · Flechas: girar o inclinar" aria-label="Restablecer norte" onClick={() => { if (viewerRef.current) orientView(viewerRef.current, 0) }} onKeyDown={event => {
          const viewer = viewerRef.current
          if (!viewer || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return
          event.preventDefault()
          const { heading } = viewer.camera
          if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') orientView(viewer, Math.round(heading / (Math.PI / 2)) * Math.PI / 2 + (event.key === 'ArrowRight' ? 1 : -1) * Math.PI / 2)
          else orientView(viewer, heading, Cesium.Math.toRadians(event.key === 'ArrowUp' ? -89 : -44))
        }}><span ref={compassRef}>▲ N</span></button>
        <div ref={scaleRef} className="map-scale" hidden />
        {simulation && <button className="arrival-toggle" aria-pressed={arrivalVisible} onClick={() => setArrivalVisible(v => !v)}>Tiempo de llegada</button>}
        {arrivalVisible && simulation && <div className="map-legend"><div className="arrival-steps">{arrivalColors.map((color, i) => { const total = simulation.frames.at(-1)?.elapsed_seconds ?? 0; return <span key={color} style={{ '--swatch': color } as React.CSSProperties}>{durationLabel(Math.round(total * i / 6))}–{durationLabel(Math.round(total * (i + 1) / 6))}</span> })}</div>Primera inclusión en los perímetros simulados (h:min).</div>}
        {weatherField && <div className="map-legend"><div className={`legend-ramp ${weatherField.variable}`} /><div>{weatherField.variable === 'VPD' ? 'Sequedad atmosférica · VPD ' : ''}{Math.min(...weatherField.values.flat()).toFixed(1)}–{Math.max(...weatherField.values.flat()).toFixed(1)} {weatherField.unit}</div></div>}
        <div className="map-caption"><span>Esri World Imagery · atribución en el mapa</span><span>{layer === 'terrain' ? terrainStatus : weatherField ? `${weatherField.variable === 'wind_speed' ? 'Viento · velocidad y dirección' : weatherField.variable} · ${weatherField.time} UTC · ~${weatherField.resolution_km} km · ${weatherField.metadata.source}` : 'Capa meteorológica · esperando datos'}</span></div>
        <div className="timeline">
          <button className="play-button" disabled={!simulated} onClick={() => setPlaying(v => !v)} aria-label={playing ? 'Pausar' : 'Reproducir'}>{playing ? 'Ⅱ' : '▶'}</button>
          <button className="play-button" disabled={!simulated} onClick={() => { setPlaying(false); setFrameIndex(0) }} aria-label="Reiniciar">↺</button>
          <span className="time-current">{simulation ? `${durationLabel(currentSeconds, simulation.mode === 'technical_synthetic')} / ${durationLabel(simulation.frames.at(-1)?.elapsed_seconds ?? 0, simulation.mode === 'technical_synthetic')} h` : '—:—'}</span>
          <input aria-label="Tiempo de simulación" className="range timeline-range" type="range" min="0" max={Math.max(0, (simulation?.frames.length ?? 1) - 1)} value={frameIndex} disabled={!simulated} onChange={e => { setPlaying(false); setFrameIndex(Number(e.target.value)) }} />
          <select aria-label="Velocidad de reproducción" value={playbackRate} onChange={e => setPlaybackRate(Number(e.target.value))}><option value={1}>1×</option><option value={2}>2×</option><option value={4}>4×</option></select>
          <span className="timeline-state">{simulated ? (previousResult ? 'Resultado anterior' : resultType) : busy ? 'En ejecución' : 'Sin resultado'}</span>
        </div>
      </div>

      {rightOpen && <aside className="info-panel">
        <div className="section-kicker">ESTADO DEL SISTEMA</div>
        <h2>Datos y límites</h2>
        <dl className="facts"><div><dt>NASA FIRMS</dt><dd>{firmsConfigured ? 'Configurado · consulta bajo demanda' : 'Capa no disponible sin configuración del servidor'}</dd></div>
          <div><dt>Inferencia meteorológica</dt><dd>{ready?.model_available ? 'Disponible' : 'Bloqueada por artefactos faltantes'}</dd></div>
          <div><dt>Propagación</dt><dd>ForeFire · Rothermel experimental o WindDriven diagnóstico</dd></div>
          <div><dt>Entrada al fuego</dt><dd>GFS y territorio remuestreados a 200 m; viento actualizado por hora. En el piloto: Copernicus DSM y WorldCover 2021; fuera: DEM oficial.</dd></div>
          <div><dt>Combustible</dt><dd>WorldCover en el piloto; correspondencia indicativa no calibrada. Fuera del piloto: uniforme supuesto.</dd></div>
          <div><dt>Cobertura IA</dt><dd>{domain ? `${domain.bounds.south.toFixed(2)}–${domain.bounds.north.toFixed(2)}° N/S · Áncash` : 'Cargando límites…'}</dd></div>
        </dl>
        {firmsConfigured && <details className="advanced"><summary>Anomalías térmicas · NASA FIRMS</summary>
          <button className="text-action" onClick={() => api<Hotspots>('/api/v1/hotspots').then(setHotspots).catch((error: Error) => setNotice(error.message))}>Consultar VIIRS</button>
          {hotspots && <p role="status">{hotspots.message}</p>}
          {!!hotspots?.features.length && <label>Usar como referencia <select defaultValue="" onChange={e => {
            if (!e.target.value) return
            const point = hotspots?.features[Number(e.target.value)]
            if (point) { const [lon, lat] = point.geometry.coordinates; setSelection({ lon, lat }); if (viewerRef.current) regionalView(viewerRef.current, lon, lat, 8500) }
          }}><option value="">Seleccionar detección</option>{hotspots?.features.map(({ properties: p }, i) => <option key={`${p.observed_at}-${i}`} value={i}>{p.observed_at} · {p.satellite} · {p.confidence}</option>)}</select></label>}
        </details>}
        {selectedWeather && inDomain && <div className="selected-weather"><div className="section-kicker">PÍXEL MÁS CERCANO · ~{weatherField?.resolution_km} KM</div><div>{selectedWeather.value?.toFixed(1)} {weatherField?.unit}{weatherField?.variable === 'wind_speed' && selectedWeather.direction !== undefined && selectedWeather.direction >= 0 ? ` · hacia ${selectedWeather.direction.toFixed(0)}°` : ''}</div></div>}
        {simulation && <div className="selected-weather"><div className="section-kicker">ESCENARIO EXPERIMENTAL</div><div>{simulation.engine}</div><div>Área encerrada: {((simulation.frames[frameIndex]?.enclosed_area_m2 ?? 0) / 10000).toFixed(2)} ha</div><p>{simulation.assumptions}</p><p>{simulation.area_note}</p></div>}
        {comparison && simulation && <div className="selected-weather"><div className="section-kicker">SUPERPOSICIÓN · A NARANJA / B AZUL</div><div>Escenario B: {comparison.weather?.source ?? 'fuente no disponible'}</div><div>Área B: {comparisonFrame ? `${(comparisonFrame.enclosed_area_m2 / 10000).toFixed(2)} ha` : 'sin dato a este tiempo'}</div>{comparisonFrame && <div>Δ área A−B: {((simulation.frames[frameIndex].enclosed_area_m2 - comparisonFrame.enclosed_area_m2) / 10000).toFixed(2)} ha</div>}{windA?.every(x => x !== undefined) && windB?.every(x => x !== undefined) && <div>Δ viento medio A−B: U {(windA[0]! - windB[0]!).toFixed(2)}, V {(windA[1]! - windB[1]!).toFixed(2)} m/s</div>}<p>Tiempo transcurrido sincronizado; la superposición no garantiza condiciones pareadas ni horas UTC iguales.</p></div>}
        {weatherDeltas.length > 0 && (() => { const d = weatherDeltas[Math.min(Math.floor(currentSeconds / 3600), weatherDeltas.length - 1)]!; return <div className="selected-weather"><div className="section-kicker">IA − GFS · MEDIA DEL DOMINIO</div><div>{d.time} UTC · T {d.delta_t_c.toFixed(2)} °C · RH {d.delta_rh_percent_points.toFixed(2)} puntos</div><div>U {d.delta_u_ms.toFixed(2)} · V {d.delta_v_ms.toFixed(2)} m/s · VPD {d.delta_vpd_kpa.toFixed(2)} kPa</div></div> })()}
        {signature && <div className="selected-weather">Comparación controlada · firma <code title={signature}>{signature.slice(0, 12)}</code></div>}
        {intersections.filter(x => x.elapsed_seconds === currentSeconds).map(x => <div key={x.elapsed_seconds} className="selected-weather">Intersección: {(x.area_m2 / 10000).toFixed(2)} ha · Área exclusiva de cualquiera: {(x.symmetric_difference_m2 / 10000).toFixed(2)} ha</div>)}
        {simulation && !replayMode && <div className="selected-weather">
          <button className="text-action" onClick={() => {
            const id = simulation.id, elapsed = currentSeconds
            api<Exposure>(`/api/v1/simulations/${id}/exposure?elapsed_seconds=${elapsed}`)
              .then(result => setExposure({ id, elapsed, result })).catch((error: Error) => setNotice(error.message))
          }}>Consultar exposición potencial</button>
          {exposure && exposure.id === simulation.id && exposure.elapsed === currentSeconds && <div role="status">
            <p>{exposure.result.note}</p>
            {exposure.result.source && <p>{exposure.result.source} · {exposure.result.license}</p>}
            {exposure.result.items.slice(0, 10).map((item, i) => <div key={i}>{item.name}{item.intersecting_length_m !== undefined ? ` · ${item.intersecting_length_m.toFixed(0)} m` : ''}</div>)}
            {exposure.result.items.length > 10 && <p>{exposure.result.items.length - 10} elementos adicionales.</p>}
          </div>}
        </div>}
        <div className="divider"/><p className="scientific-note">Los focos térmicos satelitales no son perímetros confirmados. Un perímetro simulado, cuando esté disponible, representa un escenario experimental, no una predicción validada.</p>
      </aside>}
    </section>
  </main>
}
