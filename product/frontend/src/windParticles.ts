import * as Cesium from 'cesium'

export type WindGrid = { latitudes: number[]; longitudes: number[]; wind_u?: number[][] | null; wind_v?: number[][] | null }
type Particle = { lat: number; lon: number; age: number; line: Cesium.Polyline; vertices: Cesium.Cartesian3[] }

/** Bounded illustrative 2-D streamlets; not a three-dimensional flow model. */
export function addWindParticles(viewer: Cesium.Viewer, grid: WindGrid, next: WindGrid | null, fraction: () => number, count = 120): () => void {
  const { latitudes: ys, longitudes: xs, wind_u: u, wind_v: v } = grid
  if (!u || !v || ys.length < 2 || xs.length < 2) return () => {}
  const collection = viewer.scene.primitives.add(new Cesium.PolylineCollection())
  const bounds = Cesium.Rectangle.fromDegrees(xs[0], ys[0], xs.at(-1)!, ys.at(-1)!)
  const visibleBounds = () => {
    const view = viewer.camera.computeViewRectangle()
    return view ? Cesium.Rectangle.intersection(bounds, view) : bounds
  }
  let visible = visibleBounds()
  const seed = (p: Particle) => {
    const region = visible ?? bounds
    p.lat = Cesium.Math.toDegrees(region.south + Math.random() * (region.north - region.south))
    p.lon = Cesium.Math.toDegrees(region.west + Math.random() * (region.east - region.west))
    p.age = Math.random() * 50
    p.line.show = false
    return p
  }
  const particles = Array.from({ length: Math.min(200, Math.max(0, count)) }, () => seed({ lat: 0, lon: 0, age: 0,
    line: collection.add({ width: 1.3, material: Cesium.Material.fromType('Color', { color: Cesium.Color.WHITE.withAlpha(.75) }), show: false }),
    vertices: [new Cesium.Cartesian3(), new Cesium.Cartesian3(), new Cesium.Cartesian3()],
  }))
  const sample = (lat: number, lon: number): [number, number] | null => {
    const r = ys.findIndex(y => y > lat) - 1, c = xs.findIndex(x => x > lon) - 1
    if (r < 0 || c < 0) return null
    const fy = (lat - ys[r]) / (ys[r + 1] - ys[r]), fx = (lon - xs[c]) / (xs[c + 1] - xs[c])
    const interp = (a: number[][]) => (1 - fy) * ((1 - fx) * a[r][c] + fx * a[r][c + 1]) + fy * ((1 - fx) * a[r + 1][c] + fx * a[r + 1][c + 1])
    let a = interp(u), b = interp(v)
    if (next?.wind_u && next.wind_v) {
      const t = Math.max(0, Math.min(1, fraction()))
      a = a * (1 - t) + interp(next.wind_u) * t
      b = b * (1 - t) + interp(next.wind_v) * t
    }
    return Number.isFinite(a) && Number.isFinite(b) ? [a, b] : null
  }
  const carto = new Cesium.Cartographic()
  let moving = false
  const heightCache = new Map<string, number>()
  const start = viewer.camera.moveStart.addEventListener(() => { moving = true; collection.show = false })
  const stop = viewer.camera.moveEnd.addEventListener(() => { moving = false; heightCache.clear(); collection.show = true })
  const tiles = viewer.scene.globe.tileLoadProgressEvent.addEventListener(count => { if (count === 0) heightCache.clear() })
  const setVertex = (lon: number, lat: number, position: Cesium.Cartesian3) => {
    Cesium.Cartographic.fromDegrees(lon, lat, 0, carto)
    // Reuse near-identical surface samples along consecutive streak segments.
    const key = `${Math.round(lon * 4000)}:${Math.round(lat * 4000)}`
    let h = heightCache.get(key)
    if (h === undefined) {
      h = viewer.scene.globe.getHeight(carto)
      if (h !== undefined && Number.isFinite(h)) {
        if (heightCache.size >= 2048) heightCache.clear()
        heightCache.set(key, h)
      }
    }
    if (h === undefined || !Number.isFinite(h)) return false
    carto.height = h + 10
    Cesium.Ellipsoid.WGS84.cartographicToCartesian(carto, position)
    return true
  }
  const timer = window.setInterval(() => {
    if (document.hidden || moving || viewer.isDestroyed() || !viewer.useDefaultRenderLoop) return
    visible = visibleBounds()
    for (const p of particles) {
      if (!visible) { p.line.show = false; continue }
      Cesium.Cartographic.fromDegrees(p.lon, p.lat, 0, carto)
      if (!Cesium.Rectangle.contains(visible, carto)) { seed(p); continue }
      const uv = sample(p.lat, p.lon)
      if (!uv || ++p.age > 80) { seed(p); continue }
      if (Math.hypot(...uv) < .1) { p.line.show = false; continue }
      const phi = Cesium.Math.toRadians(p.lat), e2 = .00669437999014, a = 6378137
      const w = Math.sqrt(1 - e2 * Math.sin(phi) ** 2)
      // Display advection only, with a short segment and three surface samples.
      const dLat = Cesium.Math.toDegrees(uv[1] * 30 / (a * (1 - e2) / w ** 3))
      const dLon = Cesium.Math.toDegrees(uv[0] * 30 / (a / w * Math.cos(phi)))
      const endLat = p.lat + dLat, endLon = p.lon + dLon
      if (!sample(endLat, endLon)) { seed(p); continue }
      if (!p.vertices.every((position, i) => setVertex(p.lon + dLon * i / 2, p.lat + dLat * i / 2, position))) { p.line.show = false; continue }
      p.line.positions = p.vertices
      p.line.show = true
      p.lon = endLon; p.lat = endLat
    }
    viewer.scene.requestRender()
  }, 100)
  return () => { window.clearInterval(timer); if (!viewer.isDestroyed()) { start(); stop(); tiles(); viewer.scene.primitives.remove(collection); viewer.scene.requestRender() } }
}
