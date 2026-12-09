import * as Cesium from 'cesium'

/** Satellite imagery and true terrain are separate providers. */
export function createGeoViewer(element: HTMLElement): Cesium.Viewer {
  const viewer = new Cesium.Viewer(element, {
    animation: false, baseLayerPicker: false, geocoder: false, homeButton: false,
    infoBox: false, navigationHelpButton: false, sceneModePicker: false, timeline: false,
    selectionIndicator: false, fullscreenButton: false, sceneMode: Cesium.SceneMode.SCENE3D,
    requestRenderMode: true, maximumRenderTimeChange: Infinity,
    terrainProvider: new Cesium.EllipsoidTerrainProvider(),
    baseLayer: new Cesium.ImageryLayer(new Cesium.UrlTemplateImageryProvider({
      url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      credit: 'Powered by Esri · Esri, Maxar, Earthstar Geographics, and the GIS User Community', maximumLevel: 17,
    })),
  })
  const controls = viewer.scene.screenSpaceCameraController
  const drag = Cesium.CameraEventType
  controls.rotateEventTypes = drag.LEFT_DRAG
  controls.tiltEventTypes = [drag.RIGHT_DRAG, drag.MIDDLE_DRAG, drag.PINCH, { eventType: drag.LEFT_DRAG, modifier: Cesium.KeyboardEventModifier.CTRL }]
  controls.zoomEventTypes = [drag.WHEEL, drag.PINCH]
  controls.enableCollisionDetection = true
  controls.minimumZoomDistance = 140
  viewer.scene.globe.maximumScreenSpaceError = 2.5
  viewer.scene.globe.tileCacheSize = 160
  return viewer
}

export function installViewport(viewer: Cesium.Viewer, element: HTMLElement, compass: HTMLSpanElement | null, scale: HTMLElement | null) {
  const { scene, camera } = viewer
  const suppress = (event: Event) => event.preventDefault()
  scene.canvas.addEventListener('contextmenu', suppress)
  const observer = new ResizeObserver(() => { viewer.resize(); scene.requestRender() })
  observer.observe(element)
  const quality = (moving: boolean) => {
    scene.globe.maximumScreenSpaceError = moving ? 4 : 2.5
    viewer.resolutionScale = moving ? .85 : 1
    scene.requestRender()
  }
  const start = camera.moveStart.addEventListener(() => quality(true))
  const end = camera.moveEnd.addEventListener(() => quality(false))
  const update = scene.postRender.addEventListener(() => {
    if (compass) compass.style.transform = `rotate(${-camera.heading}rad)`
    if (!scale) return
    const x = scene.canvas.clientWidth / 2, y = scene.canvas.clientHeight * .78
    const ground = (x: number) => { const ray = camera.getPickRay(new Cesium.Cartesian2(x, y)); return ray && scene.globe.pick(ray, scene) }
    const a = ground(x - 40), b = ground(x + 40)
    if (!a || !b) { scale.hidden = true; return }
    const geodesic = new Cesium.EllipsoidGeodesic(Cesium.Cartographic.fromCartesian(a), Cesium.Cartographic.fromCartesian(b))
    const distance = geodesic.surfaceDistance
    if (!(distance > 0)) { scale.hidden = true; return }
    const pow = 10 ** Math.floor(Math.log10(distance))
    const rounded = (distance / pow >= 5 ? 5 : distance / pow >= 2 ? 2 : 1) * pow
    scale.hidden = false
    scale.style.width = `${80 * rounded / distance}px`
    scale.textContent = rounded >= 1000 ? `${rounded / 1000} km` : `${rounded} m`
  })
  return () => { observer.disconnect(); start(); end(); update(); scene.canvas.removeEventListener('contextmenu', suppress) }
}

export function orientView(viewer: Cesium.Viewer, heading?: number, pitch?: number) {
  const { camera, scene } = viewer
  const ray = camera.getPickRay(new Cesium.Cartesian2(scene.canvas.clientWidth / 2, scene.canvas.clientHeight / 2))
  const target = ray && scene.globe.pick(ray, scene)
  if (!target) return
  camera.flyToBoundingSphere(new Cesium.BoundingSphere(target, 0), { duration: .65, offset: new Cesium.HeadingPitchRange(heading ?? camera.heading, pitch ?? camera.pitch, Cesium.Cartesian3.distance(camera.positionWC, target)) })
}

/** Optional local/public Cesium terrain takes precedence over Cesium ion. */
export async function setRealTerrain(viewer: Cesium.Viewer, signal: AbortSignal): Promise<string> {
  let url = import.meta.env.VITE_TERRAIN_URL as string | undefined
  const token = import.meta.env.VITE_CESIUM_ION_TOKEN as string | undefined
  if (!url && !token) {
    try {
      const response = await fetch('/api/v1/terrain/layer.json', { signal })
      if (!response.ok) return 'Terreno local no preparado · elipsoide sin relieve.'
      url = '/api/v1/terrain/'
    } catch { return signal.aborted ? '' : 'Servicio de terreno inaccesible · elipsoide sin relieve.' }
  }
  if (!url && !token) return 'Sin proveedor de elevación: elipsoide plano; configure terreno Cesium o ion.'
  try {
    let terrain: Cesium.TerrainProvider
    if (url) terrain = await Cesium.CesiumTerrainProvider.fromUrl(url)
    else {
      Cesium.Ion.defaultAccessToken = token!
      terrain = await Cesium.createWorldTerrainAsync()
    }
    if (signal.aborted || viewer.isDestroyed()) return ''
    viewer.terrainProvider = terrain
    viewer.scene.globe.depthTestAgainstTerrain = true
    return url === '/api/v1/terrain/' ? 'Copernicus GLO-30 3D · Huaraz únicamente' : url ? 'Terreno Cesium externo' : 'Cesium World Terrain'
  } catch {
    return 'No se pudo cargar la elevación; se muestra el elipsoide plano.'
  }
}

export function regionalView(viewer: Cesium.Viewer, lon = -77.53, lat = -9.53, range = 18000) {
  const point = Cesium.Cartographic.fromDegrees(lon, lat)
  const height = viewer.scene.globe.getHeight(point) ?? 0
  const target = Cesium.Cartesian3.fromRadians(point.longitude, point.latitude, height)
  viewer.camera.flyToBoundingSphere(new Cesium.BoundingSphere(target, 500), {
    offset: new Cesium.HeadingPitchRange(Cesium.Math.toRadians(25), Cesium.Math.toRadians(-42), range), duration: 1.2,
  })
}
