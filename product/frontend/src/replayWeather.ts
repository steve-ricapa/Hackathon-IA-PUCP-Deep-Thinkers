export type WeatherArchive = { latitudes: number[]; longitudes: number[]; values: number[][][][] }

export function replayWeather(archive: WeatherArchive, index: number, variable: string, time: string, source: string) {
  const field = archive.values[index]
  if (!field) return null
  const coarse = archive.latitudes[0] > archive.latitudes.at(-1)!
  const rows = coarse ? [...field].reverse() : field
  const minKelvin = 273.15
  const values = rows.map(row => row.map(([rh, kelvin, u, v]) => {
    const t = kelvin - minKelvin
    if (variable === 'VPD') return .6108 * Math.exp(17.27 * t / (t + 237.3)) * (1 - rh / 100)
    return variable === 'T' ? t : variable === 'RH' ? rh : Math.hypot(u, v)
  }))
  return { values, time, variable, unit: variable === 'VPD' ? 'kPa' : variable === 'T' ? '°C' : variable === 'RH' ? '%' : 'm/s',
    latitudes: coarse ? [...archive.latitudes].reverse() : archive.latitudes, longitudes: archive.longitudes,
    metadata: { source: `${source} · reproducción almacenada` }, resolution_km: coarse ? 27 : 3,
    elevation_m: [], direction_to_deg: null,
    wind_u: rows.map(row => row.map(cell => cell[2])), wind_v: rows.map(row => row.map(cell => cell[3])),
  }
}
