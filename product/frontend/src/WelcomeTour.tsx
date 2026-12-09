import { useEffect, useRef } from 'react'

export const tourKey = 'fire-simulator.onboarding.v1'

export function initialTour(): number | null {
  if (new URLSearchParams(window.location.search).has('demo')) return null
  try {
    const state = localStorage.getItem(tourKey)
    if (state === 'completed' || state === 'dismissed') return null
    // The map selection and result are not stored by the tour. Resume at the map.
    return state === 'started' ? 1 : 0
  } catch { return 0 }
}

export function rememberTour(state: 'started' | 'completed' | 'dismissed') {
  try { localStorage.setItem(tourKey, state) } catch { /* storage is optional */ }
}

const steps = [
  ['Explora cómo podría propagarse un incendio', 'Utiliza nuestro modelo meteorológico para simular escenarios sobre el terreno real de Áncash.'],
  ['Elige una ubicación', 'Selecciona en el mapa el lugar donde quieres explorar el inicio de un incendio hipotético.'],
  ['Configura el escenario', 'Elige cuántas horas quieres simular y qué pronóstico meteorológico deseas utilizar.'],
  ['Ejecuta la simulación', 'Pulsa Simular propagación. El cálculo considera el viento, las pendientes y la cobertura del terreno.'],
  ['Explora la evolución', 'Reproduce o arrastra la línea de tiempo. Usa la rueda para acercarte y arrastra con el botón derecho para girar e inclinar el mapa.'],
  ['Descubre la diferencia de nuestra IA', 'Compara el mismo escenario con ambos pronósticos. Las diferencias no demuestran cuál predice mejor un incendio real.'],
]

export default function WelcomeTour({ step, picked, hasResult, explored, running, onStep, onClose }: {
  step: number; picked: boolean; hasResult: boolean; explored: boolean; running: boolean;
  onStep: (step: number) => void; onClose: (completed: boolean) => void;
}) {
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => { if (step > 0) heading.current?.focus({ preventScroll: true }) }, [step])
  const next = step === 0 || step === 2 || (step === 1 && picked) || (step === 3 && hasResult) || (step === 4 && explored)
  return <aside className={`welcome-tour tour-step-${step}`} aria-labelledby="tour-heading" onKeyDown={e => { if (e.key === 'Escape') onClose(false) }}>
    <div className="tour-kicker">{step === 0 ? 'BIENVENIDA' : `RECORRIDO · ${step} DE 5`}</div>
    <h2 id="tour-heading" tabIndex={-1} ref={heading}>{steps[step][0]}</h2>
    <p>{steps[step][1]}</p>
    {step === 1 && <p className="tour-hint">{picked ? 'Punto seleccionado. Puedes continuar o elegir otro.' : 'El mapa sigue disponible: haz clic en un punto dentro de la zona de estudio.'}</p>}
    {step === 3 && running && <p className="tour-hint">La simulación está en curso. El paso siguiente se abrirá cuando haya resultados.</p>}
    <div className="tour-actions">
      {step > 0 && <button onClick={() => onStep(step - 1)}>Atrás</button>}
      <button onClick={() => onClose(false)}>{step === 0 ? 'Explorar por mi cuenta' : 'Omitir recorrido'}</button>
      {step === 5 ? <button className="tour-primary" onClick={() => onClose(true)}>Finalizar</button> :
        <button className="tour-primary" disabled={!next || (step === 3 && running)} onClick={() => onStep(step + 1)}>{step === 0 ? 'Comenzar recorrido' : 'Continuar'}</button>}
    </div>
  </aside>
}
