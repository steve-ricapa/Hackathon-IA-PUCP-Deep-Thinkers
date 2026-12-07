"""
Mensajes de Chakra 3K en quechua de Áncash (runasimi, variedad Huaylas).

TRADUCCIÓN PRELIMINAR: frases cortas y fijas, armadas por el equipo con vocabulario básico
(qasa = helada, para = lluvia, qarpay = regar, junaq = día, paqas = noche). Antes de usarla con agricultores debe
revisarla un hablante nativo; por eso la app lo avisa al lado del mensaje.
"""
import agro


def _d(ts):
    return f"{ts.day:02d}/{ts.month:02d}"


def mensaje_whatsapp_qu(nombre, altitud, df, cultivo='Cualquier cultivo (genérico)'):
    n, vent, rieg = agro.noches(df, cultivo), agro.ventanas_fumigar(df), agro.dias_riego(df)
    lin = [f"🌱 *Chakra 3K* · {nombre} ({altitud:.0f} m)",
           f"{_d(df['hora'].iloc[0])} - {_d(df['hora'].iloc[-1])}", '']
    malas = n[n['nivel'] != 'sin riesgo'] if len(n) else n
    if len(malas):
        for _, r in malas.iterrows():
            que = 'QASA' if r['nivel'] == 'helada' else 'Qasa kanman'
            lin.append(f"❄️ {que} {_d(r['noche'])} paqas: {r['tmin']:.1f} °C ({r['hora_min'].hour}:00). "
                       f"Chakraykita qatay.")
    else:
        lin.append(f"❄️ Mana qasa kanqatsu ({n['tmin'].min():.1f} °C)." if len(n) else '❄️ Mana qasa kanqatsu.')
    if vent:
        lin.append('🧴 Fumiganapaq alli: ' + '; '.join(f"{_d(a)} {a.hour}-{b.hour}" for a, b, *_ in vent[:4]))
    else:
        lin.append('🧴 Kay junaqkuna ama fumigaytsu.')
    for _, r in rieg.iterrows():
        lin.append('💧 ' + (f"{_d(r['dia'])}: ama qarpaytsu, {r['lluvia_mm']:.0f} mm paranqa." if r['no_regar']
                           else f"{_d(r['dia'])}: qarpay {r['mejor_hora'].hour}:00."))
    lin += ['', '_Chakra 3K · Deep Thinkers, Hackathon IA PUCP_']
    return '\n'.join(lin)


def aviso_comunidad_qu(tabla, cultivo):
    lin = ['🌱 *Chakra 3K* · Callejón de Huaylas']
    for _, r in tabla.iterrows():
        if r['Helada'].startswith('🔴'):
            lin.append(f"- {r['Pueblo']}: QASA, {r['Mín. noche (°C)']} °C")
        elif r['Helada'].startswith('🟠'):
            lin.append(f"- {r['Pueblo']}: qasa kanman, {r['Mín. noche (°C)']} °C")
    if len(lin) == 1:
        lin.append('Mana qasa kanqatsu llaqtakunachaw.')
    return '\n'.join(lin)
