"""Partidos de los próximos días antes de que se publiquen sus cuotas, sacados de openfootball (dominio público).

football-data.co.uk solo publica partidos con cuotas, los martes y los viernes. Entre medias la página se quedaba vacía.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import datos

log = logging.getLogger(__name__)
RAIZ = "https://raw.githubusercontent.com/openfootball"
# liga: (fichero, huso horario en el que vienen las horas)
FUENTES = {"E0": ("england/master/{t}/1-premierleague.txt", "Europe/London"), "E1": ("england/master/{t}/2-championship.txt", "Europe/London"),
           "SP1": ("espana/master/{t}/1-liga.txt", "Europe/Madrid"), "I1": ("italy/master/{t}/1-seriea.txt", "Europe/Rome"),
           "D1": ("deutschland/master/{t}/1-bundesliga.txt", "Europe/Berlin"), "F1": ("europe/master/france/{t}_fr1.txt", "Europe/Paris"),
           "N1": ("europe/master/netherlands/{t}_nl1.txt", "Europe/Amsterdam"), "P1": ("europe/master/portugal/{t}_pt1.txt", "Europe/Lisbon"),
           "SC0": ("europe/master/scotland/{t}_sco1.txt", "Europe/London"), "G1": ("europe/master/greece/{t}_gr1.txt", "Europe/Athens"),
           "T1": ("europe/master/turkey/{t}_tr1.txt", "Europe/Istanbul")}
DIAS = 6
_MES = {m: i for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}
_FECHA = re.compile(r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\s+(\w{3})[a-z]*[ /](\d{1,2})(?:\s+(\d{4}))?\s*$")
_PARTIDO = re.compile(r"^\s+(?:(\d{1,2})[:.](\d\d)\s+)?(\S.*?)\s+v\s+(\S.*?)\s*$")
# Cómo llama football-data a los que no se parecen a su nombre completo
APODO = {"manchester united": "man united", "manchester city": "man city", "nottingham forest": "nottm forest", "wolverhampton wanderers": "wolves",
         "west bromwich albion": "west brom", "queens park rangers": "qpr", "paris saint germain": "paris sg", "athletic club": "ath bilbao",
         "atletico de madrid": "ath madrid", "club atletico de madrid": "ath madrid", "internazionale milano": "inter", "borussia monchengladbach": "mgladbach",
         "sporting clube de portugal": "sp lisbon", "sporting cp": "sp lisbon", "sporting braga": "sp braga", "sporting clube de braga": "sp braga",
         "bayer 04 leverkusen": "leverkusen", "eintracht frankfurt": "ein frankfurt", "nec": "nijmegen",
         "real sociedad de futbol": "sociedad", "espanyol de barcelona": "espanol", "rcd espanyol de barcelona": "espanol", "olympique de marseille": "marseille",
         "athletic": "ath bilbao", "stade rennais": "rennes", "az": "az alkmaar", "psv": "psv eindhoven", "willem ii tilburg": "willem ii",
         "sporting de braga": "sp braga", "sporting de portugal": "sp lisbon", "ofi": "ofi crete", "volos": "volos nfc", "istanbul basaksehir": "buyuksehyr", "sheffield wednesday": "sheffield weds", "real racing club de santander": "santander", "deportivo la coruna": "la coruna", "deportivo": "la coruna", "rayo vallecano de madrid": "vallecano", "rayo vallecano": "vallecano", "deportivo alaves": "alaves", "celta fortuna": "celta b", "celta de vigo b": "celta b", "real sporting de gijon": "sp gijon", "sporting de gijon": "sp gijon", "real sociedad b": "sociedad b", "real sociedad de futbol b": "sociedad b", "real sociedad de futbol sad": "sociedad b", "hellas verona": "verona", "h verona": "verona",
         # y cómo los abrevia open-matchday
         "nottingham": "nottm forest", "psg": "paris sg", "b monchengladbach": "mgladbach", "newport": "newport county", "olympiacos piraeus": "olympiakos",
         "olympiacos": "olympiakos", "entella": "virtus entella", "raith": "raith rvs", "airdrieonians": "airdrie utd", "queen of the south": "queen of sth", "annan": "annan athletic",
         "basaksehir": "buyuksehyr", "spurs": "tottenham", "man utd": "man united", "havre athletic": "le havre", "r racing": "santander", "real sociedad ii": "sociedad b", "sporting gijon": "sp gijon"}


def limpio(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s).replace("ø", "o").replace("ß", "ss").replace("ı", "i")).encode("ascii", "ignore").decode().lower()
    s = " ".join(p for p in re.sub(r"[^a-z0-9]+", " ", s.replace("'", "")).split() if p not in _PAJA and not p.isdigit())
    return APODO.get(s, s)


_PAJA = {"fc", "cf", "afc", "sc", "ac", "as", "ssc", "ss", "us", "ud", "cd", "rc", "rcd", "sd", "sv", "vfb", "vfl", "tsg", "fsv", "bc", "bv", "sbv", "sl", "gd", "clube", "calcio", "football", "club"}


def leer(texto: str, huso: str) -> pd.DataFrame:
    """Los partidos sin resultado de un fichero Football.TXT, con la hora del Reino Unido como el resto de los datos."""
    out, fecha, anio, hora = [], None, None, None
    for linea in texto.splitlines():
        if "[" in linea:                             # aplazado o suspendido
            continue
        if m := _FECHA.match(linea):
            if m[1] not in _MES:
                continue
            mes = _MES[m[1]]
            anio = int(m[3]) if m[3] else (anio + 1 if fecha and mes < fecha.month else anio)
            fecha, hora = (datetime(anio, mes, int(m[2])) if anio else None), None
        elif fecha and (m := _PARTIDO.match(linea)) and not re.search(r"\d+-\d+", m[4]) and "(" not in m[4]:
            hora = (int(m[1]), int(m[2])) if m[1] else hora
            if hora:
                uk = fecha.replace(hour=hora[0], minute=hora[1], tzinfo=ZoneInfo(huso)).astimezone(ZoneInfo("Europe/London"))
                out.append((pd.Timestamp(uk.date()), f"{uk:%H:%M}", m[3], m[4]))
            else:
                out.append((pd.Timestamp(fecha), "", m[3], m[4]))
    return pd.DataFrame(out, columns=["Fecha", "Hora", "Local", "Visitante"])


def parecido(a: str, b: str) -> float:
    """De 0 a 2: cuánto se parece un nombre de equipo de fuera (`a`) a uno nuestro (`b`)."""
    x, y = limpio(a), limpio(b)
    if x == y:
        return 2.
    px, py = x.split(), y.split()
    dentro = bool(py) and all(any(p.startswith(q) or q.startswith(p) for p in px if min(len(p), len(q)) >= 3) for q in py)
    return SequenceMatcher(None, x, y).ratio() + (.8 if dentro else 0)


def emparejar_uno(suyo: str, nuestros: list[str]) -> tuple[str | None, float]:
    s, n = max(((parecido(suyo, b), b) for b in nuestros), default=(0., None))
    return (n, s) if s >= .75 else (None, 0.)


def emparejar(suyos: list[str], nuestros: list[str]) -> dict[str, str]:
    """Empareja los nombres uno a uno. Si alguno no se parece a nada, se queda fuera: mejor no enseñarlo que confundirlo."""
    if not suyos or not nuestros:
        return {}
    s = np.array([[parecido(a, b) for b in nuestros] for a in suyos])
    f, c = linear_sum_assignment(-s)
    return {suyos[i]: nuestros[j] for i, j in zip(f, c) if s[i, j] >= .75}


def adelanto(carpeta: str | Path, hist: pd.DataFrame, prox: pd.DataFrame, ahora: pd.Timestamp, dias=DIAS) -> pd.DataFrame:
    """Partidos de los próximos `dias` que todavía no están en `prox` (los que ya tienen cuotas)."""
    t = datos.temporada_actual(ahora.date())
    hoy, trozos = pd.Timestamp(ahora.date()), []
    cerca = set(zip(prox["Div"], prox["Local"], prox["Visitante"])) if len(prox) else set()
    for div, (ruta, huso) in FUENTES.items():
        f = datos._bajar(f"{RAIZ}/{ruta.format(t=f'{t}-{(t + 1) % 100:02d}')}", Path(carpeta) / "calendario" / f"{div}.txt", 12, señal=b"=")
        if not f:
            continue
        p = leer(f.read_text(encoding="utf-8", errors="replace"), huso)
        este = hist[(hist["Div"] == div) & (hist["Fecha"] >= pd.Timestamp(t, 7, 1))]
        nombres = emparejar(sorted(set(p["Local"]) | set(p["Visitante"])), sorted(set(este["Local"]) | set(este["Visitante"])))
        p = p[(p["Fecha"] >= hoy) & (p["Fecha"] <= hoy + pd.Timedelta(days=dias))].copy()
        falta = {n for n in set(p["Local"]) | set(p["Visitante"]) if n not in nombres}
        if falta:
            log.warning("Sin emparejar en %s: %s", div, ", ".join(sorted(falta)))
        p["Div"], p["Local"], p["Visitante"] = div, p["Local"].map(nombres), p["Visitante"].map(nombres)
        jugados = set(zip(este["Local"], este["Visitante"]))
        p = p[p["Local"].notna() & p["Visitante"].notna()]
        trozos.append(p[[(a, b) not in jugados and (div, a, b) not in cerca for a, b in zip(p["Local"], p["Visitante"])]])
    d = pd.concat(trozos, ignore_index=True) if trozos else pd.DataFrame(columns=["Div", "Fecha", "Local", "Visitante"])
    return datos.sin_empezar(datos.limpiar(d), ahora)
