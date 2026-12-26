"""Quién arbitra en España y en Italia: football-data solo lo dice en Inglaterra y Escocia.

El árbitro cambia mucho las tarjetas (hay quien saca un tercio más que otros) y se sabe antes del partido:
la RFEF publica las designaciones el día anterior y la Lega Serie A, unos días antes. Aquí se leen de sus webs, que lo permiten
en su robots.txt, se guardan en `datos/arbitros.csv` y se juntan con los partidos.
Las temporadas anteriores salen de 11footy (github.com/fm-devlab/11footy-dataset, CC BY-NC 4.0).
"""
from __future__ import annotations

import hashlib
import html
import io
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .calendario import emparejar_uno, limpio
from .datos import temporada_actual

log = logging.getLogger(__name__)
RFEF, LEGA = "https://rfef.es", "https://www.legaseriea.it"
LISTA = "/es/noticias/arbitros/designaciones"
COLUMNAS = ["Div", "Fecha", "Local", "Visitante", "Arbitro"]
_NOTICIA = re.compile(r"/es/noticias/designaciones-estos-son-los-arbitros[a-z0-9-]*")
_ACTA = re.compile(r"(\d\d)-(\d\d)-(\d{4})\s+(\D.+?)\s+\d\d:\d\d\s+Árbitr[oa]:\s*(.+?)\s*4[ºª]")
_DIA_IT = re.compile(r"(Luned|Marted|Mercoled|Gioved|Venerd|Sabato|Domenica)\S*\s+(\d\d?)/(\d\d?)", re.I)
_SEMANA = ["luned", "marted", "mercoled", "gioved", "venerd", "sabato", "domenica"]


def _pide(url: str) -> bytes | None:
    try:
        r = requests.get(url, timeout=30, headers={"User-Agent": "pronosticador/1.0"})
        r.raise_for_status()
        time.sleep(.3)                                 # sin prisas: son webs ajenas
        return r.content
    except requests.RequestException as e:
        log.warning("Sin designaciones de %s: %s", url, e)
        return None


# ------------------------------------------------------------------ leer
def leer_rfef(texto: str) -> list[tuple[pd.Timestamp, str, str]]:
    """(fecha, los dos equipos seguidos, árbitro) de cada partido del acta de designaciones."""
    t = re.sub(r"\s+", " ", texto)
    return [(pd.Timestamp(int(a), int(m), int(d)), eq, arb) for d, m, a, eq, arb in _ACTA.findall(t)]


def lineas(pagina: str) -> list[str]:
    t = re.sub(r"(?is)<(script|style).*?</\1>", " ", pagina)
    t = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?i)<br\s*/?>|</(p|div|li|h\d|tr)>", "\n", t)))
    return [q for q in (re.sub(r"\s+", " ", x).strip() for x in t.splitlines()) if q]


def leer_lega(pagina: str, hoy: pd.Timestamp) -> list[tuple[pd.Timestamp, str, str]]:
    """Cada partido es «LOCAL – VISITANTE día dd/mm h. hh.mm» y en la línea siguiente va el árbitro."""
    q, out = lineas(pagina), []
    for i, x in enumerate(q[:-1]):
        m = _DIA_IT.search(x)
        if not m:
            continue
        eq = x[:m.start()].strip(" (") or (q[i - 1] if i else "")
        if not re.search(r"\s[–-]\s", eq) or len(eq) > 60:
            continue
        # el año no viene: lo dice el día de la semana, y así una página de otra temporada no se cuela
        f = [pd.Timestamp(hoy.year + a, int(m[3]), int(m[2])) for a in (-1, 0, 1)]
        f = [z for z in f if z.dayofweek == _SEMANA.index(m[1].lower()) and abs((z - hoy).days) <= 30]
        if not f:
            continue
        arb = re.split(r"[(,]", q[i + 1])[0].strip()
        if arb and arb == arb.upper() and " – " not in arb:
            out.append((f[0], eq, arb))
    return out


def equipos(texto: str, nuestros: list[str]) -> tuple[str, str] | None:
    """Los dos equipos vienen seguidos («RC Celta de Vigo Club Atlético de Madrid»): se corta por donde mejor encajan."""
    p, mejor = [x for x in texto.split() if x not in "–-"], (0., None)
    for k in range(1, len(p)):
        (a, sa), (b, sb) = (emparejar_uno(" ".join(t), nuestros) for t in (p[:k], p[k:]))
        if a and b and a != b and sa + sb > mejor[0]:
            mejor = (sa + sb, (a, b))
    return mejor[1]


def identificar(nombre: str, conocidos: dict[str, int]) -> str:
    """La RFEF escribe «Adrián Cordero» y la Lega «LA PENNA»: busca a quién corresponde entre los que ya conocemos.

    `conocidos` dice cuántos partidos ha pitado cada uno. Si encajan varios y ninguno destaca, se queda sin nombre: mejor eso que confundirlo."""
    b = limpio(nombre).split()
    if not b:
        return ""

    def encaja(c):
        t = limpio(c).split()
        if t == b:
            return 3
        if t[:len(b)] == b or t[-len(b):] == b:
            return 2
        resto = iter(t)
        return 1 if len(b) > 1 and t[0] == b[0] and all(x in resto for x in b) else 0
    n = [encaja(c) for c in conocidos]
    if not n or not max(n):
        return " ".join(nombre.split()).title()
    veces, quien = max((conocidos[c], c) for c, v in zip(conocidos, n) if v == max(n))
    return quien if veces >= .8 * sum(conocidos[c] for c, v in zip(conocidos, n) if v == max(n)) else ""


# -------------------------------------------------------------- descargar
def _de_rfef(lista: str) -> list[tuple[str, list]]:
    from pypdf import PdfReader
    out = []
    for ruta in dict.fromkeys(_NOTICIA.findall(lista)):
        t = _pide(RFEF + ruta)
        t = t.decode("utf-8", "replace") if t else ""
        titulo = " ".join(re.findall(r"(?is)<title>(.*?)</title>", t))
        div = "SP1" if "Primera División" in html.unescape(titulo) else "SP2" if "Segunda División" in html.unescape(titulo) else None
        pdf = re.search(r'href="([^"]+\.pdf[^"]*)"', t)
        if not div or not pdf:
            continue
        doc = _pide(html.unescape(pdf[1]) if pdf[1].startswith("http") else RFEF + html.unescape(pdf[1]))
        try:
            texto = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(doc)).pages) if doc else ""
        except Exception as e:                         # un PDF raro no puede dejar la página sin publicar
            log.warning("No se puede leer %s: %s", pdf[1], e)
            continue
        actas = leer_rfef(texto)
        if not actas:
            log.warning("Acta sin partidos en %s: %s", pdf[1], texto[:600].replace("\n", " / "))
        out.append((div, actas))
    return out


def _de_lega(hoy: pd.Timestamp) -> list[tuple[str, list]]:
    """El mapa de la web solo trae las noticias de los últimos días: como se mira a diario, no se escapa ninguna."""
    mapa = (_pide(LEGA + "/sitemap-article.xml") or b"").decode("utf-8", "replace")
    out = []
    for u in re.findall(r"<loc>\s*([^<\s]*/serie-a/news/[^<\s]*designazion[^<\s]*)", mapa)[:3]:
        p = _pide(html.unescape(u))
        out.append(("I1", leer_lega(p.decode("utf-8", "replace"), hoy) if p else []))
    return out


def huella(lista: str) -> str:
    """Cambia cuando la RFEF publica designaciones nuevas. El workflow calcula lo mismo cada hora."""
    t = sorted(set(_NOTICIA.findall(lista)))
    return hashlib.md5("".join(x + "\n" for x in t).encode()).hexdigest() if t else ""


def de_noticias(tabla: pd.DataFrame, nn: dict, prox: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """Suma a la tabla los árbitros leídos en las previas. En Inglaterra y Escocia el histórico escribe «A Taylor»."""
    nuevas = []
    for x in prox[["Div", "Fecha", "Local", "Visitante"]].itertuples(index=False):
        a = (nn.get((f"{x.Fecha:%Y-%m-%d}", f"{x.Local} - {x.Visitante}")) or {}).get("a")
        if not isinstance(a, str) or not a.strip():
            continue
        h = hist[(hist["Div"].str[:1 if x.Div[0] == "E" else 2] == x.Div[:1 if x.Div[0] == "E" else 2]) & (hist["Fecha"] >= x.Fecha - pd.Timedelta(days=900)) & (hist["Arbitro"] != "")]
        t = a.split()
        quien = identificar(f"{t[0][0]} {t[-1]}" if x.Div[0] == "E" or x.Div[:2] == "SC" else a, h["Arbitro"].value_counts().to_dict())
        if quien:
            nuevas.append((*x, quien))
    return pd.concat([tabla, pd.DataFrame(nuevas, columns=COLUMNAS)], ignore_index=True) if nuevas else tabla


def leer(ruta: Path) -> pd.DataFrame:
    d = pd.read_csv(ruta, parse_dates=["Fecha"]) if ruta.exists() else pd.DataFrame(columns=COLUMNAS)
    return d.reindex(columns=COLUMNAS).astype({"Fecha": "datetime64[us]"})


def actualizar(ruta: Path, hist: pd.DataFrame, hoy: pd.Timestamp, paginas=1) -> tuple[pd.DataFrame, str]:
    """Añade a la tabla las designaciones recién publicadas. Devuelve también la huella de lo que hay en la web de la RFEF.

    Con `paginas` se rellena hacia atrás: cada una trae las de unos cuatro días."""
    tabla, nuevas = leer(ruta), []
    listas = [(_pide(f"{RFEF}{LISTA}?page={n}" if n else RFEF + LISTA) or b"").decode("utf-8", "replace") for n in range(paginas)]
    este = hist[hist["Fecha"] >= pd.Timestamp(temporada_actual(hoy.date()), 7, 1)]
    for div, actas in _de_rfef("\n".join(listas)) + _de_lega(hoy):
        q = este[este["Div"] == div]
        nuestros = sorted(set(q["Local"]) | set(q["Visitante"]))
        pais = tabla[tabla["Div"].str[0] == div[0]]
        rec = pais[pais["Fecha"] >= hoy - pd.Timedelta(days=900)]
        conocidos, suyos = (d["Arbitro"].value_counts().to_dict() for d in (rec, rec[rec["Div"] == div]))
        for f, eq, arb in actas:
            quien = identificar(arb, suyos)          # hay tocayos en Primera y en Segunda: primero, los de esa división
            par, quien = equipos(eq, nuestros), quien if not quien or quien in suyos else identificar(arb, conocidos)
            if not par or not quien or f < pd.Timestamp(temporada_actual(hoy.date()), 7, 1):
                log.warning("Designación sin emparejar en %s: %s, %s", div, eq, arb)
                continue
            nuevas.append((div, f, *par, quien))
    if nuevas:
        n = pd.DataFrame(nuevas, columns=COLUMNAS)
        tabla = pd.concat([tabla, n], ignore_index=True)
        tabla["_t"] = _temporada(tabla["Fecha"])
        tabla = tabla.drop_duplicates(["Div", "_t", "Local", "Visitante"], keep="last").drop(columns="_t").sort_values(["Fecha", "Div", "Local"], kind="stable")
        ruta.parent.mkdir(parents=True, exist_ok=True)
        tabla.to_csv(ruta, index=False, date_format="%Y-%m-%d")
    print(f"Designaciones leídas: {len(nuevas)}", flush=True)
    return tabla, huella(listas[0])


# ----------------------------------------------------------------- juntar
def _temporada(f: pd.Series) -> pd.Series:
    return f.dt.year.where(f.dt.month >= 7, f.dt.year - 1)


def poner(df: pd.DataFrame, tabla: pd.DataFrame) -> pd.DataFrame:
    """Rellena el árbitro donde la fuente principal no lo trae. En una liga, cada local recibe a cada rival una vez por temporada."""
    if df.empty or tabla.empty:
        return df
    k = lambda d: pd.MultiIndex.from_arrays([d["Div"], _temporada(d["Fecha"]), d["Local"], d["Visitante"]])
    t = pd.Series(tabla["Arbitro"].to_numpy(), index=k(tabla))
    t = t[~t.index.duplicated(keep="last")]
    v = t.reindex(k(df)).to_numpy(object)
    return df.assign(Arbitro=np.where((df["Arbitro"].to_numpy(object) == "") & pd.notna(v), v, df["Arbitro"]))
