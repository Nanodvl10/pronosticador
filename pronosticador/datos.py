"""Carga y normaliza partidos. Dos fuentes con el mismo formato de salida:

* football-data.co.uk (diaria, para uso real)
* Club-Football-Match-Data (histórico público en GitHub, para el backtest)
"""
from __future__ import annotations

import io
import logging
import time
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from .ligas import ALIAS, EXTRA, LIGAS, PRINCIPALES

log = logging.getLogger(__name__)
BASE = "https://football-data.co.uk"  # sin www: la otra solo redirige aquí

STATS = ["GH", "GA", "H1H", "H1A", "SH", "SA", "TH", "TA", "CH", "CA", "FH", "FA", "YH", "YA", "RH", "RA"]
CUOTAS = ["O1", "OX", "O2", "M1", "MX", "M2", "O25", "U25", "MO25", "MU25", "AHL", "AHH", "AHA", "MAHH", "MAHA",
          # medias de todas las casas: lo que piensa el mercado en conjunto
          "P1", "PX", "P2", "PO25", "PU25", "PAHH", "PAHA",
          "N1", "NX", "N2",        # la referencia más fina: el mercado de intercambio (antes de 2024, Pinnacle)
          "Z1", "ZX", "Z2",        # su último precio antes del partido: solo sirve para juzgar después, nunca para predecir
          "W1", "WX", "W2"]        # Bwin: con Bet365 (O*), las dos que se enseñan siempre
# Qué casa da la mejor cuota de cada opción. Solo se rellena en los próximos partidos.
MEJOR_CASA = {"C1": "H", "CX": "D", "C2": "A", "CO25": ">2.5", "CU25": "<2.5"}
CASAS = {"B365": "Bet365", "BW": "Bwin", "BFD": "Betfred", "BV": "BetVictor", "PP": "Paddy Power", "SKB": "Sky Bet",
         "LB": "Ladbrokes", "CL": "Coral", "WH": "William Hill", "PS": "Pinnacle", "P": "Pinnacle", "VC": "BetVictor", "1XB": "1xBet", "BFE": "Betfair Exchange"}
COLUMNAS = ["Div", "Fecha", "Hora", "Local", "Visitante", "Arbitro"] + STATS + CUOTAS + list(MEJOR_CASA)

_STATS_FD = dict(zip(["FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST", "HC", "AC",
                      "HF", "AF", "HY", "AY", "HR", "AR"], STATS))
# Primera columna disponible gana (los nombres cambiaron en 2019/20)
_CUOTAS_FD = {
    "O1": ["B365H", "AvgH", "BbAvH"], "OX": ["B365D", "AvgD", "BbAvD"], "O2": ["B365A", "AvgA", "BbAvA"],
    "M1": ["MaxH", "BbMxH"], "MX": ["MaxD", "BbMxD"], "M2": ["MaxA", "BbMxA"],
    "O25": ["B365>2.5", "Avg>2.5", "BbAv>2.5"], "U25": ["B365<2.5", "Avg<2.5", "BbAv<2.5"],
    "MO25": ["Max>2.5", "BbMx>2.5"], "MU25": ["Max<2.5", "BbMx<2.5"],
    "AHL": ["AHh", "BbAHh"], "AHH": ["B365AHH", "AvgAHH", "BbAvAHH"], "AHA": ["B365AHA", "AvgAHA", "BbAvAHA"],
    "MAHH": ["MaxAHH", "BbMxAHH"], "MAHA": ["MaxAHA", "BbMxAHA"],
    "P1": ["AvgH", "BbAvH"], "PX": ["AvgD", "BbAvD"], "P2": ["AvgA", "BbAvA"],
    "PO25": ["Avg>2.5", "BbAv>2.5"], "PU25": ["Avg<2.5", "BbAv<2.5"], "PAHH": ["AvgAHH", "BbAvAHH"], "PAHA": ["AvgAHA", "BbAvAHA"],
    "N1": ["BFEH", "PSH"], "NX": ["BFED", "PSD"], "N2": ["BFEA", "PSA"],
    "Z1": ["BFECH", "PSCH", "AvgCH"], "ZX": ["BFECD", "PSCD", "AvgCD"], "Z2": ["BFECA", "PSCA", "AvgCA"],
    "W1": ["BWH"], "WX": ["BWD"], "W2": ["BWA"],
}
_CUOTAS_EXTRA = {  # las ligas extra solo publican cuotas de cierre
    "O1": ["B365CH", "AvgCH", "AvgH"], "OX": ["B365CD", "AvgCD", "AvgD"], "O2": ["B365CA", "AvgCA", "AvgA"],
    "M1": ["MaxCH", "MaxH"], "MX": ["MaxCD", "MaxD"], "M2": ["MaxCA", "MaxA"],
    "P1": ["AvgCH", "AvgH"], "PX": ["AvgCD", "AvgD"], "P2": ["AvgCA", "AvgA"],
}


def _primera(df: pd.DataFrame, nombres: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for n in nombres:
        if n in df:
            out = out.fillna(pd.to_numeric(df[n], errors="coerce"))
    return out


def _mejor_casa(raw: pd.DataFrame, sufijo: str) -> pd.Series:
    """Nombre de la casa cuya cuota coincide con la máxima publicada ("" si no es ninguna conocida)."""
    tope = _primera(raw, ["Max" + sufijo])
    out = pd.Series("", index=raw.index, dtype=object)
    for pre, nombre in CASAS.items():
        if pre + sufijo in raw:
            igual = (pd.to_numeric(raw[pre + sufijo], errors="coerce") - tope).abs() < .005
            out = out.mask(igual & (out == ""), nombre)
    return out


def nombre_arbitro(v) -> str:
    """La fuente escribe "M Dean", "Mike Dean" o "Mr M. Dean": se queda en "M DEAN"."""
    if not isinstance(v, str):
        return ""
    t = [x for x in v.replace(".", " ").replace(",", " ").upper().split() if x not in ("MR", "REF")]
    return f"{t[0][0]} {t[-1]}" if len(t) > 1 else ""


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Quita imposibles y duplicados; nunca inventa valores (lo que falta queda en NaN)."""
    df = df.reindex(columns=COLUMNAS).copy()
    df = df.dropna(subset=["Div", "Fecha", "Local", "Visitante"])
    df["Div"] = df["Div"].astype(str).str.strip().replace(ALIAS)
    df = df[df["Div"].isin(LIGAS)]
    for c in ("Local", "Visitante"):
        df[c] = df[c].astype(str).str.strip()
    for c in STATS + CUOTAS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    topes = {"G": 15, "H1": 10, "S": 60, "T": 35, "C": 30, "F": 50, "Y": 12, "R": 5}
    for c in STATS:
        df.loc[(df[c] < 0) | (df[c] > topes[c[:-1]]), c] = np.nan
    for c in CUOTAS:
        if c != "AHL":
            df.loc[(df[c] <= 1.0) | (df[c] > 500), c] = np.nan
    # Más tiros a puerta que tiros totales = fila mal volcada
    for lado in "HA":
        malo = df["T" + lado] > df["S" + lado]
        df.loc[malo, ["T" + lado, "S" + lado]] = np.nan
    # Un 1X2 cuyo margen es absurdo es una errata de la fuente
    for cs, tope in ((["O1", "OX", "O2"], 1.30), (["N1", "NX", "N2"], 1.10), (["Z1", "ZX", "Z2"], 1.20), (["P1", "PX", "P2"], 1.30), (["O25", "U25"], 1.25), (["PO25", "PU25"], 1.25), (["PAHH", "PAHA"], 1.20)):
        df.loc[~(1 / df[cs]).sum(axis=1, skipna=False).between(0.98, tope), cs] = np.nan
    df["Arbitro"] = df["Arbitro"].map(nombre_arbitro)
    for c in MEJOR_CASA:
        df[c] = df[c].fillna("").astype(str)
    df["Hora"] = df["Hora"].fillna("").astype(str).str.slice(0, 5)
    df = df.drop_duplicates(["Div", "Fecha", "Local", "Visitante"], keep="last")
    return df.sort_values(["Fecha", "Div", "Local"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------- histórico
def cargar_historico(ruta: str | Path) -> pd.DataFrame:
    d = pd.read_csv(ruta, low_memory=False)
    ren = {"Division": "Div", "MatchDate": "Fecha", "MatchTime": "Hora", "HomeTeam": "Local", "AwayTeam": "Visitante",
           "FTHome": "GH", "FTAway": "GA", "HTHome": "H1H", "HTAway": "H1A", "HomeShots": "SH", "AwayShots": "SA",
           "HomeTarget": "TH", "AwayTarget": "TA", "HomeCorners": "CH", "AwayCorners": "CA", "HomeFouls": "FH",
           "AwayFouls": "FA", "HomeYellow": "YH", "AwayYellow": "YA", "HomeRed": "RH", "AwayRed": "RA",
           "OddHome": "O1", "OddDraw": "OX", "OddAway": "O2", "MaxHome": "M1", "MaxDraw": "MX", "MaxAway": "M2",
           "Over25": "O25", "Under25": "U25", "MaxOver25": "MO25", "MaxUnder25": "MU25",
           "HandiSize": "AHL", "HandiHome": "AHH", "HandiAway": "AHA"}
    d = d.rename(columns=ren)
    d["Fecha"] = pd.to_datetime(d["Fecha"], errors="coerce")
    return limpiar(d)


# --------------------------------------------------------- football-data.co.uk
def normalizar_fd(raw: pd.DataFrame, div: str | None = None, casas=False) -> pd.DataFrame:
    """Convierte un CSV de football-data.co.uk (principal, extra o próximos) al formato común."""
    raw = raw.rename(columns=lambda c: str(c).replace("\ufeff", "").replace("ï»¿", "").strip())
    raw = raw.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG"})
    extra = div in EXTRA
    out = pd.DataFrame(index=raw.index)
    out["Div"] = div if div else raw["Div"]
    out["Fecha"] = pd.to_datetime(raw["Date"], dayfirst=True, format="mixed", errors="coerce")
    out["Hora"] = raw["Time"] if "Time" in raw else ""
    out["Local"], out["Visitante"] = raw.get("HomeTeam"), raw.get("AwayTeam")
    out["Arbitro"] = raw["Referee"] if "Referee" in raw else ""
    for a, b in _STATS_FD.items():
        out[b] = pd.to_numeric(raw[a], errors="coerce") if a in raw else np.nan
    for k in CUOTAS:
        fuentes = _CUOTAS_EXTRA.get(k, []) if extra else _CUOTAS_FD[k]
        out[k] = _primera(raw, fuentes)
    for k, suf in MEJOR_CASA.items():
        out[k] = _mejor_casa(raw, suf) if casas else ""
    return limpiar(out)


def _leer_csv(contenido: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(contenido), encoding=enc, on_bad_lines="skip", low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV ilegible")


def _bajar(url: str, destino: Path, caduca_h: float | None, intentos: int = 3, señal: bytes = b"Date") -> Path | None:
    """Descarga con caché en disco. Si la web falla y hay copia previa, usa la copia y avisa.
    Al lado deja apuntado cuándo lo publicó la fuente."""
    if destino.exists() and (caduca_h is None or time.time() - destino.stat().st_mtime < caduca_h * 3600):
        return destino
    for i in range(intentos):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "pronosticador/1.0"})
            if r.status_code == 404:
                return None
            r.raise_for_status()
            if señal not in r.content[:400]:
                raise ValueError("respuesta que no es un CSV de partidos")
            destino.parent.mkdir(parents=True, exist_ok=True)
            tmp = destino.with_suffix(".tmp")
            tmp.write_bytes(r.content)
            tmp.replace(destino)
            destino.with_suffix(".fecha").write_text(r.headers.get("Last-Modified", ""), encoding="utf-8")
            time.sleep(.15)  # sin prisas: es una web gratuita
            return destino
        except (requests.RequestException, ValueError) as e:
            log.warning("Fallo %s/%s en %s: %s", i + 1, intentos, url, e)
            time.sleep(2 ** i)
    if destino.exists():
        log.warning("Uso la copia guardada de %s", destino.name)
        return destino
    return None


def temporada_actual(hoy: date | None = None) -> int:
    hoy = hoy or date.today()
    return hoy.year if hoy.month >= 7 else hoy.year - 1


def _caduca_cerrada(f: Path, t: int) -> float | None:
    """Una temporada cerrada no cambia, salvo que la copia sea de antes de acabar: entonces se baja otra vez."""
    fin = datetime(t + 1, 7, 15).timestamp()
    return 24 if f.exists() and f.stat().st_mtime < fin <= time.time() else None


def descargar(carpeta: str | Path, desde: int = 2012) -> pd.DataFrame:
    """Baja (o refresca) todas las ligas. Las temporadas cerradas se bajan una sola vez."""
    carpeta, actual, trozos = Path(carpeta), temporada_actual(), []
    for t in range(desde, actual + 1):
        cod = f"{t % 100:02d}{(t + 1) % 100:02d}"
        for div in PRINCIPALES:
            f = _bajar(f"{BASE}/mmz4281/{cod}/{div}.csv", carpeta / cod / f"{div}.csv", .4 if t == actual else _caduca_cerrada(carpeta / cod / f"{div}.csv", t))
            if f:
                trozos.append(normalizar_fd(_leer_csv(f.read_bytes()), div))
    for div in EXTRA:
        f = _bajar(f"{BASE}/new/{div}.csv", carpeta / "extra" / f"{div}.csv", 6)
        if f:
            trozos.append(normalizar_fd(_leer_csv(f.read_bytes()), div))
    if not trozos:
        raise RuntimeError("No se ha podido descargar ninguna liga de football-data.co.uk")
    d = pd.concat(trozos, ignore_index=True)
    # una fecha mal escrita en el futuro desordenaría todas las valoraciones
    return limpiar(d[d["GH"].notna() & d["GA"].notna() & (d["Fecha"] <= pd.Timestamp(date.today()) + pd.Timedelta(days=1))])


def _publicado(f: Path) -> str:
    f = f.with_suffix(".fecha")
    return f.read_text(encoding="utf-8").strip() if f.exists() else ""


def fuente(carpeta: str | Path) -> str:
    """Cuándo publicó la fuente los partidos y los resultados. Si no cambia, no hay nada nuevo (lo mira el workflow cada hora)."""
    t = temporada_actual()
    return "|".join(_publicado(Path(carpeta) / x) for x in ("fixtures.csv", "fixtures_extra.csv", f"{t % 100:02d}{(t + 1) % 100:02d}/E0.csv"))


def fecha_cuotas(carpeta: str | Path) -> str | None:
    """Hora española a la que se publicaron las cuotas de las ligas grandes."""
    try:
        return f"{parsedate_to_datetime(_publicado(Path(carpeta) / 'fixtures.csv')).astimezone(ZoneInfo('Europe/Madrid')):%Y-%m-%d %H:%M}"
    except (TypeError, ValueError):
        return None


def proximos(carpeta: str | Path) -> pd.DataFrame:
    """Partidos próximos con sus cuotas."""
    carpeta, trozos = Path(carpeta), []
    f = _bajar(f"{BASE}/fixtures.csv", carpeta / "fixtures.csv", .4)
    if f:
        trozos.append(normalizar_fd(_leer_csv(f.read_bytes()), casas=True))
    f = _bajar(f"{BASE}/new_league_fixtures.csv", carpeta / "fixtures_extra.csv", .4)
    if f:
        raw = _leer_csv(f.read_bytes())
        raw = raw.rename(columns=lambda c: str(c).replace("\ufeff", "").strip())
        paises = {"Argentina": "ARG", "Austria": "AUT", "Brazil": "BRA", "China": "CHN", "Denmark": "DNK",
                  "Finland": "FIN", "Ireland": "IRL", "Japan": "JPN", "Mexico": "MEX", "Norway": "NOR",
                  "Poland": "POL", "Romania": "ROU", "Russia": "RUS", "Sweden": "SWE", "Switzerland": "SWZ", "USA": "USA"}
        if "Country" in raw:
            for p, g in raw.groupby(raw["Country"].astype(str).str.strip()):
                if p in paises:
                    trozos.append(normalizar_fd(g.reset_index(drop=True), paises[p], casas=True))
    if not trozos:
        log.warning("No se han podido descargar los próximos partidos")
        return limpiar(pd.DataFrame(columns=COLUMNAS))
    d = limpiar(pd.concat(trozos, ignore_index=True))
    d[STATS] = np.nan
    return d


def sin_empezar(prox: pd.DataFrame, ahora: pd.Timestamp) -> pd.DataFrame:
    """Solo partidos que aún no han empezado. La fuente da la hora del Reino Unido; `ahora` lleva zona horaria."""
    if prox.empty:
        return prox
    hora = pd.to_timedelta(prox["Hora"].where(prox["Hora"].str.match(r"^\d\d:\d\d$"), "23:59") + ":00")
    return prox[(prox["Fecha"] + hora).dt.tz_localize("Europe/London", ambiguous=True, nonexistent="shift_forward") > ahora].reset_index(drop=True)
