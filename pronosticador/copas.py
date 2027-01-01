"""Copas, competiciones europeas y ligas de las que no hay histórico.

Sin liga común no se puede valorar a un equipo contra otro, así que aquí no opina el modelo: la probabilidad es la que dan las
demás casas (sin su margen), pasada por la misma calibración, y solo hay resultado y goles. Todo es a 90 minutos, como en Bet365.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import calendario, casas, datos
from .cuotas import goles_implicitos, sin_margen
from .ligas import nivel, pais
from .modelo import OBJETIVOS
from .mercados import Motor
from .oferta import PARTE
from .ranking import candidatas, contexto

log = logging.getLogger(__name__)
CARPETA = {"UCL": "UEFA_1_champions-league", "UEL": "UEFA_1_europa-league", "UEC": "UEFA_1_conference-league", "CDR": "ESP_CUP_copa-del-rey",
           "FAC": "ENG_CUP_fa-cup", "EFL": "ENG_CUP_efl-cup", "CIT": "ITA_CUP_coppa-italia", "SCI": "ITA_CUP_supercoppa", "DFB": "GER_CUP_dfb-pokal", "CDF": "FRA_CUP_coupe-de-france",
           "KNV": "NED_CUP_knvb-beker", "TAC": "POR_CUP_taca-de-portugal", "SFA": "SCO_CUP_scottish-cup", "SLC": "SCO_CUP_league-cup"}
# Ligas sin histórico (`ligas.OTRAS`): se tratan igual, pero sin prórroga y sin contar como copa al mirar quién puede rotar
OTRAS = {"N2": "NED_2_eerste-divisie", "P2": "POR_2_liga-portugal-2", "D3": "GER_3_3-liga", "I3": "ITA_3_serie-c-group-a", "B2": "BEL_2_challenger-pro-league", "T2": "TUR_2_1-lig", "G2": "GRE_2_super-league-2",
         "CZE": "CZE_1_chance-liga", "CRO": "CRO_1_hnl", "SVK": "SVK_1_nike-liga", "SVN": "SVN_1_prva-liga", "UKR": "UKR_1_premier-league", "CYP": "CYP_1_first-division", "WAL": "WAL_1_cymru-premier",
         "MAR": "MAR_1_botola-pro", "EGY": "EGY_1_premier-league", "ALG": "ALG_1_ligue-1", "UAE": "UAE_1_uae-league", "THA": "THA_1_thai-league-1", "HKG": "HKG_1_premier-league",
         "COL": "COL_1_primera-a", "PER": "PER_1_liga-1", "BOL": "BOL_1_division-profesional", "CRC": "CRC_1_primera-division", "AR2": "ARG_2_primera-nacional", "BR2": "BRA_2_serie-b"}
TODAS = {**CARPETA, **OTRAS}
# Empate a los 90, directamente a penaltis; menos en las últimas rondas, que se juegan de febrero a mayo. En Europa, la fase de liga acaba en enero
SIN_PRORROGA = {"EFL", "CIT", "CDF", "UCL", "UEL", "UEC"}
ARTICULO = {"UCL": "la Champions", "UEL": "la Europa League", "UEC": "la Conference", "EFL": "la Copa de la Liga", "FAC": "la FA Cup", "SCI": "la Supercopa", "SLC": "la Copa de la Liga"}
# Los que la copa escribe de otra manera que su liga
CLUB = {"atleti": "Ath Madrid", "atletico madrid": "Ath Madrid", "atl madrid": "Ath Madrid", "b dortmund": "Dortmund", "leipzig": "RB Leipzig", "paris": "Paris SG", "union sg": "St. Gilloise", "rb salzburg": "Salzburg",
        "f c kobenhavn": "FC Copenhagen", "mjallby aif": "Mjallby", "kups kuopio": "KuPS", "n e c": "Nijmegen", "nec nijmegen": "Nijmegen", "ajax amsterdam": "Ajax", "feyenoord rotterdam": "Feyenoord", "g a eagles": "Go Ahead Eagles",
        "celta vigo": "Celta", "espanyol": "Espanol", "dep a coruna": "La Coruna", "racing santander": "Santander", "racing": "Santander", "arminia bielefeld": "Bielefeld", "hertha berlin": "Hertha", "tsv eintracht braunschweig": "Braunschweig",
        "cologne": "FC Koln", "vitoria guimaraes": "Guimaraes", "brighton hove albion": "Brighton", "coventry city": "Coventry", "hull city": "Hull", "ipswich town": "Ipswich", "leeds united": "Leeds", "newcastle united": "Newcastle",
        "tottenham hotspur": "Tottenham", "dundee utd": "Dundee United", "elgin city": "Elgin", "forfar athletic": "Forfar", "inverness caledonian thistle": "Inverness C", "inverness": "Inverness C", "queen of south": "Queen of Sth"}
LEJOS = {"ARG", "BRA", "MEX", "USA", "JPN", "CHN"}


def _leer(carpeta, div: str, cual: str, señal: bytes, de=TODAS) -> pd.DataFrame:
    f = casas._bajar(carpeta, div, cual, señal, de)
    return pd.read_csv(f, low_memory=False) if f else pd.DataFrame()


def _nuestros(carpeta, div: str, hist: pd.DataFrame) -> dict[str, str]:
    """Cómo llama la fuente a los equipos de nuestras ligas -> cómo los llamamos nosotros, para que salgan su camiseta y su racha.

    Se saca de los resultados de cada liga, donde no hay confusión posible. En la copa solo valen los nombres exactos: hay un Viktoria Köln y un HEBC Hamburg."""
    h, out = hist[hist["Fecha"] >= hist["Fecha"].max() - pd.Timedelta(days=200)], {}
    for d, g in h.groupby("Div"):
        if d in LEJOS or not (nivel(d) == 0 if pais(div) == "EUR" else pais(d) == pais(div)):
            continue
        ours = sorted(set(g["Local"]) | set(g["Visitante"]))
        out |= {calendario.limpio(n): n for n in ours}
        r = _leer(carpeta, d, "results", b"ft_home", casas.CARPETA) if d in casas.CARPETA else pd.DataFrame()
        if len(r):
            out |= {calendario.limpio(k): n for k, n in calendario.emparejar(sorted(set(r["home"].dropna()) | set(r["away"].dropna())), ours).items()}
    ours = set(out.values())
    return out | {k: v for k, v in CLUB.items() if v in ours}


def _carteles(ids: pd.Series, j: pd.DataFrame) -> dict[str, str]:
    """El nombre abreviado que traen las cuotas -> el del calendario de la competición: se busca entre los partidos de ese mismo día."""
    m = ids.drop_duplicates().str.extract(casas._ID).dropna()
    m["d"], out = pd.to_datetime(m[0].str[:8]), {}
    for d, g in m.groupby("d"):
        c = j[(j["d"] - d).abs() <= pd.Timedelta(days=1)]
        suyos = [(a.replace("-", " "), b.replace("-", " ")) for a, b in zip(g[1], g[2])]
        if len(c):
            s = np.array([[calendario.parecido(a, h) + calendario.parecido(b, v) for h, v in zip(c["home"], c["away"])] for a, b in suyos])
            for i, k in zip(*linear_sum_assignment(-s)):
                if s[i, k] >= 1.2:
                    out |= dict(zip(suyos[i], (c["home"].iloc[k], c["away"].iloc[k])))
        for n in (n for par in suyos for n in par):
            out.setdefault(n, n.title())
    return out


def agenda(carpeta: str | Path, hist: pd.DataFrame, ahora: pd.Timestamp, dias=12) -> dict[tuple[str, str], list]:
    """{(país, equipo): [(fecha, competición)]} de lo que juega cada uno fuera de su liga, para saber quién puede rotar."""
    out, hoy = {}, ahora.tz_localize(None).normalize()
    for div in CARPETA:
        try:
            j = pd.concat([_leer(carpeta, div, c, b"home") for c in ("fixtures", "results")]).reindex(columns=["date", "home", "away"]).dropna()
            j = j[(pd.to_datetime(j["date"]) - hoy).abs() <= pd.Timedelta(days=dias)].drop_duplicates()
            if j.empty:
                continue
            dic, de = _nuestros(carpeta, div, hist), hist[hist["Fecha"] >= hist["Fecha"].max() - pd.Timedelta(days=200)]
            donde = {} if pais(div) != "EUR" else {e: pais(d) for c in ("Local", "Visitante") for e, d in zip(de[c], de["Div"]) if nivel(d) == 0}
            for u in j.itertuples():
                for e in (u.home, u.away):
                    if e := dic.get(calendario.limpio(e)):
                        out.setdefault((donde.get(e, pais(div)), e), []).append((pd.Timestamp(u.date), ARTICULO.get(div, "la copa")))
        except Exception as e:
            log.warning("Agenda de %s sin leer: %s", div, e)
    return out


def cuotas(carpeta: str | Path, hist: pd.DataFrame, ahora: pd.Timestamp) -> pd.DataFrame:
    """Igual que `casas.cuotas`, pero de las copas y las ligas sin histórico."""
    trozos = []
    for div in TODAS:
        try:
            d = _leer(carpeta, div, "odds_markets", b"match_id")
            if d.empty:
                continue
            j = pd.concat([_leer(carpeta, div, c, b"home") for c in ("fixtures", "results")]).reindex(columns=["date", "home", "away"]).dropna()
            dic = _nuestros(carpeta, div, hist)
            nom = {k: dic.get(calendario.limpio(v), v) for k, v in _carteles(d["match_id"], j.assign(d=pd.to_datetime(j["date"]))).items()}
            t = casas.leer(d.assign(selection=d["selection"].astype(str)), div, nombres=nom)
            if len(t):
                trozos.append(t[(t["hora"] > ahora) & (t["hora"] < ahora.normalize() + pd.Timedelta(days=casas.DIAS + 1))])
        except Exception as e:                  # lo mismo que con las ligas: si falla, los pronósticos salen sin ellas
            log.warning("Cuotas de %s sin leer: %s", div, e)
    trozos = [t for t in trozos if len(t)]
    return pd.concat(trozos, ignore_index=True) if trozos else pd.DataFrame(columns=[*casas.APUESTA, "hora", "b365", "justa", "media", "asia"])


def predecir(t: pd.DataFrame, hist: pd.DataFrame, motor: Motor) -> tuple[pd.DataFrame, dict]:
    """Candidatas y contexto con lo que dicen las casas. Los goles esperados son los que cuadran con sus cuotas."""
    x = casas.partidos(t, hist.iloc[:0], OTRAS)
    x = x[x[["PO25", "PU25"]].notna().all(axis=1)].reset_index(drop=True)
    if x.empty:
        return pd.DataFrame(), {}
    p = sin_margen(x["N1"], x["NX"], x["N2"])
    q = sin_margen(x["PO25"], x["PU25"])[:, 0]
    x["mp1"], x["mpX"], x["mp2"], x["mp25"] = *p.T, q
    x["mGh"], x["mGa"] = goles_implicitos(p[:, 0], p[:, 2], q, np.full(len(x), 2.65))
    x["exp_h"], x["exp_a"], x["arb"], x["arb_n"] = 99, 99, 0., 0
    l = pd.DataFrame(1., index=x.index, columns=[f"L{s}{y}" for s in OBJETIVOS for y in "ha"])       # lo que no son goles no se enseña
    for y in "ha":
        l[f"LG{y}"], l[f"LH1{y}"] = x[f"mG{y}"], x[f"mG{y}"] * PARTE[0]
    return candidatas(x, l, motor, hist), contexto(x, l, motor, hist)


def _a_los_90(r, g: pd.DataFrame | None, puede: bool) -> tuple[float, float]:
    """El marcador al acabar los 90 minutos. Si hubo prórroga y no se puede saber, nada: esa apuesta se anula."""
    fin = float(r.ft_home), float(r.ft_away)
    if not puede or fin[0] == fin[1] == 0:
        return fin
    if g is None or (g["score_home"].max(), g["score_away"].max()) != fin:
        # faltan goles por apuntar. Con 2 de diferencia, solo 3 de cada 157 habían ido a la prórroga; con uno, uno de cada tres
        return (np.nan, np.nan) if abs(fin[0] - fin[1]) == 1 else fin
    g = g.sort_values(["minute", "score_home", "score_away"])
    a = g[g["minute"] <= 90]
    en = (float(a["score_home"].max()), float(a["score_away"].max())) if len(a) else (0., 0.)
    tarde = g[g["minute"] > 90]
    if tarde.empty:
        return en
    if en[0] == en[1]:                          # empatados en el 90. Un gol del 91 al 100 lo mismo es del descuento que de la prórroga, si no hay otro después
        return en if tarde["minute"].max() > 105 else (np.nan, np.nan)
    # alguien ganaba en el 90: solo hay prórroga si empataron en el descuento
    return (np.nan, np.nan) if (tarde["score_home"] == tarde["score_away"]).any() and len(tarde) > 1 else fin


def resultados(carpeta: str | Path, hist: pd.DataFrame, divs) -> pd.DataFrame:
    """Los de las copas `divs`, con el formato del histórico y solo el marcador."""
    out = []
    for div in sorted(set(divs) & set(TODAS)):
        try:
            r, g = _leer(carpeta, div, "results", b"ft_home"), _leer(carpeta, div, "goals", b"score_home")
            if r.empty:
                continue
            r = r.dropna(subset=["home", "away", "ft_home", "ft_away"])
            dic = _nuestros(carpeta, div, hist)
            por = {k: v for k, v in g.groupby(["date", "home", "away"])} if len(g) else {}
            for u in r.itertuples():
                puede = div in CARPETA and (div not in SIN_PRORROGA or pd.Timestamp(u.date).month in ((2, 3, 4, 5, 6, 7, 8) if pais(div) == "EUR" else (2, 3, 4, 5)))
                a, b = _a_los_90(u, por.get((u.date, u.home, u.away)), puede)
                if a == a:
                    out.append({"Div": div, "Fecha": pd.Timestamp(u.date), "Local": dic.get(calendario.limpio(u.home), u.home), "Visitante": dic.get(calendario.limpio(u.away), u.away), "GH": a, "GA": b})
        except Exception as e:
            log.warning("Resultados de %s sin leer: %s", div, e)
    return datos.limpiar(pd.DataFrame(out)) if out else hist.iloc[:0]


def dos_goles(carpeta: str | Path, hist: pd.DataFrame, jugadas: pd.DataFrame, divs) -> set[tuple]:
    """Como `casas.dos_goles`: qué equipos fueron 2 goles arriba en los 90 minutos (con prórroga dudosa no se cuenta el partido)."""
    out = set()
    for div in sorted(divs):
        try:
            g, dic = _leer(carpeta, div, "goals", b"score_home"), _nuestros(carpeta, div, hist)
            j = jugadas[jugadas["Div"] == div]
            if g.empty or j.empty:
                continue
            nom = lambda v: v.map(lambda x: dic.get(calendario.limpio(x), x))
            g = g.assign(Local=nom(g["home"]), Visitante=nom(g["away"]), Fecha=pd.to_datetime(g["date"])).merge(j[["Fecha", "Local", "Visitante", "GH", "GA"]], on=["Fecha", "Local", "Visitante"])
            g = g[(g["score_home"] <= g["GH"]) & (g["score_away"] <= g["GA"])]           # lo de después de los 90 no cuenta
            for k, q in g.groupby(["Fecha", "Local", "Visitante"]):
                d = q["score_home"] - q["score_away"]
                out |= {(div, f"{k[0]:%Y-%m-%d}", k[1], k[2], c) for c, si in (("1X2:0", d.max() >= 2), ("1X2:2", d.min() <= -2)) if si}
        except Exception as e:
            log.warning("Goles de %s sin leer: %s", div, e)
    return out
