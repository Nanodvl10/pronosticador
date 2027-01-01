"""Lo que paga Bet365 en más mercados, y el minuto de cada gol.

football-data solo trae la cuota del resultado y de 2,5 goles, los martes y los viernes. open-matchday
(github.com/oladeeayo/open-matchday, recopilación abierta para uso personal) publica cada madrugada las de una veintena
de casas en muchos más. De ahí salen la cuota de Bet365 y lo que vale cada apuesta según las demás, para juzgar si compensa.

Lo mantiene una sola persona: si un día falta o cambia, la app sigue igual que sin ello.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import calendario, datos
from .cuotas import sin_margen

log = logging.getLogger(__name__)
REPO = "https://raw.githubusercontent.com/oladeeayo/open-matchday"
CARPETA = {"SP1": "ESP_1_la-liga", "SP2": "ESP_2_segunda-division", "E0": "ENG_1_premier-league", "E1": "ENG_2_championship", "E2": "ENG_3_league-one",
           "E3": "ENG_4_league-two", "EC": "ENG_5_national-league", "I1": "ITA_1_serie-a", "I2": "ITA_2_serie-b", "D1": "GER_1_bundesliga", "D2": "GER_2_2-bundesliga",
           "F1": "FRA_1_ligue-1", "F2": "FRA_2_ligue-2", "N1": "NED_1_eredivisie", "P1": "POR_1_primeira-liga", "B1": "BEL_1_pro-league", "T1": "TUR_1_super-lig",
           "G1": "GRE_1_super-league", "SC0": "SCO_1_premiership", "SC1": "SCO_2_championship", "SC2": "SCO_3_league-one", "SC3": "SCO_4_league-two"}
DIAS = 6                    # con cuántos días de antelación se usan: en la prueba valían casi lo mismo a cinco días que a uno
MIN_CASAS = 5               # sin contar Bet365; con menos no se sabe lo que vale una apuesta
# Las casas creen un poco de más en los dos equipos y de menos en el empate: medio punto por equipo en 283 partidos frente al
# precio final del mercado de intercambio. Se quita uno entero, para no ver ventaja donde no la hay
PRUDENCIA = .01
PARTIDO, APUESTA = ["Div", "Local", "Visitante"], ["Div", "Local", "Visitante", "clave", "cara"]
_ID = re.compile(r"_(\d{8}T\d{4})_(.+)_vs_(.+)$")
_MARGEN = (.99, 1.35)


def version() -> dict | None:
    """Qué versión de la recopilación se usa: la mira el workflow y la pasa en CASAS ("código fecha")."""
    m = re.match(r"([0-9a-f]{40}) (\S+)$", os.environ.get("CASAS", ""))
    return {"v": m[1], "f": f"{pd.Timestamp(m[2]).tz_convert('Europe/Madrid'):%Y-%m-%d %H:%M}"} if m else None


def _bajar(carpeta: Path, div: str, cual: str, señal: bytes, de=CARPETA) -> Path | None:
    t = datos.temporada_actual()
    f, v = f"{cual}_{t % 100:02d}{(t + 1) % 100:02d}.csv", (version() or {}).get("v", "master")
    return datos._bajar(f"{REPO}/{v}/data/{de[div]}/{f}", Path(carpeta) / "casas" / f"{div}_{cual}.csv", .4, señal=señal)


def _apuesta(mercado: str, parte: str, linea: float, cara: str) -> tuple[str, int] | None:
    """Cómo se llama aquí: (clave, cara). En las de tres resultados la cara es cuál de los tres."""
    todo, r = parte == "full_time", {"home": 0, "draw": 1, "away": 2}.get(cara)
    if mercado == "home_draw_away" and parte in ("full_time", "first_half"):
        return "1X2" if todo else "H1X2", r
    if mercado == "over_under" and parte in ("full_time", "first_half") and linea % 1 == .5:
        return f"{'G' if todo else 'H'}{linea}", int(cara == "over")
    if not todo:
        return None
    if mercado == "double_chance":
        return f"DO:{ {'X2': 0, '12': 1, '1X': 2}[cara]}", 1
    if mercado == "draw_no_bet":
        return f"EN:{r}", 1
    if mercado == "both_teams_to_score":
        return "BTTS", int(cara == "yes")
    # la misma apuesta con otro nombre, y muchas veces mejor pagada: +0,5 es ganar o empatar; 0, que el empate devuelva
    if mercado == "asian_handicap" and linea in (0, .5):
        return f"EN:{r}" if linea == 0 else f"DO:{2 - r}", 1
    if mercado == "asian_handicap" and abs(linea) in (1.5, 2.5):      # la línea es la del equipo que se elige
        return f"AH{'h' if (r == 0) == (linea < 0) else 'a'}{abs(linea)}", int(linea < 0)
    return None


def leer(d: pd.DataFrame, div: str, nuestros: list[str] = (), nombres: dict | None = None) -> pd.DataFrame:
    """Una fila por partido y apuesta: `b365` lo que paga, `justa` la probabilidad según las demás casas, `media` su cuota media
    y `asia` si donde más paga es en el hándicap asiático."""
    d = d[d["odds"].between(1.001, 500)]
    tipos = d[["market", "scope", "line", "selection"]].drop_duplicates()
    ap = [_apuesta(*t) for t in tipos.itertuples(index=False)]
    tipos["g"], tipos["c"] = [a and a[0] for a in ap], [a[1] if a else -1 for a in ap]
    d = d.merge(tipos.dropna(subset=["g"]), on=["market", "scope", "line", "selection"])
    if d.empty:
        return pd.DataFrame()
    t = d.pivot_table(index=["match_id", "g", "bookmaker"], columns="c", values="odds", aggfunc="first").reindex(columns=[0, 1, 2])
    es3 = t.index.get_level_values("g").isin(["1X2", "H1X2"])
    trozos = []
    for cols, k in (([0, 1, 2], es3), ([0, 1], ~es3 & ~t.index.get_level_values("g").str.startswith(("DO", "EN")))):
        u = t.loc[k, cols].dropna()
        u = u[(1 / u).sum(axis=1).between(*_MARGEN)]                    # si el margen es absurdo, alguna cuota está mal
        trozos.append(pd.concat({"o": u, "p": pd.DataFrame(sin_margen(*(u[c] for c in cols)), index=u.index, columns=cols)}, axis=1).stack(future_stack=True))
    s = pd.concat(trozos).dropna().reset_index()
    s.columns = ["match_id", "g", "casa", "c", "o", "p"]
    otras = s[s["casa"] != "bet365"].groupby(["match_id", "g", "c"]).agg(media=("o", "mean"), justa=("p", "mean"), n=("p", "size"))
    r = otras[otras["n"] >= MIN_CASAS].join(s[s["casa"] == "bet365"].set_index(["match_id", "g", "c"])["o"].rename("b365"), how="outer").reset_index()
    # doble oportunidad: vale lo que el resultado contrario no vale. Empate devuelve: lo que gana uno, sin contar los empates
    do = d[(d["bookmaker"] == "bet365") & d["g"].str.startswith(("DO", "EN"))].rename(columns={"odds": "b365"})
    do = do.assign(asia=do["market"].eq("asian_handicap")).sort_values(["b365", "asia"], ascending=[False, True], kind="stable")          # de sus dos precios, el mejor
    do = do[["match_id", "g", "b365", "asia"]].drop_duplicates(["match_id", "g"])
    w = r[r["g"] == "1X2"].pivot(index="match_id", columns="c", values="justa").reindex(columns=[0, 1, 2])
    x = pd.concat({f"DO:{c}": 1 - w[c] for c in w} | {f"EN:{c}": w[c] / (w[0] + w[2]) for c in (0, 2)}, names=["g"]).rename("justa").reset_index()
    r = pd.concat([r, do.merge(x, how="left").assign(c=1)], ignore_index=True)
    r["asia"] = r["asia"].eq(True)
    tres = r["g"].isin(["1X2", "H1X2"])
    r["clave"], r["cara"] = np.where(tres, r["g"] + ":" + r["c"].astype(str), r["g"]), np.where(tres, 1, r["c"])
    m = r["match_id"].str.extract(_ID)
    r["hora"] = pd.to_datetime(m[0], format="%Y%m%dT%H%M", utc=True, errors="coerce")
    r["Local"], r["Visitante"] = m[1].str.replace("-", " "), m[2].str.replace("-", " ")
    nom = nombres or calendario.emparejar(sorted(set(r["Local"].dropna()) | set(r["Visitante"].dropna())), nuestros)
    r["Div"], r["Local"], r["Visitante"] = div, r["Local"].map(nom), r["Visitante"].map(nom)
    r = r.dropna(subset=["hora", "Local", "Visitante"])
    return r.sort_values("hora")[[*APUESTA, "hora", "b365", "justa", "media", "asia"]].drop_duplicates(APUESTA).reset_index(drop=True)


def cuotas(carpeta: str | Path, hist: pd.DataFrame, ahora: pd.Timestamp) -> pd.DataFrame:
    """Las apuestas de los próximos `DIAS`, de todas las ligas. Vacía si no se puede leer."""
    este, trozos = hist[hist["Fecha"] >= pd.Timestamp(datos.temporada_actual(ahora.date()), 7, 1)], []
    for div in CARPETA:
        nuestros = sorted(set(este.loc[este["Div"] == div, ["Local", "Visitante"]].to_numpy().ravel()))
        try:
            if not nuestros or not (f := _bajar(carpeta, div, "odds_markets", b"match_id")):
                continue
            t = leer(pd.read_csv(f, usecols=["match_id", "bookmaker", "market", "scope", "line", "selection", "odds"], dtype={"selection": str}), div, nuestros)
            if len(t):
                trozos.append(t[(t["hora"] > ahora) & (t["hora"] < ahora.normalize() + pd.Timedelta(days=DIAS + 1))])
        except Exception as e:              # es un añadido: pase lo que pase con estos ficheros, los pronósticos salen
            log.warning("Cuotas de %s sin leer: %s", div, e)
    trozos = [t for t in trozos if len(t)]
    return pd.concat(trozos, ignore_index=True) if trozos else pd.DataFrame(columns=[*APUESTA, "hora", "b365", "justa", "media", "asia"])


def partidos(t: pd.DataFrame, prox: pd.DataFrame, sin365=()) -> pd.DataFrame:
    """Los que football-data aún no ha publicado, con el mismo formato que los suyos. Sin la mejor cuota: de esas casas solo interesa Bet365.
    `sin365`: ligas que valen aunque no se sepa lo que paga Bet365."""
    if t.empty:
        return prox.iloc[:0]
    ya = set(prox[PARTIDO].itertuples(index=False, name=None)) if len(prox) else set()
    v = t[t["clave"].isin(["1X2:0", "1X2:1", "1X2:2", "G2.5"])].assign(q=lambda d: d["clave"] + "|" + d["cara"].astype(str))
    w = v.pivot_table(index=[*PARTIDO, "hora"], columns="q", values=["b365", "justa", "media"]).reset_index()
    col = lambda a, q: w[(a, q)] if (a, q) in w else np.nan
    uk = w["hora"].dt.tz_convert("Europe/London")
    d = pd.DataFrame({"Div": w["Div"], "Local": w["Local"], "Visitante": w["Visitante"], "Fecha": uk.dt.tz_localize(None).dt.normalize(), "Hora": uk.dt.strftime("%H:%M")})
    for c, k, quita in (("1", "1X2:0|1", PRUDENCIA), ("X", "1X2:1|1", -2 * PRUDENCIA), ("2", "1X2:2|1", PRUDENCIA)):
        d["O" + c], d["P" + c], d["N" + c] = col("b365", k), col("media", k), 1 / (col("justa", k) - quita)
    for c, k in (("O25", "G2.5|1"), ("U25", "G2.5|0")):
        d[c], d["P" + c] = col("b365", k), col("media", k)
    d = d[d[["P1", "PX", "P2", "N1", "NX", "N2"]].notna().all(axis=1) & (d[["O1", "OX", "O2"]].notna().all(axis=1) | d["Div"].isin(list(sin365))) & np.array([k not in ya for k in d[PARTIDO].itertuples(index=False, name=None)], bool)]
    return datos.limpiar(d)


def poner(f: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Rellena la cuota de Bet365 donde no la había y añade lo que vale cada apuesta según las demás casas.

    En las victorias suele haber dos precios de días distintos: se juzga con el más bajo, que es el que seguro se va a encontrar."""
    if f.empty:
        return f
    j = f[APUESTA].merge(t.reindex(columns=[*APUESTA, "b365", "justa", "asia"]), how="left", on=APUESTA)
    b = pd.Series(j["b365"].to_numpy(float), f.index)
    b = f["cuota"].fillna(b).where(~f["clave"].str.startswith("1X2"), np.fmin(f["cuota"], b))
    return f.assign(asia=j["asia"].eq(True).to_numpy(), cuota=b, justa=j["justa"].to_numpy(float))


def coste(f: pd.DataFrame) -> dict:
    """Cuánto menos de lo que valen paga Bet365 las apuestas de cada tipo, según las demás casas."""
    if "justa" not in f:
        return {}
    g = f[f["justa"].notna() & f["cuota"].between(1.1, 4)]
    v = (g["justa"] * g["cuota"] - 1).groupby(g["categoria"]).agg(["mean", "size"])
    return {k: round(float(r["mean"]), 4) for k, r in v.iterrows() if r["size"] >= 30}


def precios(t: pd.DataFrame) -> dict:
    """Lo que paga Bet365 ahora mismo a cada victoria: {(liga, local, visitante, clave): cuota}."""
    v = t[t["clave"].isin(["1X2:0", "1X2:2"]) & t["b365"].notna()]
    return {tuple(k): float(o) for *k, o in v[[*PARTIDO, "clave", "b365"]].itertuples(index=False, name=None)}


def llegaron_a_dos(g: pd.DataFrame, hist: pd.DataFrame, div: str) -> set[tuple]:
    """{(liga, fecha, local, visitante, clave)} de los equipos que fueron 2 goles arriba en algún momento.

    A la fuente se le escapan goles en 4 de cada 10 partidos: solo valen los que acaban con el marcador bueno."""
    h = hist[(hist["Div"] == div) & (hist["Fecha"] >= pd.Timestamp(datos.temporada_actual(hist["Fecha"].max().date()), 7, 1))]
    nom = calendario.emparejar(sorted(set(g["home"]) | set(g["away"])), sorted(set(h["Local"]) | set(h["Visitante"])))
    g = g.assign(Local=g["home"].map(nom), Visitante=g["away"].map(nom), d=g["score_home"] - g["score_away"])
    u = g.groupby(["Local", "Visitante"]).agg(a=("score_home", "max"), b=("score_away", "max"), mas=("d", "max"), menos=("d", "min")).reset_index()
    q = h.merge(u, on=["Local", "Visitante"])
    q = q[(q["a"] == q["GH"]) & (q["b"] == q["GA"])]
    return {(div, f"{r.Fecha:%Y-%m-%d}", r.Local, r.Visitante, k) for r in q.itertuples() for k, si in (("1X2:0", r.mas >= 2), ("1X2:2", r.menos <= -2)) if si}


def dos_goles(carpeta: str | Path, hist: pd.DataFrame, divs) -> set[tuple]:
    out = set()
    for div in sorted(set(divs) & set(CARPETA)):
        try:
            if f := _bajar(carpeta, div, "goals", b"score_home"):
                out |= llegaron_a_dos(pd.read_csv(f), hist, div)
        except Exception as e:
            log.warning("Goles de %s sin leer: %s", div, e)
    return out
