"""Los jugadores: remates, tiros a puerta, goles, asistencias y faltas que se esperan de cada titular probable.

Los datos de cada jugador en cada partido salen de open-matchday (`players`). De cada uno se saca su ritmo por 90 minutos en esta
temporada, encogido hacia el de los de su puesto cuando ha jugado poco, y se corrige por lo que concede el rival, lo que genera su
equipo, el campo, los minutos que suele jugar y lo que hacen él y su equipo de cara a gol. Los pesos están en `jugadores.json`.

A ciegas (entrenado hasta el 15-11-2026, probado con 15.550 titulares hasta el 23-12): donde dice 55 % sale 55, donde 65, 67 y donde 74, 75.
Con las grandes estrellas se queda corto (al 1 % que más remata le daba 79 % de hacer 2 o más, y salió el 87): solo conoce esta temporada.
El 26-12 Bet365 pagaba 1,083 por 2 o más remates de Haaland, un 90 % largo, y la primera versión le daba un 71.
Mirar solo la racha engaña: los que tiraron a puerta en 9 o 10 de sus 10 últimos partidos lo repitieron el 76 % de las veces.
Todo vale solo si el jugador es titular, y no se conoce lo que paga Bet365."""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import skellam

from . import calendario, casas

log = logging.getLogger(__name__)
COSAS = ["shots", "sot", "goals", "fouls_committed", "fouls_suffered", "yellow", "ga"]
PREVIO = dict(zip(COSAS, (6., 8., 14., 6., 6., 14., 12.)))      # partidos del puesto que pesan tanto como lo que ha hecho él
LINEAS = {"sot": (1, 2), "shots": (1, 2, 3, 4), "goals": (1,), "ga": (1,), "fouls_suffered": (1, 2), "fouls_committed": (1, 2)}
LIGAS = ("E0", "SP1", "I1", "D1", "F1", "E1", "SP2", "SC0", "N1", "P1", "B1", "T1", "G1")      # donde Bet365 suele tener jugadores
OLVIDO, MARGEN, DIAS, POR_PARTIDO, APUNTA = .985, .02, 3, 12, 2
ONCE_NORMAL, EFECTO = .634, (.114, -.169)            # lo que pesa el once propio en los goles que se marcan, y el del rival
PRUEBA = {"n": 1246, "dicho": .623, "real": .661, "racha": .757}      # las dos mejores de cada partido, a ciegas; y lo que repite quien lo hizo en 9 o 10 de 10
COLS = ["fecha", "div", "local", "visitante", "jugador", "id", "cosa", "linea", "prob", "apuntado", "ok"]
_PESOS = json.loads((Path(__file__).parent / "jugadores.json").read_text())


def _puesto(s: pd.Series) -> np.ndarray:
    p = s.fillna("").str.upper().str.split("-").str[0]
    return np.select([p.eq("G"), p.isin(["F", "CF", "LF", "RF", "RCF", "LCF"]), p.eq("AM"), p.isin(["M", "CM", "LM", "RM", "RCM", "LCM"]), p.eq("DM"), p.isin(["LB", "RB"])], ["P", "F", "AM", "M", "DM", "L"], "D")


def leer(carpeta: Path, divs, hist: pd.DataFrame, desde: pd.Timestamp) -> pd.DataFrame:
    """Lo que hizo cada jugador en cada partido de la temporada, con nuestros nombres de equipo."""
    trozos, este = [], hist[hist["Fecha"] >= desde]
    for div in divs:
        try:
            f = casas._bajar(carpeta, div, "players", b"player_id") if div in casas.CARPETA else None
            if not f:
                continue
            d = pd.read_csv(f, usecols=["date", "home", "away", "side", "player_id", "name", "position", "starter", "minutes", *[c for c in COSAS if c != "ga"], "assists"])
            nom = calendario.emparejar(sorted(set(d["home"]) | set(d["away"])), sorted(set(este.loc[este["Div"] == div, ["Local", "Visitante"]].to_numpy().ravel())))
            trozos.append(d.assign(Div=div, Local=d["home"].map(nom), Visitante=d["away"].map(nom)))
        except Exception as e:          # es un añadido: si falla, los pronósticos salen igual
            log.warning("Jugadores de %s sin leer: %s", div, e)
    if not trozos:
        return pd.DataFrame()
    p = pd.concat(trozos, ignore_index=True).dropna(subset=["Local", "Visitante", "player_id"])
    p[["minutes", "starter", "assists", *[c for c in COSAS if c != "ga"]]] = p[["minutes", "starter", "assists", *[c for c in COSAS if c != "ga"]]].apply(pd.to_numeric, errors="coerce").fillna(0)
    p["ga"], p["Fecha"], p["puesto"] = p["goals"] + p["assists"], pd.to_datetime(p["date"]), _puesto(p["position"])
    p["equipo"], p["rival"] = np.where(p["side"].eq("H"), p["Local"], p["Visitante"]), np.where(p["side"].eq("H"), p["Visitante"], p["Local"])
    return p.sort_values(["Fecha", "Div", "Local"], kind="stable").reset_index(drop=True)


class Memoria:
    """Lo que se sabe de cada jugador, puesto, equipo y liga después de ver todos los partidos en orden."""

    def __init__(self, p: pd.DataFrame):
        n = len(COSAS)
        self.jug = defaultdict(lambda: {"x": np.zeros(n), "m": 0., "tit": 0, "mt": 0., "u": deque(maxlen=10), "puesto": defaultdict(int)})
        self.liga, self.puesto = defaultdict(lambda: [np.zeros(n), 0.]), defaultdict(lambda: [np.zeros(n), 0.])
        self.eq = defaultdict(lambda: [np.zeros(n), np.zeros(n), 0.])
        self.onces, self._n = defaultdict(list), {}
        self.minutos = defaultdict(lambda: deque(maxlen=10))         # quién jugó y cuánto en los 10 últimos partidos de cada equipo
        self.base = p[(p["starter"] == 1) & (p["puesto"] != "P")]
        for (div, _, loc, vis), g in p[p["minutes"] > 0].groupby(["Div", "Fecha", "Local", "Visitante"], sort=False):
            liga, X = self.liga[div], g[COSAS].to_numpy(float)
            casa = g["side"].eq("H").to_numpy()
            for eq, riv, q in ((loc, vis, casa), (vis, loc, ~casa)):
                x, a, b = X[q].sum(0), self.eq[div, eq], self.eq[div, riv]
                a[0], a[2], b[1] = a[0] * OLVIDO + x, a[2] * OLVIDO + 1, b[1] * OLVIDO + x
                liga[0] += x
                liga[1] += 1
                self.onces[div, eq].append(set(g["player_id"][q & g["starter"].eq(1).to_numpy()]))
                self.minutos[div, eq].append(dict(zip(g["player_id"][q], (g["minutes"][q] / 90).clip(upper=1))))
            for x, i, nom, pu, m, tit in zip(X, g["player_id"], g["name"], g["puesto"], g["minutes"], g["starter"]):
                j = self.jug[i]
                j["x"], j["m"], j["nom"] = j["x"] * OLVIDO + x, j["m"] * OLVIDO + m / 90, nom
                if tit == 1:
                    j["tit"], j["mt"] = j["tit"] + 1, j["mt"] + m
                    j["u"].append(x)
                    j["puesto"][pu] += 1
                    for k in ((div, pu), ("*", pu)):
                        self.puesto[k][0] += x
                        self.puesto[k][1] += m / 90

    def once(self, div: str, eq: str) -> list:
        """Los que probablemente salgan de inicio: 3 de los 5 últimos partidos, y al menos uno de los 2 últimos."""
        u = self.onces.get((div, eq), [])[-5:]
        n = defaultdict(int)
        for o in u:
            for i in o:
                n[i] += 1
        return [i for i, c in sorted(n.items(), key=lambda t: -t[1]) if c >= 3 and any(i in o for o in u[-2:])][:11]

    def normal(self, puesto: str, cosa: str, k: int) -> float:
        """Cuántas veces de cada cien lo hace un titular cualquiera de ese puesto."""
        if (puesto, cosa, k) not in self._n:
            q = self.base.loc[self.base["puesto"] == puesto, cosa]
            self._n[puesto, cosa, k] = float((q >= k).mean()) if len(q) else 0.
        return self._n[puesto, cosa, k]

    def medias(self, i, div: str, eq: str, riv: str, casa: bool) -> dict:
        """Cuánto se espera de cada cosa si es titular."""
        j, liga = self.jug[i], self.liga[div]
        pu, lm = max(j["puesto"], key=j["puesto"].get), liga[0] / max(liga[1], 1)
        a, b = self.puesto[div, pu], self.puesto["*", pu]
        ritmo = (a[0] + 30 * b[0] / max(b[1], 1)) / (a[1] + 30)
        previo = np.array([PREVIO[c] for c in COSAS])
        suyo = (j["x"] + previo * ritmo) / (j["m"] + previo)
        e, r = self.eq[div, eq], self.eq[div, riv]
        ataca, concede = (e[0] + 4 * lm) / (e[2] + 4) / np.maximum(lm, 1e-9), (r[1] + 4 * lm) / (r[2] + 4) / np.maximum(lm, 1e-9)
        minutos = (j["mt"] + 240) / (j["tit"] + 3)
        g, t, ga = (COSAS.index(c) for c in ("goals", "sot", "ga"))
        gol = [_ln(suyo[g], .02), _ln(suyo[t], .02), _ln(suyo[ga], .02), _ln(ataca[g], .2), _ln(ataca[t], .2), _ln(concede[g], .2), _ln(concede[t], .2)]
        out = {}
        for n, c in enumerate(COSAS):
            if c not in _PESOS:
                continue
            w, K = _PESOS[c]["w"], _PESOS[c]["K"]
            x = (1., _ln((j["x"][n] + K * ritmo[n]) / (j["m"] + K), 1e-3), _ln(concede[n], .2), _ln(ataca[n], .2), float(casa), np.log(minutos / 90))
            out[c] = float(np.exp(np.clip(np.dot(w, x) + np.dot(_PESOS[c]["x"], gol), -8, 3)))
        return out


def al_menos(cosa: str, media: float, k: int) -> float:
    """Probabilidad de llegar a `k`, ya calibrada."""
    a = np.exp(np.clip(_PESOS[cosa]["a"][0] + _PESOS[cosa]["a"][1] * np.log(media), -7, 1.5))          # cuanto más remata, más regular es
    y = np.arange(k)
    p = 1 - np.exp(gammaln(y + 1 / a) - gammaln(1 / a) - gammaln(y + 1) - np.log1p(a * media) / a + y * np.log(a * media / (1 + a * media))).sum()
    p, (u, v) = np.clip(p, 1e-3, 1 - 1e-3), _PESOS[cosa]["k"][str(k)]
    return float(1 / (1 + np.exp(-(u + v * np.log(p / (1 - p))))))


def _ln(x: float, suelo: float) -> float:
    return float(np.log(max(x, suelo)))


def _llano(s: str) -> str:
    return re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().replace("-", " ")).strip()


def _falta(nombre: str, bajas: list[str]) -> str:
    """'b' si es baja, 'd' si es duda. Las bajas vienen por el apellido."""
    n = _llano(nombre).split()
    for b in bajas or []:
        s = _llano(re.sub(r"\(.*?\)", "", b)).split()
        if s and all(x in n for x in s):
            return "d" if "duda" in b.lower() else "b"
    return ""


def _once_dado(mem: Memoria, div: str, eq: str, once: list[str]) -> list:
    """Los titulares ya anunciados que se conocen. La alineación viene por el apellido o el nombre entero."""
    vistos = {i for o in mem.onces.get((div, eq), []) for i in o}
    dichos = [s for b in once if (s := _llano(b).split())]
    return sorted(i for i in vistos if any(set(s) <= set(_llano(mem.jug[i]["nom"]).split()) for s in dichos))


def parecido(mem: Memoria, div: str, eq: str, once: list[str]) -> float | None:
    """Cuánto se parece el once anunciado al de siempre: la parte de los minutos de los 10 últimos partidos que jugaron los que salen hoy (lo normal es .63)."""
    u = mem.minutos.get((div, eq), [])
    if len(u) < 5 or len(once) != 11:
        return None
    juega = defaultdict(float)
    for d in u:
        for i, m in d.items():
            juega[i] += m / len(u)
    nombres, usados, tot = {i: set(_llano(mem.jug[i]["nom"]).split()) for i in juega}, set(), 0.
    for b in once:
        s = set(_llano(b).split())
        if c := sorted((i for i in juega if s and s <= nombres[i] and i not in usados), key=lambda i: -juega[i]):
            usados.add(c[0])
            tot += juega[c[0]]
    return round(tot / 11, 3) if len(usados) >= 5 else None          # con menos de 5 conocidos, lo que falla son los nombres


def puntos_del_once(l: list[float], on: list[float]) -> list[float]:
    """Lo que cambia la probabilidad de que gane cada uno por el once que saca, en logit. `l`: goles esperados.

    Medido en 14.591 partidos de las cinco grandes ligas desde 2018, siempre con lo anterior: donde el cambio era de -2,9 puntos se pasaba de 40,3 a 37,4 y salió el 36,5 %;
    donde era de +1,8, de 45,9 a 47,8 y salió el 47,5. En un partido cualquiera es menos de 1 punto."""
    a, b = (x - ONCE_NORMAL for x in on)
    n = [l[0] * np.exp(EFECTO[0] * a + EFECTO[1] * b), l[1] * np.exp(EFECTO[0] * b + EFECTO[1] * a)]
    lo = lambda p: np.log(p / (1 - p))
    gana = lambda x, y: float(skellam.sf(0, x, y))
    return [round(float(lo(gana(*n)) - lo(gana(*l))), 4), round(float(lo(gana(*n[::-1])) - lo(gana(*l[::-1]))), 4)]


def con_el_once(x: dict, lado: int, on: list[float], margen: float, minima) -> None:
    """Corrige una victoria ya elegida (`prob` y `cuota_min`) y apunta en `on` los puntos que le suma o le quita."""
    p = 1 / (1 + np.exp(-(np.log(x["prob"] / (1 - x["prob"])) + on[lado])))
    x["on"], x["prob"] = round(float(p - x["prob"]), 4), round(float(p), 4)
    x["cuota_min"] = minima(p / (1 + margen))


def del_partido(mem: Memoria, div: str, loc: str, vis: str, noticia: dict | None = None) -> list[dict]:
    """Lo que más se sale de lo normal en su puesto, de los titulares probables de los dos equipos, o de los anunciados (`t` en las noticias)."""
    out, dados = [], (noticia or {}).get("t") or [[], []]
    for lado, (eq, riv) in enumerate(((loc, vis), (vis, loc))):
        dado = len(dados) == 2 and len(dados[lado]) >= 10 and _once_dado(mem, div, eq, dados[lado])
        for i in dado or mem.once(div, eq):
            j = mem.jug[i]
            if j["tit"] < 4 or not j["puesto"] or max(j["puesto"], key=j["puesto"].get) == "P" or (f := "" if dado else _falta(j["nom"], (noticia or {}).get("lv"[lado]))) == "b":
                continue
            pu, med = max(j["puesto"], key=j["puesto"].get), mem.medias(i, div, eq, riv, lado == 0)
            for c, lineas in LINEAS.items():
                suelo = .3 if c in ("goals", "ga") else .5
                buenas = [(k, p) for k in lineas if (p := al_menos(c, med[c], k)) >= suelo]
                if not buenas or buenas[-1][1] > .82:
                    continue
                k, p = buenas[-1]
                out.append({"n": j["nom"], "i": int(i), "s": lado, "c": c, "k": k, "p": round(p, 4), "u": [int(x[COSAS.index(c)]) for x in j["u"]], "v": p - mem.normal(pu, c, k), **({"d": 1} if f else {}), **({"t": 1} if dado else {})})
    out.sort(key=lambda x: ("fouls" in x["c"], -x["v"]))              # primero lo que hacen con el balón; las faltas, detrás
    vistos, buenos = defaultdict(int), []
    for x in out:
        falta = "fouls" in x["c"]
        if vistos[x["i"]] < 3 and len(buenos) < (POR_PARTIDO if falta else POR_PARTIDO - 4):
            vistos[x["i"]] += 1
            buenos.append({**x, "v": round(x["v"], 3)})
    return buenos


def elegir(js: list[dict]) -> list[dict]:
    """Los dos de cada partido que van a la portada: de jugadores distintos, que salgan entre el 50 y el 80 %, y de remates o goles."""
    out = []
    for x in js:
        if .5 <= x["p"] <= .8 and not x.get("d") and "fouls" not in x["c"] and x["i"] not in [y["i"] for y in out]:
            out.append(x)
        if len(out) == APUNTA:
            break
    return out


def poner(dias: list[dict], carpeta: Path, hist: pd.DataFrame, noticias: dict, ahora: pd.Timestamp, ruta: Path) -> dict:
    """Añade `j` a los partidos de los próximos días, apunta los elegidos, pone el resultado a los de antes y devuelve cómo van."""
    tope = f"{ahora + pd.Timedelta(days=DIAS):%Y-%m-%d}"
    r = pd.read_csv(ruta) if Path(ruta).exists() else pd.DataFrame(columns=COLS)
    faltan = set(r.loc[r["ok"].isna(), "div"])
    ps = [(d["fecha"], p) for d in dias if d["fecha"] <= tope for p in d["partidos"] if p["div"] in LIGAS]
    p = leer(carpeta, sorted({x["div"] for _, x in ps} | faltan), hist, pd.Timestamp(casas.datos.temporada_actual(ahora.date()), 7, 1))
    if p.empty:
        return _balance(r)
    r = liquidar(r, p, ahora)
    mem, nuevas = Memoria(p), []
    for f, x in ps:
        t = ((noticias or {}).get((f, f"{x['l']} - {x['v']}")) or {}).get("t") or []
        on = [parecido(mem, x["div"], q, o) for q, o in zip((x["l"], x["v"]), t)] if len(t) == 2 else []
        if len(on) == 2 and None not in on and x["e"].get("l"):
            x["e"]["on"] = on
        js = del_partido(mem, x["div"], x["l"], x["v"], (noticias or {}).get((f, f"{x['l']} - {x['v']}")))
        if not js:
            continue
        eleg = {(y["i"], y["c"], y["k"]) for y in elegir(js)}
        x["e"]["j"] = [{**{k: v for k, v in y.items() if k != "v"}, **({"e": 1} if (y["i"], y["c"], y["k"]) in eleg else {})} for y in js]
        if f"{f} {x['hora']}" > f"{ahora:%Y-%m-%d %H:%M}" and f == f"{ahora:%Y-%m-%d}" and not ((r["fecha"] == f) & (r["local"] == x["l"])).any():
            nuevas += [[f, x["div"], x["l"], x["v"], y["n"], y["i"], y["c"], y["k"], y["p"], f"{ahora:%Y-%m-%d %H:%M}", np.nan] for y in elegir(js)]
    if nuevas:
        n = pd.DataFrame(nuevas, columns=COLS)
        r = n if r.empty else pd.concat([r, n], ignore_index=True)
    r.to_csv(ruta, index=False)
    return _balance(r)


def liquidar(r: pd.DataFrame, p: pd.DataFrame, ahora: pd.Timestamp) -> pd.DataFrame:
    """1 si lo hizo, 0 si no, y -1 si no fue titular o el partido no aparece en 10 días: esas no cuentan."""
    if r.empty:
        return r
    r, p = r.copy(), p.assign(f=p["Fecha"].dt.strftime("%Y-%m-%d"))
    jugados, suyo = set(zip(p["f"], p["Local"])), p.set_index(["f", "Local", "player_id"])
    for i in r.index[r["ok"].isna()]:
        u = r.loc[i]
        if (u["fecha"], u["local"]) in jugados:
            k = (u["fecha"], u["local"], u["id"])
            x = suyo.loc[[k]].iloc[0] if k in suyo.index else None
            r.loc[i, "ok"] = -1 if x is None or x["starter"] != 1 else int(x[u["cosa"]] >= u["linea"])
        elif pd.Timestamp(u["fecha"]) < ahora - pd.Timedelta(days=10):
            r.loc[i, "ok"] = -1
    return r


def _balance(r: pd.DataFrame) -> dict:
    h = r[r["ok"].isin([0, 1])] if len(r) else r
    ya = r[r["ok"].notna()].tail(80) if len(r) else r
    return {"n": len(h), "ok": int(h["ok"].sum()) if len(h) else 0, "dicho": round(float(h["prob"].sum()), 1) if len(h) else 0., "prueba": PRUEBA, "margen": MARGEN,
            "hechos": {f"{u.fecha}|{u.local} - {u.visitante}|J:{u.cosa}{u.linea}:{u.id}": int(u.ok) for u in ya.itertuples()}}
