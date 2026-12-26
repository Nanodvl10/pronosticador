"""Historial de lo pronosticado: se apunta antes del partido y se liquida después. Nada se borra."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cuotas import sin_margen
from .ligas import nombre
from .combis import DIARIAS, OBJETIVOS, contraria, tipo
from .oferta import AUMENTO, DIA, PAR, PAREJA, PROBABLE, de_la_pareja
from .mercados import Mercado, acierto, resultados
from .modelo import reales
from .ranking import cuota_minima, hora_espanola

COLS = ["fecha", "div", "local", "visitante", "categoria", "clave", "cara", "apuesta", "prob", "cuota", "apuntado", "acierto", "anulado", "nivel", "mejor", "casa", "grupo", "oferta", "bono", "cierre", "mia", "hora", "vista", "vista_h", "juicio"]
ID = ["fecha", "div", "local", "visitante", "clave", "cara", "nivel"]
CUPO = {"doble": 24, "ventaja": 40, "compensa": 15, "bombazo": 12, "combi15": 30, "combi": 15, "combi3": 10, "combi5": 10, "pareja": 99, "par": 99}
OFERTA = ["ventaja", "par", "doble", "pareja"]     # las que cuentan con el pago anticipado: sueltas, a la par, dobles y la doble del día
SUELTAS = ["ventaja", "par"]
PAGA = {"ventaja": "cuota", "compensa": "cuota", "bombazo": "mejor"}     # a qué cuota se cuenta cada uno
FRESCA = 24  # horas antes del partido a las que se tiene que haber visto el precio para que una elegida cuente
ESPERA = 10  # días que se espera un resultado antes de anular el pronóstico


def leer(ruta: Path) -> pd.DataFrame:
    r = pd.read_csv(ruta) if Path(ruta).exists() else pd.DataFrame(columns=COLS)
    if "anulado" not in r:
        r["anulado"] = 0
    r["anulado"] = r["anulado"].fillna(0).astype(int)
    if "nivel" not in r:                       # los primeros días solo había un nivel, del 65 al 80 %
        r["nivel"], r["mejor"], r["casa"] = "media", np.nan, ""
    r["casa"] = r["casa"].fillna("").astype(str)
    if "grupo" not in r:
        r["grupo"], r["oferta"] = np.nan, 0    # pareja de una doble, y si se cobró por ir 2 arriba al descanso
    r["oferta"] = r["oferta"].fillna(0).astype(int)
    for c in ("bono", "cierre"):       # lo que suma el pago anticipado y la probabilidad de cobrar según el precio final
        if c not in r:
            r[c] = np.nan
    if "mia" not in r:                 # las elegidas: 2 las del día, 4 las que salen a la par, 1 las de cuota alta, 3 las combis
        r["mia"], r["hora"] = 0, ""
    r["mia"], r["hora"] = r["mia"].fillna(0).astype(int), r["hora"].fillna("").astype(str)
    if "vista" not in r:               # lo último que se supo que pagaba Bet365, cuándo, y lo que dijo el análisis
        r["vista"], r["vista_h"], r["juicio"] = np.nan, "", np.nan
    r["vista_h"] = r["vista_h"].fillna("").astype(str)
    return r


def _dobles_nuevas(r: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    """Las parejas apuntadas no se deshacen: solo entran las que no usan un partido que ya está en otra."""
    d, v = r[r["nivel"] == "doble"], n["nivel"] == "doble"
    usados, sigue = set(zip(d["fecha"], d["local"])), d.groupby("fecha")["grupo"].max().to_dict()
    fuera = []
    for (f, _), g in n[v].groupby(["fecha", "grupo"], sort=False):
        if any((f, a) in usados for a in g["local"]):
            fuera += list(g.index)
        else:
            sigue[f] = sigue.get(f, -1) + 1
            n.loc[g.index, "grupo"] = sigue[f]
    return n.drop(index=fuera)


def _jugadas(r: pd.DataFrame) -> list[dict]:
    """Cada apuesta que se puede hacer (una suelta o las dos filas de una doble), con sus números de cuando se apuntó."""
    out = []
    for (f, niv, _), g in r[r["nivel"].isin(OFERTA)].assign(_g=lambda d: d["grupo"].where(~d["nivel"].isin(SUELTAS), d.index)).groupby(["fecha", "nivel", "_g"]):
        if len(g) != (1 if niv in SUELTAS else 2):
            continue
        p, o, gana = g["prob"].prod(), g["cuota"].prod(), (g["prob"] - g["bono"]).prod()
        v, minimo = (p * o - 1, 1 / p) if niv in SUELTAS else de_la_pareja(p, o, gana)
        out.append({"f": f, "nivel": niv, "g": g, "p": p, "o": o, "v": v, "min": minimo})
    return sorted(out, key=lambda j: (j["f"], j["nivel"] != "doble", -j["v"]))


def _elegir(r: pd.DataFrame, ahora: str) -> pd.DataFrame:
    """Marca las que haría cada día. Lo elegido no se quita: si salen más cuotas, solo se añade hasta llenar el cupo.

    Son dos grupos con su cuenta aparte: las del día (2) y las de cuota alta (1). Un partido puede estar suelto en uno y en una doble en el otro."""
    nuevas, (suelo, techo) = _jugadas(r[r["apuntado"] == ahora]), PROBABLE["cuota"]
    probable = lambda j: j["nivel"] == "ventaja" and suelo <= j["o"] <= techo
    r = _marcar(r, [j for j in nuevas if probable(j)], 2, PROBABLE)
    r = _marcar(r, [j for j in nuevas if j["nivel"] == "doble" or j["o"] > techo], 1, DIA)
    return _a_la_par(_doble_del_dia(r))


def _a_la_par(r: pd.DataFrame) -> pd.DataFrame:
    """Completa cada día hasta que haya dos victorias con cuota conocida. Las que no hacen falta no quedan apuntadas."""
    for f, g in r[(r["nivel"] == "par") & (r["mia"] == 0)].groupby("fecha"):
        ya = r[r["mia"].isin([2, 4]) & (r["fecha"] == f)]
        g, ya = g[~g["local"].isin(ya["local"])], ya[~_caidas(ya)]
        faltan = PAR["al_dia"] - ya["nivel"].isin(SUELTAS).sum() - (ya["nivel"] == "pareja").any()
        r.loc[g.index[(g["prob"] * g["cuota"]).argsort(kind="stable")[::-1]][:max(faltan, 0)], "mia"] = 4
    return r[(r["nivel"] != "par") | (r["mia"] == 4)].reset_index(drop=True)


def _doble_del_dia(r: pd.DataFrame) -> pd.DataFrame:
    """Una al día, con favoritos que no estén ya sueltos en las del día. De las patas que no se usan no queda nada apuntado."""
    s = r[(r["nivel"] == "pareja") & r["grupo"].isna()]
    for f, g in s.groupby("fecha"):
        ya = r[(r["mia"] == 2) & (r["fecha"] == f)]
        g, mejor = g[~g["local"].isin(ya["local"])], (0., None)
        for k in range(0, len(g) - 1, 2):              # la mejor con la segunda, la tercera con la cuarta...
            t = g.iloc[k:k + 2]
            v = de_la_pareja(t["prob"].prod(), o := t["cuota"].prod(), (t["prob"] - t["bono"]).prod())[0]
            if PAREJA["total"][0] <= o <= PAREJA["total"][1] and v > mejor[0]:
                mejor = v, t.index
        if mejor[1] is not None and not (ya["nivel"] == "pareja").any():
            r.loc[mejor[1], ["grupo", "mia"]] = 0, 2
    return r[(r["nivel"] != "pareja") | r["grupo"].notna()].reset_index(drop=True)

def _elegir_combis(r: pd.DataFrame, aptas: pd.DataFrame) -> pd.DataFrame:
    """Las primeras de cada día, en el orden en el que vienen. No llevan cuota: no se sabe lo que paga Bet365.

    Primero de tipos distintos y de partidos que no tengan ya otra elegida. Si ese día no hay tantos, se repite tipo; y si faltan partidos, se repite partido."""
    for nivel, cupo in DIARIAS.items():
        for f, g in aptas[aptas["nivel"] == nivel].groupby("fecha", sort=False):
            otras = r[r["mia"].isin([1, 2, 4]) & (r["fecha"] == f)]
            for repite in ((), ("tipo",), ("partido",)):
                for u in g.itertuples():
                    ya = r[(r["mia"] == 3) & (r["fecha"] == f)]
                    suyas = ya[ya["nivel"] == nivel]
                    if len(suyas) >= cupo:
                        break
                    mismo = suyas["local"] == u.local
                    if ("partido" not in repite and u.local in {*ya["local"], *otras["local"]}) or ("tipo" not in repite and tipo(u.clave) in {tipo(k) for k in suyas.loc[mismo | ("partido" not in repite), "clave"]}):
                        continue
                    if any(contraria(u.clave, v) for v in otras.loc[otras["local"] == u.local, "clave"]):
                        continue                # ya hay elegida una victoria del rival: las dos juntas no se entenderían
                    k = r.index[(r["fecha"] == f) & (r["nivel"] == nivel) & (r["local"] == u.local) & (r["clave"] == u.clave) & (r["mia"] == 0) & r["acierto"].isna()]
                    if len(k):
                        r.loc[k[0], "mia"] = 3
    return r


def combis(r: pd.DataFrame, dias=12) -> dict:
    """Las combinaciones elegidas y cuántas han salido. Sin dinero: su cuota no se conoce."""
    c = r[(r["mia"] == 3) & (r["anulado"] == 0)] if len(r) else r
    y = c[c["acierto"].notna() & (c["juicio"] != -1)]
    ficha = lambda u: {"fecha": u.fecha, "hora": u.hora, "liga": nombre(u.div), "div": u.div, "partido": f"{u.local} - {u.visitante}", "o": OBJETIVOS[u.nivel][0], "k": u.clave, "s": 1, "apuesta": str(u.apuesta).replace(".5", ",5"),
                       "prob": round(float(u.prob), 4), "cuota_min": cuota_minima(u.prob), **({} if np.isnan(u.acierto) else {"ok": int(u.acierto)}), **({} if np.isnan(u.juicio) else {"ju": int(u.juicio)})}
    return {"n": int(len(y)), "ok": int(y["acierto"].sum()), "dicho": round(float(y["prob"].sum()), 1), "pendientes": int(len(c) - len(y)),
            "dias": [{"f": f, "j": [ficha(u) for u in g.itertuples()]} for f, g in list(c.groupby("fecha"))[-dias:]]}


def _marcar(r: pd.DataFrame, nuevas: list[dict], grupo: int, regla: dict) -> pd.DataFrame:
    ya, quedan = r[r["mia"] == grupo], {}
    usados = set(zip(ya["fecha"], ya["local"]))
    for j in nuevas:
        minimo, cupo = regla["doble" if j["nivel"] == "doble" else "suelta"]
        k = (j["f"], j["nivel"])
        quedan.setdefault(k, cupo - ((ya["fecha"] == j["f"]) & (ya["nivel"] == j["nivel"])).sum() // len(j["g"]))
        partidos = {(j["f"], a) for a in j["g"]["local"]}
        if quedan[k] > 0 and j["v"] >= minimo and not partidos & usados:
            r.loc[j["g"].index, "mia"] = grupo
            quedan[k], usados = quedan[k] - 1, usados | partidos
    return r


def _suelo(r: pd.DataFrame) -> pd.Series:
    """La cuota desde la que compensa cada victoria."""
    return (1 / r["prob"].where(r["nivel"] != "par", r["prob"] / (1 + PAR["peor"]))).round(4)


def _caidas(r: pd.DataFrame) -> pd.Series:
    """Las que ya no se pueden hacer: Bet365 paga menos de la mínima o el análisis las descarta."""
    return (r["vista"] < _suelo(r) - .006) | (r["juicio"] == -1)


def mirar(ruta: Path, precios: dict, juicios: dict, ahora: str) -> pd.DataFrame:
    """Pone al día las elegidas que no han empezado: lo último que se sabe que paga Bet365 y lo que dice el análisis.

    `precios`: {(liga, local, visitante, clave): (cuota, hora)}; `juicios`: {(fecha, partido, clave): 1, 0 o -1}. Una vez empezado el partido ya no se toca."""
    r = leer(ruta)
    si = (r["mia"] > 0) & r["acierto"].isna() & (r["anulado"] == 0) & ((r["fecha"] + " " + r["hora"].fillna("").str[:5].replace("", "00:00")) > ahora[:16])
    for i in r.index[si]:
        u = r.loc[i]
        if (x := precios.get((u["div"], u["local"], u["visitante"], u["clave"]))) and x[1] > str(u["vista_h"] or ""):
            r.loc[i, "vista"], r.loc[i, "vista_h"] = x
        if (q := juicios.get((u["fecha"], f"{u['local']} - {u['visitante']}", u["clave"]))) is not None:
            r.loc[i, "juicio"] = q
    guardar(ruta, r)
    return r


def _se_podia(g: pd.DataFrame, minimo: float) -> str:
    """Por qué no cuenta una elegida: nada si el día del partido seguía pagando la mínima. Contar la cuota de días antes sería hacer trampas."""
    if (g["juicio"] == -1).any():
        return "La descarté antes"
    horas = [(pd.Timestamp(f"{f} {(h or '00:00')[:5]}") - pd.Timestamp(v)).total_seconds() / 3600 if v else 999 for f, h, v in zip(g["fecha"], g["hora"].fillna(""), g["vista_h"].fillna(""))]
    if max(horas) > FRESCA:
        return "No sé si seguía pagando la mínima"
    return "" if g["vista"].prod() >= minimo - .006 else "Ya pagaba menos de la mínima"


def elegidas(r: pd.DataFrame, grupo: int, dias=12) -> dict:
    """Las que haría cada día, con lo que pasó después, y el balance del grupo. Solo cuentan las que se podían hacer, y a lo que pagaban ese día."""
    val, por = [], {}
    tot = {"n": 0, "cobradas": 0, "saldo": 0., "pendientes": 0}
    for j in _jugadas(r[r["mia"] == grupo]) if len(r) else []:
        g, doble = j["g"], j["nivel"] not in SUELTAS
        x = {"p": [{"fecha": u.fecha, "hora": u.hora, "liga": nombre(u.div), "div": u.div, "partido": f"{u.local} - {u.visitante}", "k": u.clave, "s": int(u.cara), "apuesta": str(u.apuesta),
                    "prob": round(float(u.prob), 4), "b365": round(float(u.cuota), 2), "cuota_min": cuota_minima(u.prob / (1 + PAR["peor"]) if u.nivel == "par" else u.prob), "v": round(float(u.prob * u.cuota - 1), 4),
                    **({"a": round(float(u.vista), 2), "ah": u.vista_h} if u.vista == u.vista else {}),
                    **({} if np.isnan(u.acierto) else {"ok": int(u.acierto)})} for u in g.itertuples()],
             "prob": round(float(j["p"]), 4), "b365": round(float(j["o"]), 2), "cuota_min": cuota_minima(1 / j["min"] / (1 + PAR["peor"] if j["nivel"] == "par" else 1)), "v": round(float(j["v"]), 4)}
        por.setdefault(j["f"], []).append(x)
        if g["juicio"].notna().any():
            x["ju"] = int(g["juicio"].min())
        if g["anulado"].any():
            x["nula"] = 1
        elif (g["acierto"] == 0).any() or g["acierto"].notna().all():
            x["ok"] = int((g["acierto"] == 1).all())
            if no := _se_podia(g, x["cuota_min"]):
                x["nc"] = no
                continue
            j["o"] = float(g["vista"].prod())
            aum = AUMENTO * (j["o"] - 1) if doble else 0
            tot["n"], tot["cobradas"] = tot["n"] + 1, tot["cobradas"] + x["ok"]
            tot["saldo"] += x["ok"] * (j["o"] + (aum if not g["oferta"].any() else 0)) - 1
            val.append(g["cierre"].prod(skipna=False) * j["o"] + aum * (g["cierre"] - g["bono"]).prod(skipna=False) - 1)
        else:
            tot["pendientes"] += 1
    tot["saldo"] = round(float(tot["saldo"]), 2)
    return {**tot, **_valor(val), "dias": [{"f": f, "j": v} for f, v in sorted(por.items())][-dias:]}


def apuntar(ruta: Path, picks: pd.DataFrame, ahora: str, cupo=10) -> pd.DataFrame:
    """Añade pronósticos nuevos. Si ya estaba apuntado, se respeta la probabilidad original.

    El cupo es por día y nivel: aunque el ranking cambie entre una actualización y otra,
    cuentan los primeros. Así el historial no se llena de cambios de opinión."""
    n = pd.DataFrame({
        "fecha": picks["Fecha"].dt.strftime("%Y-%m-%d"), "div": picks["Div"], "local": picks["Local"], "visitante": picks["Visitante"],
        "categoria": picks["categoria"], "clave": picks["clave"], "cara": picks["cara"],
        "apuesta": [t.replace("{L}", a).replace("{V}", b) for t, a, b in zip(picks["plantilla"], picks["Local"], picks["Visitante"])],
        "prob": picks["p"].round(4), "cuota": picks["cuota"], "apuntado": ahora, "acierto": np.nan, "anulado": 0,
        "nivel": picks["nivel"], "mejor": picks["cuota_max"], "casa": picks["casa"],
        "grupo": picks["grupo"] if "grupo" in picks else np.nan, "oferta": 0,
        "bono": picks["bono"].round(4) if "bono" in picks else np.nan, "cierre": np.nan, "mia": 0, "hora": picks["Hora"].map(hora_espanola) if "Hora" in picks else "", "vista": np.nan, "vista_h": "", "juicio": np.nan}).reset_index(drop=True)
    r = leer(ruta)
    n = _dobles_nuevas(r, n)
    r = n if r.empty else pd.concat([r, n], ignore_index=True)
    r = r.drop_duplicates(ID, keep="first")
    viejos = r["apuntado"] != ahora
    puesto = r.groupby(["fecha", "nivel"]).cumcount()
    r = r[viejos | (puesto < r["nivel"].map(CUPO).fillna(cupo))].reset_index(drop=True)
    r = _elegir(r, ahora)
    if "apta" in picks:
        r = _elegir_combis(r, n[(picks["apta"] == True).to_numpy()[n.index]])          # noqa: E712  (en los demás niveles es NaN)
    guardar(ruta, r)
    return r


def _pagadas_antes(r: pd.DataFrame, dos) -> None:
    """Corrige las que salían como falladas y Bet365 pagó, porque el equipo fue 2 arriba en la 2ª parte."""
    for i in r.index[r["nivel"].isin(OFERTA) & (r["acierto"] == 0)] if len(r) and dos else ():
        f = r.loc[i]
        if any((f["div"], f"{pd.Timestamp(f['fecha']) + pd.Timedelta(days=s):%Y-%m-%d}", f["local"], f["visitante"], f["clave"]) in dos for s in (0, 1, -1)):
            r.loc[i, "oferta"], r.loc[i, "acierto"] = 1, 1.


def liquidar(ruta: Path, hist: pd.DataFrame, dos=None) -> pd.DataFrame:
    """Pone acierto (1) o fallo (0) a los pendientes cuyo partido ya se ha jugado. `dos`: quién fue 2 goles arriba (`casas.dos_goles`)."""
    r = leer(ruta)
    pend = r["acierto"].isna() & (r["anulado"] == 0) if len(r) else pd.Series(dtype=bool)
    if not len(r):
        return r
    if not pend.any():
        _pagadas_antes(r, dos)
        guardar(ruta, r)
        return r
    h = hist[hist["Fecha"] >= pd.Timestamp(r.loc[pend, "fecha"].min()) - pd.Timedelta(days=1)].reset_index(drop=True)
    # la fecha puede bailar un día (partidos de madrugada o movidos a la víspera)
    pos = {}
    for i, (d, *k) in enumerate(zip(h["Fecha"], h["Div"], h["Local"], h["Visitante"])):
        for salto in (0, 1, -1):
            pos.setdefault((f"{d + pd.Timedelta(days=salto):%Y-%m-%d}", *k), i)
    limite = f"{hist['Fecha'].max() - pd.Timedelta(days=ESPERA):%Y-%m-%d}"
    res, desc = resultados(h), (h["H1H"] - h["H1A"]).to_numpy()
    fin = sin_margen(h["Z1"], h["ZX"], h["Z2"])
    for i in r.index[pend]:
        f = r.loc[i]
        j = pos.get((f["fecha"], f["div"], f["local"], f["visitante"]))
        y = np.nan if j is None else acierto(Mercado(f["clave"], f["categoria"], ""), *res)[j]
        if not np.isnan(y):
            y = y if f["cara"] == 1 else 1 - y
            if f["nivel"] in OFERTA and y == 0 and (desc[j] if f["clave"] == "1X2:0" else -desc[j]) >= 2:
                r.loc[i, "oferta"], y = 1, 1.     # ya iba 2 arriba al descanso: Bet365 pagó. Si fue en la 2ª parte lo dice `dos`, si trae ese partido; si no, cuenta como fallo
            r.loc[i, "acierto"] = y
            if f["nivel"] in OFERTA:
                r.loc[i, "cierre"] = round(float(fin[j, 0 if f["clave"] == "1X2:0" else 2] + f["bono"]), 4)
        elif f["fecha"] < limite or (j is not None and f["clave"].startswith("EN:")):     # aplazado, suspendido, sin ese dato o empate que devuelve: ni acierto ni fallo
            r.loc[i, "anulado"] = 1
    _pagadas_antes(r, dos)
    guardar(ruta, r)
    return r


def guardar(ruta: Path, r: pd.DataFrame) -> None:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    r.to_csv(tmp, index=False)
    tmp.replace(ruta)


def jugados(hist: pd.DataFrame, ahora: pd.Timestamp, dos=None, dias=14) -> dict:
    """Lo que pasó en los últimos días, para que el móvil liquide las apuestas de uno: {"fecha|Local - Visitante": [goles, 1ª parte,
    remates, tiros a puerta, córners y tarjetas, de cada equipo; y quién llegó a ir 2 goles arriba (1 el local, 2 el visitante, 3 los dos)]}."""
    h = hist[hist["Fecha"] > ahora - pd.Timedelta(days=dias)].reset_index(drop=True)
    v = np.column_stack([c for s in ("G", "H1", "S", "T", "C", "K") for c in reales(h, s)]) if len(h) else np.empty((0, 12))
    out, dos = {}, dos or ()
    for u, x in zip(h.itertuples(), v):
        f, d = f"{u.Fecha:%Y-%m-%d}", x[2] - x[3]
        dif = [((u.Div, f, u.Local, u.Visitante, k) in dos) or s * d >= 2 or s * (x[0] - x[1]) >= 2 for k, s in (("1X2:0", 1), ("1X2:2", -1))]
        out[f"{f}|{u.Local} - {u.Visitante}"] = [None if q != q else int(q) for q in x] + [int(dif[0]) + 2 * int(dif[1])]
    return out


MIN_VIGILAR = 60


def _lista(r: pd.DataFrame) -> list[dict]:
    return [{"f": u.fecha, "a": str(u.apuesta).replace(".5", ",5"), "m": f"{u.local} - {u.visitante}", "p": round(float(u.prob), 4), "d": u.div, "n": u.nivel,
             **({"q": round(float(u.mejor), 2), "c": u.casa} if u.nivel == "bombazo" else {}),
             **({} if np.isnan(u.acierto) else {"ok": int(u.acierto)})} for u in r.itertuples()]


def _valor(v: list[float]) -> dict:
    """Lo que valían las apuestas según el precio final del mercado, con su margen de error. Quita casi todo el azar:
    en un mes dice lo que el saldo tardaría años en decir."""
    v = np.array([x for x in v if x == x])
    return {} if len(v) < 5 else {"valor": {"n": len(v), "roi": round(float(v.mean()), 4), "err": round(float(1.96 * v.std(ddof=1) / len(v) ** .5), 4)}}


def _dobles(r: pd.DataFrame) -> dict:
    """Cada pareja es una apuesta: se cobra si aciertan las dos, con el aumento si ninguna necesitó el pago anticipado."""
    out = {"n": 0, "aciertos": 0, "dicho": 0., "saldo": 0., "pendientes": 0}
    val = []
    for _, g in (r.groupby(["fecha", "grupo"]) if len(r) else ()):
        if g["anulado"].any() or len(g) != 2:
            continue
        if g["acierto"].isna().any() and not (g["acierto"] == 0).any():
            out["pendientes"] += 1
            continue
        ok, o = int((g["acierto"] == 1).all()), g["cuota"].prod()
        val.append(g["cierre"].prod(skipna=False) * o + AUMENTO * (o - 1) * (g["cierre"] - g["bono"]).prod(skipna=False) - 1)
        out["n"], out["aciertos"], out["dicho"] = out["n"] + 1, out["aciertos"] + ok, out["dicho"] + g["prob"].prod()
        out["saldo"] += ok * (o + (AUMENTO * (o - 1) if not g["oferta"].any() else 0)) - 1
    if out["n"]:
        out["dicho"] = round(float(out["dicho"] / out["n"]), 4)
    out["saldo"] = round(float(out["saldo"]), 2)
    return out | _valor(val)


def resumen(r: pd.DataFrame, recientes=80) -> dict:
    """Aciertos reales frente a lo prometido. Una categoría pasa a "observación" si falla
    más de lo que la mala suerte puede explicar (2,5 desviaciones típicas)."""
    par = _dobles(r[r["nivel"] == "doble"] if len(r) else r)
    r = r[~r["nivel"].isin(["doble", "pareja", "par"])] if len(r) else r     # sus apuestas ya cuentan sueltas: aquí irían repetidas
    h = r[r["acierto"].notna()] if len(r) else r
    esp = r[r["acierto"].isna() & (r["anulado"] == 0)] if len(r) else r
    pend = {"pendientes": int(len(esp)), "espera": _lista(esp.sort_values(["fecha", "prob"], ascending=[True, False], kind="stable").head(recientes * 2))}
    if not len(h):
        return {"n": 0, "dobles": par, **pend}
    cats = []
    for c, g in h[~h["nivel"].isin(list(PAGA))].groupby("categoria"):
        z = (g["acierto"].sum() - g["prob"].sum()) / np.sqrt((g["prob"] * (1 - g["prob"])).sum())
        cats.append({"c": c, "n": int(len(g)), "real": round(float(g["acierto"].mean()), 4), "dicho": round(float(g["prob"].mean()), 4),
                     "observar": bool(len(g) >= MIN_VIGILAR and z < -2.5)})
    niv = {}
    for c, g in h.groupby("nivel"):
        niv[c] = {"n": int(len(g)), "aciertos": int(g["acierto"].sum()), "dicho": round(float(g["prob"].mean()), 4)}
        if c in PAGA:           # aquí lo que cuenta es el dinero: una unidad a cada uno, a la cuota apuntada
            niv[c]["saldo"] = round(float((g["acierto"] * g[PAGA[c]] - 1).sum()), 2)
        if c == "ventaja":
            niv[c] |= _valor(list(g["cierre"] * g["cuota"] - 1))
    ult = h.sort_values(["fecha", "prob"], ascending=False, kind="stable").head(recientes)
    dias = []
    for d, g in r[r["anulado"] == 0].groupby("fecha"):
        s = g[g["acierto"].notna()]
        dias.append({"f": d, "n": int(len(s)), "ok": int(s["acierto"].sum()), "dicho": round(float(s["prob"].sum()), 1), "pend": int(len(g) - len(s))})
    return {"n": int(len(h)), "dobles": par, "dias": [d for d in dias if d["n"]][-10:][::-1], **pend, "aciertos": int(h["acierto"].sum()), "dicho": round(float(h["prob"].mean()), 4),
            "desde": h["fecha"].min(), "categorias": cats, "niveles": niv,
            "ultimos": _lista(ult)}
