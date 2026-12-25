"""Ranking diario: las mejores opciones de cada categoría."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from .ligas import LIGAS, nombre, pais
from .oferta import LIGAS_OFERTA, con_oferta
from .mercados import CATEGORIAS, COMBI, Mercado, Motor, acierto, goles_finales, matriz_goles, resultados

# Un nivel por cuota buscada: probabilidad mínima, máxima (la que da justo esa cuota) y tramo de cuotas de Bet365
NIVELES = {"c120": (.78, 1 / 1.2, (1.15, 1.25)),
           "c130": (.70, 1 / 1.3, (1.25, 1.45)),
           "c150": (.58, 1 / 1.5, (1.45, 1.65)),
           "c175": (.505, 1 / 1.75, (1.65, 1.90)),
           "c200": (.45, 1 / 2.0, (1.90, 2.30))}
# Bombazo: a 2,00 o más y pagada un 5 % (o más) por encima de lo que toca. Por encima de 6 el error del modelo pesa demasiado
# y si pagan más de un 25 % de más, casi siempre es una errata: se enseña con aviso, pero no cuenta
BOMBAZO = {"ventaja": .05, "cuota": (2., 6.), "errata": .25}
MIN_PARTIDOS = 10
STATS_BASE = ["G", "H1", "S", "T", "C", "F", "Y", "R"]
# donde Bet365 suele tener tiros a puerta por equipo: las del pago anticipado y otras primeras divisiones
LIGAS_COMBI = (*LIGAS_OFERTA, "N1", "P1", "B1", "T1", "G1", "SC0")
_STAT = {"Córners": "C", "Tarjetas": "Y", "Tiros a puerta": "T", COMBI: "T", "1ª parte": "H1"}


def cobertura(hist: pd.DataFrame) -> dict:
    """Qué estadísticas publica de verdad cada liga (últimos 300 partidos)."""
    ult = hist.groupby("Div").tail(300)
    return {c: ult.groupby("Div")[s + "H"].apply(lambda v: v.notna().mean() > .8).to_dict() for c, s in _STAT.items()}


def normales(hist: pd.DataFrame, mercados) -> dict:
    """Con qué frecuencia sale cada apuesta en cada liga (3 últimos años), para saber qué es 'lo normal'."""
    h = hist[hist["Fecha"] > hist["Fecha"].max() - pd.Timedelta(days=1100)]
    res, div = resultados(h), h["Div"].to_numpy()
    out = {}
    for m in mercados:
        y = pd.Series(acierto(m, *res))
        g = y.groupby(div).agg(["sum", "count"])
        media = y.mean()
        out[m.clave] = (((g["sum"] + 100 * media) / (g["count"] + 100)).to_dict(), media)
    return out


def candidatas(x: pd.DataFrame, l: pd.DataFrame, motor: Motor, hist: pd.DataFrame, con_resultado=False) -> pd.DataFrame:
    """Todas las apuestas posibles (ambas caras), una fila por partido y apuesta."""
    probs, cob = motor.probabilidades(x, l), cobertura(hist)
    norm = normales(hist, probs)
    res = resultados(x) if con_resultado else None
    fiable = (np.minimum(x["exp_h"], x["exp_a"]) >= MIN_PARTIDOS).to_numpy()
    loc, vis, div = x["Local"].to_numpy(), x["Visitante"].to_numpy(), x["Div"].to_numpy()
    # mercado: (Bet365, la mejor, Bwin, qué casa da la mejor)
    directas = {"1X2:0": ("O1", "M1", "W1", "C1"), "1X2:1": ("OX", "MX", "WX", "CX"), "1X2:2": ("O2", "M2", "W2", "C2")}
    filas = []
    for m, p in probs.items():
        raiz = m.categoria.replace(" por equipo", "")
        vale = fiable & np.array([cob[raiz].get(d, False) for d in div]) if raiz in cob else fiable
        y = acierto(m, *res) if con_resultado else np.full(len(x), np.nan)
        caras = [(m.texto, p, y, 1)] + ([(m.contra, 1 - p, 1 - y, 0)] if m.contra else [])
        ligas, media = norm[m.clave]
        b = np.array([ligas.get(d, media) for d in div])
        for txt, q, r, cara in caras:
            k = np.flatnonzero(vale & (q >= .02))
            cu = directas.get(m.clave) or ((("O25", "MO25", None, "CO25") if cara else ("U25", "MU25", None, "CU25")) if m.clave == "G2.5" else None)
            f = pd.DataFrame({"i": k, "p": q[k], "ok": r[k], "normal": (b if cara else 1 - b)[k]})
            f["categoria"], f["clave"], f["cara"], f["plantilla"] = m.categoria, m.clave, cara, txt
            f["cuota"] = x[cu[0]].to_numpy()[k] if cu else np.nan
            f["cuota_max"] = x[cu[1]].to_numpy()[k] if cu else np.nan
            f["bwin"] = x[cu[2]].to_numpy()[k] if cu and cu[2] else np.nan
            f["casa"] = x[cu[3]].to_numpy()[k] if cu else ""
            filas.append(f)
    f = pd.concat(filas, ignore_index=True)
    # con el pago anticipado, ganar no es la única forma de cobrar
    of, gana = con_oferta(x), f["cara"].eq(1) & f["clave"].isin(["1X2:0", "1X2:2"])
    f["p2g"], f["bono"] = np.nan, np.nan
    for c in "02":
        k = gana & f["clave"].eq("1X2:" + c)
        f.loc[k, "p2g"], f.loc[k, "bono"] = of["p" + c].to_numpy()[f.loc[k, "i"]], of["b" + c].to_numpy()[f.loc[k, "i"]]
    f["Fecha"], f["Hora"] = x["Fecha"].to_numpy()[f["i"]], x["Hora"].to_numpy()[f["i"]]
    f["Div"], f["Local"], f["Visitante"] = div[f["i"]], loc[f["i"]], vis[f["i"]]
    return f


def _del_nivel(f: pd.DataFrame, nivel: str) -> pd.DataFrame:
    pmin, pmax, _ = NIVELES[nivel]
    g = f[(f["p"] >= pmin) & (f["p"] <= pmax) & ~(f["cuota"] < 1 / pmax - 1e-9)].copy()     # si Bet365 paga menos, no es de este nivel
    g["ventaja"], g["nivel"] = g["p"] - g["normal"], nivel
    return g.sort_values(["ventaja", "p", "i"], ascending=[False, False, True], kind="stable")


def elegir(f: pd.DataFrame, nivel: str, n=5) -> pd.DataFrame:
    """Los n mejores partidos por día y categoría, con una sola línea por partido.

    Se ordena por cuánto se sale cada opción de lo normal en su liga: así no gana siempre
    la apuesta obvia ("menos de 6,5 tarjetas" en cualquier partido).
    """
    g = _del_nivel(f, nivel).drop_duplicates(["Fecha", "categoria", "i"])
    return g.groupby(["Fecha", "categoria"], sort=False).head(n).copy()


def lo_mejor(f: pd.DataFrame, nivel: str, n=10) -> pd.DataFrame:
    """La lista del día valorando todos los mercados a la vez. Una por partido: así un mal partido no arrastra varias."""
    return _del_nivel(f[f["categoria"] != COMBI], nivel).drop_duplicates(["Fecha", "i"]).groupby("Fecha", sort=False).head(n).copy()


def combis(f: pd.DataFrame, n=15) -> pd.DataFrame:
    """Gana y tira a puerta: en cada partido, la línea más alta que se siga dando más de la mitad de las veces.

    Si ni la más baja llega, se coge esa mientras pase del 42 %, así que la cuota justa queda siempre cerca de 2,00. Nadie publica
    lo que paga Bet365, pero sí cuánto paga la victoria: van primero, y se eligen (`apta`), aquellas en las que esa parte está mejor pagada."""
    g = f[(f["categoria"] == COMBI) & (f["p"] >= .42) & f["Div"].isin(LIGAS_COMBI)]
    g = g.assign(_o=np.where(g["p"] >= .5, g["p"], 2 - g["p"])).sort_values(["_o", "i"], kind="stable").drop_duplicates("i").drop(columns="_o")
    v = f[f["clave"].isin(["1X2:0", "1X2:2"])]
    v = pd.Series((v["cuota"] * (v["p2g"].fillna(v["p"]) if "p2g" in v else v["p"]) - 1).to_numpy(float), pd.MultiIndex.from_arrays([v["i"], v["clave"]]))
    g["ventaja"], g["nivel"] = v.reindex(pd.MultiIndex.from_arrays([g["i"], g["clave"].str.split("+").str[0]])).to_numpy(float), "combi"
    g["apta"] = g["Div"].isin(LIGAS_OFERTA) & (g["ventaja"] >= -.03)
    return g.sort_values(["apta", "ventaja", "i"], ascending=[False, False, True], kind="stable").groupby("Fecha", sort=False).head(n).copy()


def prudente(f: pd.DataFrame) -> pd.Series:
    """La probabilidad con la que se juzga el precio: la nuestra o la de las demás casas, la que sea menor.

    Donde solo nuestros números veían valor no lo había: 162 apuestas en cinco semanas pagaron un -17 % (±13)."""
    return np.fmin(f["p"], f["justa"]) if "justa" in f else f["p"]


def compensan(f: pd.DataFrame, nivel: str | None = None, n=5) -> pd.DataFrame:
    """Opciones en las que la propia Bet365 paga al menos lo que toca. Solo donde se conoce su cuota."""
    a, b = NIVELES[nivel][2] if nivel else (min(v[2][0] for v in NIVELES.values()), max(v[2][1] for v in NIVELES.values()))
    g = f[(f["cuota"] >= a) & (f["cuota"] < b)].copy()
    g["ventaja"], g["nivel"] = g["cuota"] * prudente(g) - 1, "compensa"
    g = g[g["ventaja"].between(0, BOMBAZO["errata"])].sort_values(["ventaja", "i"], ascending=[False, True], kind="stable")
    return g.drop_duplicates("i").groupby("Fecha", sort=False).head(n).copy()


def bombazos(f: pd.DataFrame, n=12) -> pd.DataFrame:
    """Apuestas mal pagadas a nuestro favor: la mejor cuota supera con claridad a la que correspondería."""
    a, b = BOMBAZO["cuota"]
    g = f[f["cuota_max"].between(a, b)].copy()
    g["ventaja"] = g["cuota_max"] * g["p"] - 1
    g = g[g["ventaja"] >= BOMBAZO["ventaja"]].sort_values(["ventaja", "i"], ascending=[False, True], kind="stable")
    g = g.drop_duplicates("i").groupby("Fecha", sort=False).head(n).copy()     # una por partido: no son independientes
    g["nivel"] = "bombazo"
    return g


def rachas(t: pd.DataFrame, hist: pd.DataFrame, n=10) -> dict:
    """Cuántas veces se cumplió cada apuesta en los últimos n partidos de cada equipo.

    Los partidos del local se giran para verlo siempre como local, y los del visitante como visitante:
    así "{L} más de 4,5 córners" mira los córners de ese equipo jugase donde jugase.
    """
    equipos = {(r.Div, r.Local, 0) for r in t.itertuples()} | {(r.Div, r.Visitante, 1) for r in t.itertuples()}
    rec = hist[hist["Fecha"] > hist["Fecha"].max() - pd.Timedelta(days=500)]
    rec = rec.assign(_p=rec["Div"].map(pais))
    pares = STATS_BASE
    por = {}
    for lado in ("Local", "Visitante"):
        for k, g in rec.groupby(["_p", lado]):
            por.setdefault(k, {})[lado] = g
    trozos, quien = [], []
    for div, eq, fuera in sorted(equipos):
        g = por.get((pais(div), eq), {})
        casa, visita = g.get("Local"), g.get("Visitante")
        partes = []
        for df, es_visita in ((casa, 0), (visita, 1)):
            if df is None:
                continue
            if es_visita != fuera:
                df = df.rename(columns={**{c + "H": c + "A" for c in pares}, **{c + "A": c + "H" for c in pares}})
            partes.append(df)
        if partes:
            u = pd.concat(partes).sort_values("Fecha", kind="stable").tail(n)
            trozos.append(u)
            quien += [(div, eq, fuera)] * len(u)
    if not trozos:
        return {}
    todo = pd.concat(trozos, ignore_index=True)
    res, idx = resultados(todo), {}
    for i, q in enumerate(quien):
        idx.setdefault(q, []).append(i)
    out, cache = {}, {}
    for r in t.itertuples():
        y = cache.setdefault(r.clave, acierto(Mercado(r.clave, "", ""), *res))
        v = []
        for q in ((r.Div, r.Local, 0), (r.Div, r.Visitante, 1)):
            z = y[idx.get(q, [])]
            z = z[~np.isnan(z)]
            v += [int(z.sum() if r.cara else len(z) - z.sum()), len(z)]
        out[(r.i, r.clave, r.cara)] = v
    return out


def forma(x: pd.DataFrame, hist: pd.DataFrame, n=5) -> dict:
    """Últimos n resultados de cada equipo, del más antiguo al más reciente: G, E o P."""
    rec = hist[hist["Fecha"] > hist["Fecha"].max() - pd.Timedelta(days=300)]
    p = rec["Div"].map(pais)
    d = (rec["GH"] - rec["GA"]).to_numpy()
    largo = pd.concat([pd.DataFrame({"k": list(zip(p, rec[c])), "f": rec["Fecha"], "r": np.select([s * d > 0, d == 0], ["G", "E"], "P")})
                       for c, s in (("Local", 1), ("Visitante", -1))]).sort_values("f", kind="stable")
    f = largo.groupby("k")["r"].apply(lambda v: "".join(v.tail(n))).to_dict()
    return {i: [f.get((pais(a), b), ""), f.get((pais(a), c), "")] for i, (a, b, c) in enumerate(zip(x["Div"], x["Local"], x["Visitante"]))}


def cuota_minima(p: float) -> float:
    """Por debajo de esta cuota la apuesta pierde dinero aunque el pronóstico sea exacto."""
    return math.ceil(100 / p) / 100


def hora_espanola(h: str) -> str:
    """La fuente da la hora del Reino Unido; en la península es siempre una más."""
    try:
        a, b = map(int, h.split(":")[:2])
    except ValueError:
        return ""
    return f"{a + 1:02d}:{b:02d}" if a < 23 else f"00:{b:02d} (madrugada siguiente)"


def presentar(f: pd.DataFrame, racha: dict | None = None) -> list[dict]:
    out = []
    con_pago = f["nivel"].isin(["ventaja", "doble"]) if "nivel" in f else pd.Series(False, f.index)     # ahí `p` ya es la más prudente
    for r in f.assign(juez=f["p"].where(con_pago, prudente(f))).itertuples():
        txt = r.plantilla.replace("{L}", r.Local).replace("{V}", r.Visitante)
        d = {"fecha": f"{r.Fecha:%Y-%m-%d}", "hora": hora_espanola(r.Hora), "liga": nombre(r.Div), "partido": f"{r.Local} - {r.Visitante}",
             "categoria": r.categoria, "k": r.clave, "s": int(r.cara), "apuesta": txt.replace(".5", ",5"), "prob": round(float(r.p), 4), "normal": round(float(r.normal), 4), "cuota_min": cuota_minima(r.juez)}
        if r.cuota == r.cuota:
            d["b365"] = round(float(r.cuota), 2)
        if r.cuota_max == r.cuota_max:
            d["cuota"] = round(float(r.cuota_max), 2)
            d["casas"] = {k: round(float(v), 2) for k, v in ((r.casa or "otra casa", r.cuota_max), ("Bet365", r.cuota), ("Bwin", r.bwin)) if v == v}
        if getattr(r, "nivel", "") in ("ventaja", "doble"):
            d["v"] = round(float(r.ventaja), 4)
        if racha and (v := racha.get((r.i, r.clave, r.cara))) and min(v[1], v[3]) >= 5:
            d["racha"] = v
        if r.ok == r.ok:
            d["acierto"] = int(r.ok)
        out.append(d)
    return out


def presentar_dobles(f: pd.DataFrame) -> list[dict]:
    """`f` viene de `dobles`: dos filas seguidas por pareja."""
    p, r = presentar(f), list(f.itertuples())
    return [{"p": p[k:k + 2], "prob": round(float(a.d_prob), 4), "b365": round(float(a.d_cuota), 2), "cuota_min": math.ceil(100 * a.d_min) / 100, "v": round(float(a.d_ventaja), 4)}
            for k, a in enumerate(r) if k % 2 == 0]


def contexto(x: pd.DataFrame, l: pd.DataFrame, motor: Motor, hist: pd.DataFrame) -> dict[int, dict]:
    """Lo que se espera de cada partido, para su ficha. La clave es la misma `i` de las candidatas."""
    cob = cobertura(hist)
    gh, ga = goles_finales(x, l)
    M = matriz_goles(gh, ga, motor.rho)
    fo = forma(x, hist)
    out = {}
    for i, d in enumerate(x["Div"]):
        top = np.argsort(M[i], axis=None)[::-1][:3]
        r = {"g": [round(float(gh[i]), 1), round(float(ga[i]), 1)],
             "f": fo[i], "m": [[int(a), int(b), round(float(M[i, a, b]), 3)] for a, b in zip(*np.unravel_index(top, M[i].shape))]}
        for z, c in (("C", "Córners"), ("K", "Tarjetas"), ("T", "Tiros a puerta")):
            if cob[c].get(d, False):
                r[z] = [round(float(l[f"L{z}{q}"].iloc[i]), 1) for q in "ha"]
        if x["Arbitro"].iloc[i] and x["arb_n"].iloc[i] >= 5 and "K" in r:
            r["arb"] = [x["Arbitro"].iloc[i].title(), round(float(np.exp(x["arb"].iloc[i]) - 1), 3), int(x["arb_n"].iloc[i])]
        out[i] = r
    return out


def catalogo(f: pd.DataFrame) -> list[dict]:
    """Lista única de mercados, en el orden en que se enseñan."""
    si_ = f[f["cara"] == 1].drop_duplicates("clave").set_index("clave")
    no = f[f["cara"] == 0].drop_duplicates("clave").set_index("clave")["plantilla"]
    num = lambda k: float(re.sub(r"[^0-9.]", "", k) or 0)
    ks = sorted(si_.index, key=lambda k: (orden(si_.at[k, "categoria"]), re.sub(r"[0-9.]", "", k), num(k)))
    return [{"k": k, "c": si_.at[k, "categoria"], "t": si_.at[k, "plantilla"].replace(".5", ",5"),
             **({"n": no[k].replace(".5", ",5")} if k in no.index else {})} for k in ks]


def fichas(f: pd.DataFrame, mercados: list[dict], ctx: dict | None = None) -> list[dict]:
    """Un resumen por partido: datos básicos y la probabilidad de cada mercado (null si la liga no lo cubre)."""
    ks, out = [m["k"] for m in mercados], []
    # del lado "sí" pueden faltar los casi imposibles: se recuperan con el contrario
    si = f[f["cara"] == 1].pivot(index="i", columns="clave", values="p").reindex(columns=ks)
    no = f[f["cara"] == 0].pivot(index="i", columns="clave", values="p").reindex(index=si.index, columns=ks)
    p = si.fillna(1 - no)
    inf = f.drop_duplicates("i").set_index("i")
    cu = {k: f[f["clave"] == f"1X2:{n}"].set_index("i")["cuota"] for n, k in enumerate("1X2")}
    n = {d: j for j, d in enumerate(LIGAS)}
    # la cuota de Bet365 de los demás mercados: {clave: [sí, no]}, y en cuáles compensa
    o = f[f["cuota"].notna() & ~f["clave"].str.startswith("1X2")]
    paga, bien = {}, {}
    for i, k, s, q, v in zip(o["i"], o["clave"], o["cara"], o["cuota"], o["cuota"] * prudente(o) >= 1):
        paga.setdefault(i, {}).setdefault(k, [None, None])[1 - s] = round(float(q), 2)
        if v:
            bien.setdefault(i, []).append(f"{k}|{s}")
    for i, fila in sorted(p.iterrows(), key=lambda t: (n[inf.at[t[0], "Div"]], inf.at[t[0], "Hora"], inf.at[t[0], "Local"])):
        r = inf.loc[i]
        c = [cu[k].get(i, float("nan")) for k in "1X2"]
        out.append({"div": r["Div"], "liga": nombre(r["Div"]), "hora": hora_espanola(r["Hora"]), "l": r["Local"], "v": r["Visitante"],
                    "q": [None if v != v else round(float(v), 2) for v in c],
                    "p": [None if v != v else round(float(v), 3) for v in fila], "e": (ctx or {}).get(i, {}),
                    **({"b": paga[i]} if i in paga else {}), **({"c": bien[i]} if i in bien else {})})
    return out


def orden(cat: str) -> int:
    return CATEGORIAS.index(cat)
