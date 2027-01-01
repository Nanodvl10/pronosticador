"""El análisis partido a partido: qué apuesta encaja con cómo se va a jugar cada uno, con lo que tiene a favor y en contra.

Lo escribe la tarea que lee las noticias, en `datos/noticias.json`, campo "p" de cada partido:
[{"k": clave, "t": cómo se lee, "v": veredicto, "si": [...], "no": [...], "o": lo que pagaba Bet365, "oh": cuándo}], más "i" (hora de inicio) y "d" (división) del partido.
Aquí solo se comprueba, se ordena y se mira después si salió. No es un cálculo: por eso lleva su propia cuenta.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .ligas import TODAS, nombre, pais_de
from .mercados import Mercado, acierto, resultados
from .combis import familia
from .ranking import hora_espanola, rachas

VEREDICTOS = ("clara", "buena", "dudosa", "fuera")
CUENTAN = ("clara", "buena")          # las otras dos no se proponen


def _textos(v, tope=4) -> list[str]:
    return [str(x)[:140] for x in v if str(x).strip()][:tope] if isinstance(v, list) else []


def _cuota(v) -> float | None:
    return round(float(v), 2) if isinstance(v, (int, float)) and not isinstance(v, bool) and 1 < v < 100 else None


def de_un_partido(n: dict) -> list[dict]:
    """Las apuestas analizadas de un partido, sin lo que esté mal escrito."""
    out = []
    for p in n.get("p") if isinstance(n.get("p"), list) else []:
        if not isinstance(p, dict) or p.get("v") not in VEREDICTOS or not str(p.get("t") or "").strip():
            continue
        k = str(p.get("k") or "")
        x = {"k": k, "t": str(p["t"])[:90], "v": p["v"], "si": _textos(p.get("si")), "no": _textos(p.get("no"))}
        o, h = p.get("o"), str(p.get("oh") or "")
        visto = (n.get("c") or {}).get(k)              # vale la cuota más reciente de las dos
        if isinstance(visto, list) and len(visto) == 2 and _cuota(visto[0]) and (not _cuota(o) or str(visto[1]) >= h):
            o, h = visto
        if o := _cuota(o):
            x |= {"o": o, "oh": str(h or n.get("h") or "")[:16]}
        out.append(x)
    return out[:3]


def _salio(clave: str, res: tuple, j: int) -> float:
    no = "+" not in clave and clave.endswith("!")      # «menos de», suelto
    try:
        y = float(acierto(Mercado(clave.rstrip("!") if no else clave, "", ""), *res)[j])
        return 1 - y if no else y
    except (KeyError, ValueError, IndexError):         # una clave que no existe se queda sin resolver
        return np.nan


def reunir(nn: dict, hist: pd.DataFrame, proximos: list[dict], dias=8) -> dict:
    """Las de cada día, y cuántas han salido de las que se proponían. `nn`: lo que da `analisis.noticias`; `proximos`: los días con sus partidos por jugar."""
    sabe = {(d["fecha"], f"{p['l']} - {p['v']}"): p for d in proximos for p in d["partidos"]}
    suyas = {c: L for c, n in nn.items() if " - " in c[1] and (L := de_un_partido(n))}
    out, tot = {}, {"n": 0, "ok": 0, "nq": 0, "saldo": 0.}
    if not suyas:
        return {**tot, "dias": []}
    h = hist[hist["Fecha"] >= pd.Timestamp(min(c[0] for c in suyas)) - pd.Timedelta(days=1)].reset_index(drop=True)
    res, pos = resultados(h) if len(h) else ({}, {}), {}
    for salto in (0, 1, -1):                           # la fecha puede bailar un día
        for j, (d, a, b) in enumerate(zip(h["Fecha"], h["Local"], h["Visitante"])):
            pos.setdefault((f"{d + pd.Timedelta(days=salto):%Y-%m-%d}", f"{a} - {b}"), j)
    for (f, m), L in sorted(suyas.items()):
        n, p, j = nn[f, m], sabe.get((f, m), {}), pos.get((f, m))
        hora = p.get("hora") or (str(n["i"])[:5] if re.match(r"\d\d:\d\d", str(n.get("i") or "")) else "")
        div = p.get("div") or str(n.get("d") or "")
        a_tiempo = not hora or str(n.get("h") or "") < f"{f} {hora[:5]}"       # escrito con el partido empezado no vale como pronóstico
        for x in L:
            y = _salio(x["k"], res, j) if j is not None and x["k"] else np.nan
            if y == y:
                x["ok"] = int(y)
                if x["v"] in CUENTAN and a_tiempo:
                    tot["n"], tot["ok"] = tot["n"] + 1, tot["ok"] + x["ok"]
                    if "o" in x:
                        tot["nq"], tot["saldo"] = tot["nq"] + 1, tot["saldo"] + x["ok"] * x["o"] - 1
            out.setdefault(f, []).append({"m": m, "hora": hora, "div": div, "liga": nombre(div) if div in TODAS else "", "ps": pais_de(div), **x})
    for L in out.values():
        L.sort(key=lambda x: (VEREDICTOS.index(x["v"]), x["hora"]))
    tot["saldo"] = round(tot["saldo"], 2)
    return {**tot, "dias": [{"f": f, "j": L} for f, L in sorted(out.items())][-dias:]}


MERCADOS = ("1X2:0", "1X2:1", "1X2:2", "DO:2", "DO:0", "G1.5", "G2.5", "G3.5", "BTTS", "Gh0.5", "Gh1.5", "Ga0.5", "Ga1.5", "C7.5", "C8.5", "C9.5", "Ch3.5", "Ch4.5", "Ca3.5", "Ca4.5",
            "C1X2:0", "C1X2:2", "K3.5", "K4.5", "Th3.5", "Th4.5", "Ta3.5", "Ta4.5")


def dossier(p: dict, mercados: list[dict]) -> dict:
    """Lo que la app sabe de un partido, en palabras, para que quien lo analiza no parta de cero. `p`: su ficha."""
    from .analisis import razones                      # aquí dentro: analisis importa medio paquete
    e, l, v = p.get("e") or {}, p["l"], p["v"]
    pr = {m["k"]: (m["t"].replace("{L}", l).replace("{V}", v), x) for m, x in zip(mercados, p.get("p") or []) if x is not None}
    out = {"prob": {k: [pr[k][0], round(100 * pr[k][1])] for k in MERCADOS if k in pr}}
    if any(p.get("q") or []):
        out["bet365"] = dict(zip(("1", "X", "2"), p["q"]))
    esp = {t: e[k] for k, t in (("g", "goles"), ("S", "remates"), ("T", "tiros a puerta"), ("C", "corners"), ("K", "tarjetas")) if e.get(k)}
    if esp:
        out["espera"] = esp
    if an := e.get("an"):
        for q, k in ((l, "1X2:0"), (v, "1X2:2")):
            r = razones(k, 1, l, v, an, e.get("no"))
            if r["si"] or r["no"]:
                out[f"si gana {q}"] = {"a favor": r["si"], "en contra": r["no"]}
        if an.get("e"):
            out["entre ellos"] = [f"{f} (campo de {a}): {x}-{y}" for f, a, x, y in an["e"]]
    if e.get("f") and any(e["f"]):
        out["ultimos"] = {l: e["f"][0], v: e["f"][1]}
    return out


TIPO = {**dict.fromkeys(("W", "X", "D", "E", "A", "HW", "HX"), "resultado"), **dict.fromkeys(("S", "St", "T", "Tt"), "tiros"), **dict.fromkeys(("C", "Ct", "CW", "CX"), "córners"), "K": "tarjetas", "Kt": "tarjetas"}


def criba(f: pd.DataFrame, hist: pd.DataFrame, hoy: str, ahora: str = "", n=45, por_partido=3) -> list[dict]:
    """De todos los partidos de hoy y todos los mercados, los que más destacan: por dónde empezar a mirar, no qué apostar.

    Tienen que ser probables, salirse de lo normal en su liga y haberse cumplido a menudo en los últimos partidos de los dos.
    Manda lo que se sale de lo normal: las rachas por sí solas no aciertan más."""
    c = f[(f["Fecha"] == pd.Timestamp(hoy)) & f["p"].between(.58, .88) & (f["p"] - f["normal"] >= .03)]
    c = c[~(c["clave"].str.contains(":") & (c["cara"] == 0)) & ~c["clave"].str.startswith("EN")]
    c = c[[not ahora or f"{hoy} {hora_espanola(h)[:5]}" > ahora[:16] for h in c["Hora"]]]
    if c.empty:
        return []
    v, out = rachas(c, hist), []
    for r in c.assign(_s=c["p"] - c["normal"]).sort_values("_s", ascending=False, kind="stable").itertuples():
        a, na, b, nb = v.get((r.i, r.clave, r.cara), [0, 0, 0, 0])
        if min(na, nb) < 6 or min(a / na, b / nb) < .6:
            continue
        m, fam = f"{r.Local} - {r.Visitante}", TIPO.get(familia(r.clave)[0], "goles")
        suyas = [x for x in out if x["partido"] == m]
        if len(suyas) >= por_partido or any(x["_f"] == fam for x in suyas) or sum(x["_f"] == fam for x in out) >= n // 4:       # de todo un poco: si no, solo saldrían remates
            continue
        out.append({"partido": m, "div": r.Div, "liga": nombre(r.Div), "hora": hora_espanola(r.Hora), "k": r.clave + ("" if r.cara else "!"),
                    "t": r.plantilla.replace("{L}", r.Local).replace("{V}", r.Visitante).replace(".5", ",5"), "prob": round(100 * r.p), "normal": round(100 * r.normal),
                    r.Local: f"{a} de {na}", r.Visitante: f"{b} de {nb}", "_f": fam})
        if len(out) >= n:
            break
    return [{k: x for k, x in y.items() if k != "_f"} for y in out]
