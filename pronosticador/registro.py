"""Historial de lo pronosticado: se apunta antes del partido y se liquida después. Nada se borra."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cuotas import sin_margen
from .oferta import AUMENTO
from .mercados import Mercado, acierto, resultados

COLS = ["fecha", "div", "local", "visitante", "categoria", "clave", "cara", "apuesta", "prob", "cuota", "apuntado", "acierto", "anulado", "nivel", "mejor", "casa", "grupo", "oferta", "bono", "cierre"]
ID = ["fecha", "div", "local", "visitante", "clave", "cara", "nivel"]
CUPO = {"doble": 24, "ventaja": 40, "compensa": 15, "bombazo": 12}
PAGA = {"ventaja": "cuota", "compensa": "cuota", "bombazo": "mejor"}     # a qué cuota se cuenta cada uno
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
        "bono": picks["bono"].round(4) if "bono" in picks else np.nan, "cierre": np.nan}).reset_index(drop=True)
    r = leer(ruta)
    n = _dobles_nuevas(r, n)
    r = n if r.empty else pd.concat([r, n], ignore_index=True)
    r = r.drop_duplicates(ID, keep="first")
    viejos = r["apuntado"] != ahora
    puesto = r.groupby(["fecha", "nivel"]).cumcount()
    r = r[viejos | (puesto < r["nivel"].map(CUPO).fillna(cupo))].reset_index(drop=True)
    guardar(ruta, r)
    return r


def liquidar(ruta: Path, hist: pd.DataFrame) -> pd.DataFrame:
    """Pone acierto (1) o fallo (0) a los pendientes cuyo partido ya se ha jugado."""
    r = leer(ruta)
    pend = r["acierto"].isna() & (r["anulado"] == 0) if len(r) else pd.Series(dtype=bool)
    if not len(r) or not pend.any():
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
            if f["nivel"] in ("ventaja", "doble") and y == 0 and (desc[j] if f["clave"] == "1X2:0" else -desc[j]) >= 2:
                r.loc[i, "oferta"], y = 1, 1.     # ya iba 2 arriba al descanso: Bet365 pagó. Si fue en la 2ª parte no hay forma de saberlo y cuenta como fallo
            r.loc[i, "acierto"] = y
            if f["nivel"] in ("ventaja", "doble"):
                r.loc[i, "cierre"] = round(float(fin[j, 0 if f["clave"] == "1X2:0" else 2] + f["bono"]), 4)
        elif f["fecha"] < limite:     # aplazado, suspendido o sin ese dato: ni acierto ni fallo
            r.loc[i, "anulado"] = 1
    guardar(ruta, r)
    return r


def guardar(ruta: Path, r: pd.DataFrame) -> None:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    r.to_csv(tmp, index=False)
    tmp.replace(ruta)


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
    r = r[r["nivel"] != "doble"] if len(r) else r     # sus apuestas ya cuentan sueltas: aquí irían repetidas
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
