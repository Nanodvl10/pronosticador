"""Historial de lo pronosticado: se apunta antes del partido y se liquida después. Nada se borra."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .mercados import Mercado, acierto, resultados

COLS = ["fecha", "div", "local", "visitante", "categoria", "clave", "cara", "apuesta", "prob", "cuota", "apuntado", "acierto", "anulado", "nivel", "mejor", "casa"]
ID = ["fecha", "div", "local", "visitante", "clave", "cara", "nivel"]
CUPO = {"ventaja": 40, "compensa": 15, "bombazo": 12}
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
    return r


def apuntar(ruta: Path, picks: pd.DataFrame, ahora: str, cupo=10) -> pd.DataFrame:
    """Añade pronósticos nuevos. Si ya estaba apuntado, se respeta la probabilidad original.

    El cupo es por día y nivel: aunque el ranking cambie entre una actualización y otra,
    cuentan los primeros. Así el historial no se llena de cambios de opinión."""
    n = pd.DataFrame({
        "fecha": picks["Fecha"].dt.strftime("%Y-%m-%d"), "div": picks["Div"], "local": picks["Local"], "visitante": picks["Visitante"],
        "categoria": picks["categoria"], "clave": picks["clave"], "cara": picks["cara"],
        "apuesta": [t.replace("{L}", a).replace("{V}", b) for t, a, b in zip(picks["plantilla"], picks["Local"], picks["Visitante"])],
        "prob": picks["p"].round(4), "cuota": picks["cuota"], "apuntado": ahora, "acierto": np.nan, "anulado": 0,
        "nivel": picks["nivel"], "mejor": picks["cuota_max"], "casa": picks["casa"]})
    r = leer(ruta)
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
    for i in r.index[pend]:
        f = r.loc[i]
        j = pos.get((f["fecha"], f["div"], f["local"], f["visitante"]))
        y = np.nan if j is None else acierto(Mercado(f["clave"], f["categoria"], ""), *res)[j]
        if not np.isnan(y):
            y = y if f["cara"] == 1 else 1 - y
            if f["nivel"] == "ventaja" and (desc[j] if f["clave"] == "1X2:0" else -desc[j]) >= 2:
                y = 1.     # ya iba 2 arriba al descanso: Bet365 pagó. Si fue en la 2ª parte no hay forma de saberlo y cuenta como fallo
            r.loc[i, "acierto"] = y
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


def resumen(r: pd.DataFrame, recientes=80) -> dict:
    """Aciertos reales frente a lo prometido. Una categoría pasa a "observación" si falla
    más de lo que la mala suerte puede explicar (2,5 desviaciones típicas)."""
    h = r[r["acierto"].notna()] if len(r) else r
    esp = r[r["acierto"].isna() & (r["anulado"] == 0)] if len(r) else r
    pend = {"pendientes": int(len(esp)), "espera": _lista(esp.sort_values(["fecha", "prob"], ascending=[True, False], kind="stable").head(recientes * 2))}
    if not len(h):
        return {"n": 0, **pend}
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
    ult = h.sort_values(["fecha", "prob"], ascending=False, kind="stable").head(recientes)
    return {"n": int(len(h)), **pend, "aciertos": int(h["acierto"].sum()), "dicho": round(float(h["prob"].mean()), 4),
            "desde": h["fecha"].min(), "categorias": cats, "niveles": niv,
            "ultimos": _lista(ult)}
