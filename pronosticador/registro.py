"""Historial de lo pronosticado: se apunta antes del partido y se liquida después. Nada se borra."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .mercados import Mercado, acierto, resultados

COLS = ["fecha", "div", "local", "visitante", "categoria", "clave", "cara", "apuesta", "prob", "cuota", "apuntado", "acierto"]
ID = ["fecha", "div", "local", "visitante", "clave", "cara"]


def leer(ruta: Path) -> pd.DataFrame:
    return pd.read_csv(ruta) if Path(ruta).exists() else pd.DataFrame(columns=COLS)


def apuntar(ruta: Path, picks: pd.DataFrame, ahora: str) -> pd.DataFrame:
    """Añade pronósticos nuevos. Si ya estaba apuntado, se respeta la probabilidad original."""
    n = pd.DataFrame({
        "fecha": picks["Fecha"].dt.strftime("%Y-%m-%d"), "div": picks["Div"], "local": picks["Local"], "visitante": picks["Visitante"],
        "categoria": picks["categoria"], "clave": picks["clave"], "cara": picks["cara"],
        "apuesta": [t.replace("{L}", a).replace("{V}", b) for t, a, b in zip(picks["plantilla"], picks["Local"], picks["Visitante"])],
        "prob": picks["p"].round(4), "cuota": picks["cuota"], "apuntado": ahora, "acierto": np.nan})
    r = leer(ruta)
    r = n if r.empty else pd.concat([r, n], ignore_index=True)
    r = r.drop_duplicates(ID, keep="first")
    guardar(ruta, r)
    return r


def liquidar(ruta: Path, hist: pd.DataFrame) -> pd.DataFrame:
    """Pone acierto (1) o fallo (0) a los pendientes cuyo partido ya se ha jugado."""
    r = leer(ruta)
    pend = r["acierto"].isna() if len(r) else pd.Series(dtype=bool)
    if not len(r) or not pend.any():
        return r
    h = hist[hist["Fecha"] >= pd.Timestamp(r.loc[pend, "fecha"].min())].reset_index(drop=True)
    pos = {k: i for i, k in enumerate(zip(h["Fecha"].dt.strftime("%Y-%m-%d"), h["Div"], h["Local"], h["Visitante"]))}
    res = resultados(h)
    for i in r.index[pend]:
        f = r.loc[i]
        j = pos.get((f["fecha"], f["div"], f["local"], f["visitante"]))
        if j is None:
            continue
        y = acierto(Mercado(f["clave"], f["categoria"], ""), *res)[j]
        if not np.isnan(y):
            r.loc[i, "acierto"] = y if f["cara"] == 1 else 1 - y
    guardar(ruta, r)
    return r


def guardar(ruta: Path, r: pd.DataFrame) -> None:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    r.to_csv(tmp, index=False)
    tmp.replace(ruta)


MIN_VIGILAR = 60


def resumen(r: pd.DataFrame, recientes=80) -> dict:
    """Aciertos reales frente a lo prometido. Una categoría pasa a "observación" si falla
    más de lo que la mala suerte puede explicar (2,5 desviaciones típicas)."""
    h = r[r["acierto"].notna()] if len(r) else r
    pend = int(len(r) - len(h))
    if not len(h):
        return {"n": 0, "pendientes": pend}
    cats = []
    for c, g in h.groupby("categoria"):
        z = (g["acierto"].sum() - g["prob"].sum()) / np.sqrt((g["prob"] * (1 - g["prob"])).sum())
        cats.append({"c": c, "n": int(len(g)), "real": round(float(g["acierto"].mean()), 4), "dicho": round(float(g["prob"].mean()), 4),
                     "observar": bool(len(g) >= MIN_VIGILAR and z < -2.5)})
    ult = h.sort_values(["fecha", "prob"], ascending=False, kind="stable").head(recientes)
    return {"n": int(len(h)), "pendientes": pend, "aciertos": int(h["acierto"].sum()), "dicho": round(float(h["prob"].mean()), 4),
            "desde": h["fecha"].min(), "categorias": cats,
            "ultimos": [{"f": u.fecha, "a": str(u.apuesta).replace(".5", ",5"), "m": f"{u.local} - {u.visitante}", "p": round(float(u.prob), 4), "ok": int(u.acierto)}
                        for u in ult.itertuples()]}
