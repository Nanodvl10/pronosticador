"""Lo que el precio no tiene bien puesto: quién remata más y quién lleva goles de más o de menos para lo que remata.

Se probaron 17 factores en 350.000 apuestas a ganador de 22 divisiones (2012-2026), siempre con el precio de las casas ya puesto. Forma, tabla,
goles, campo, enfrentamientos, descanso y calidad de los rivales no añaden nada o van al revés: el precio ya los lleva, y de más. Los remates sí
(z = 7,6), los tiros a puerta (6,1) y la suerte, que son los goles que no explican los tiros (-5,8). En las dos mitades del periodo y también
contra el precio final (4,1; 3,2 y -4,5). La tabla entera está en el README, «Los factores».
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ligas import pais

N, MINIMO = 10, 5                       # partidos que se miran y los que hacen falta para opinar
POR_TIRO = .3                           # goles que salen de cada tiro a puerta
# Regresión con el precio dado: (peso, desviación típica) de la diferencia entre los dos equipos. Entrenada siempre con el pasado mejora el 1X2 un 0,034 % (z = 3,6)
PESOS = {"remates": (.0392, 5.331), "tiros": (.0046, 2.348), "suerte": (-.0307, .693)}
SESGO = -.0138
DATOS = ["pt", "gf", "gc", "sf", "sc", "tf", "tc"]


def ultimos(x: pd.DataFrame, hist: pd.DataFrame, n=N) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Las medias por partido de los últimos n de cada local y de cada visitante, jugasen donde jugasen: puntos, goles, remates y tiros a puerta, a favor y en contra."""
    if x.empty:
        return pd.DataFrame(columns=DATOS), pd.DataFrame(columns=DATOS)
    pp = x["Div"].map(pais)
    quienes = {(p, e) for p, a, b in zip(pp, x["Local"], x["Visitante"]) for e in (a, b)}
    h = hist[(hist["Fecha"] >= x["Fecha"].min() - pd.Timedelta(days=300)) & hist["GH"].notna()].sort_values("Fecha", kind="stable")
    d = np.sign(h["GH"] - h["GA"]).to_numpy()
    c = lambda s, k: h[k + s].to_numpy(float)
    lados = [pd.DataFrame({"p": h["Div"].map(pais).to_numpy(), "e": h[eq].to_numpy(), "F": h["Fecha"].to_numpy(), "pt": np.select([s * d > 0, d == 0], [3., 1.], 0.),
                           "gf": c(y, "G"), "gc": c(o, "G"), "sf": c(y, "S"), "sc": c(o, "S"), "tf": c(y, "T"), "tc": c(o, "T")}) for eq, y, o, s in (("Local", "H", "A", 1), ("Visitante", "A", "H", -1))]
    t = pd.concat(lados).sort_values("F", kind="stable")
    t = t[[k in quienes for k in zip(t["p"], t["e"])]]
    suyos = {k: (g["F"].to_numpy(), g[DATOS].to_numpy(float)) for k, g in t.groupby(["p", "e"])}

    def media(p, e, dia):
        f, v = suyos.get((p, e), (np.array([], "datetime64[ns]"), np.empty((0, len(DATOS)))))
        v = v[:np.searchsorted(f, np.datetime64(dia))][-n:]
        if len(v) < MINIMO:
            return [np.nan] * len(DATOS)
        return [np.nanmean(q) if np.isfinite(q).sum() >= MINIMO else np.nan for q in v.T]
    return tuple(pd.DataFrame([media(p, e, f) for p, e, f in zip(pp, x[c], x["Fecha"])], columns=DATOS) for c in ("Local", "Visitante"))


def suerte(u: pd.DataFrame) -> pd.Series:
    """Diferencia de goles por partido que no explican los tiros a puerta. En positivo, lleva más de lo que ha hecho."""
    return (u["gf"] - u["gc"]) - POR_TIRO * (u["tf"] - u["tc"])


def corregir(p: np.ndarray, x: pd.DataFrame, hist: pd.DataFrame, donde) -> np.ndarray:
    """Las probabilidades de ganar del local y del visitante (columnas 0 y 1) con lo que añaden los remates. Donde no hay datos, igual que estaban."""
    a, b = ultimos(x, hist)
    z = {"remates": (a["sf"] - a["sc"]) - (b["sf"] - b["sc"]), "tiros": (a["tf"] - a["tc"]) - (b["tf"] - b["tc"]), "suerte": suerte(a) - suerte(b)}
    e = sum(w * (z[k] / s).clip(-4, 4) for k, (w, s) in PESOS.items()).to_numpy(float) if len(x) else np.zeros(0)
    si = np.isfinite(e) & x["Div"].isin(donde).to_numpy()
    out = p.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        for c, s in ((0, 1), (1, -1)):
            l = np.log(p[:, c] / (1 - p[:, c])) + SESGO + s * e
            out[:, c] = np.where(si, 1 / (1 + np.exp(-l)), p[:, c])
    return out
