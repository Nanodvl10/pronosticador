"""Prueba a ciegas: cada temporada se predice con un modelo que solo ha visto las anteriores."""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .mercados import CATEGORIAS, Motor
from .modelo import Modelo, preparar
from .ranking import candidatas

log = logging.getLogger(__name__)
DESDE = 2005
VERSION = 2


def temporada(f: pd.Series) -> pd.Series:
    return f.dt.year.where(f.dt.month >= 7, f.dt.year - 1)


def predicciones_ciegas(x: pd.DataFrame, primera: int, ultima: int, avisar=log.info, cache: Path | None = None) -> pd.DataFrame:
    """El modelo que predice una temporada solo depende de las anteriores, que ya no cambian:
    con `cache` se entrena una vez y se reutiliza, y así reentrenar a diario cuesta poco."""
    t, out = temporada(x["Fecha"]), []
    for s in range(primera, ultima + 1):
        te = x[t == s]
        if te.empty:
            continue
        previas = x[(t < s) & (t >= DESDE)]
        firma, mod = (VERSION, sklearn.__version__, s, len(previas)), None
        f = Path(cache) / f"ciego_{s}.joblib" if cache else None
        if f and f.exists():
            try:
                guardada, mod = joblib.load(f)
                mod = mod if guardada == firma else None
            except Exception as e:
                log.warning("Copia ilegible de %s (%s): se rehace", f.name, e)
        if mod is None:
            mod = Modelo().entrenar(previas)
            avisar(f"temporada {s}/{s + 1}: {len(te)} partidos")
            if f:
                f.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump((firma, mod), f, compress=3)
        out.append(mod.predecir(te))
    return pd.concat(out)


def ejecutar(x: pd.DataFrame, l: pd.DataFrame, evaluar_desde: int) -> pd.DataFrame:
    """Candidatas de todas las temporadas evaluadas, calibradas solo con temporadas anteriores."""
    x = x.loc[l.index]
    t, out, salto = temporada(x["Fecha"]), [], 0
    for s in range(evaluar_desde, int(t.max()) + 1):
        a, te = t < s, t == s
        if not te.any():
            continue
        motor = Motor().ajustar(x[a], l[a])
        f = candidatas(x[te], l[te], motor, x[a], con_resultado=True)
        f["i"] += salto
        salto += int(te.sum())
        f["temporada"] = s
        out.append(f)
    return pd.concat(out, ignore_index=True)


def calibracion(f: pd.DataFrame, cortes=(.5, .55, .6, .65, .7, .75, .8, .85, .9, 1.)) -> pd.DataFrame:
    g = f[f["ok"].notna() & (f["p"] >= cortes[0])]
    b = pd.cut(g["p"], cortes, right=False)
    return g.groupby(b, observed=True).agg(n=("ok", "size"), dicho=("p", "mean"), real=("ok", "mean")).reset_index(names="tramo")


def error_calibracion(f: pd.DataFrame, k=20) -> float:
    g = f[f["ok"].notna()]
    q = g.groupby(np.minimum((g["p"] * k).astype(int), k - 1)).agg(n=("ok", "size"), p=("p", "mean"), r=("ok", "mean"))
    return float((q["n"] * (q["p"] - q["r"]).abs()).sum() / q["n"].sum())


def por_categoria(f: pd.DataFrame, top: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for c in CATEGORIAS:
        g = f[(f["categoria"] == c) & (f["cara"] == 1) & f["ok"].notna()]
        if g.empty:
            continue
        base = g.groupby("clave")["ok"].transform("mean")
        mejora = 1 - ((g["p"] - g["ok"]) ** 2).mean() / ((base - g["ok"]) ** 2).mean()
        t = top[(top["categoria"] == c) & top["ok"].notna()]
        filas.append({"categoria": c, "partidos": g["i"].nunique(), "error_cal": error_calibracion(g), "mejora_brier": mejora,
                      "top_n": len(t), "top_dicho": t["p"].mean(), "top_real": t["ok"].mean()})
    return pd.DataFrame(filas)


def rentabilidad(g: pd.DataFrame, col="cuota") -> dict:
    """Una unidad a cada apuesta. ± es el margen de error al 95 %."""
    g = g[g["ok"].notna() & g[col].notna()]
    if g.empty:
        return {"n": 0, "roi": float("nan"), "err": float("nan"), "acierto": float("nan"), "cuota": float("nan")}
    b = g["ok"] * g[col] - 1
    return {"n": len(g), "roi": b.mean(), "err": 1.96 * b.std() / np.sqrt(len(g)), "acierto": g["ok"].mean(), "cuota": g[col].mean()}
