"""De las valoraciones a las medias esperadas de cada estadística en cada partido.

Un modelo de árboles (Poisson) por estadística combina valoraciones de corto y largo plazo,
nivel de la liga, descanso y, si existen, los goles que descuenta el mercado.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import ratings
from .cuotas import goles_implicitos, sin_margen
from .ligas import nivel

OBJETIVOS = ["G", "H1", "T", "C", "K"]
_COL = {"G": ("GH", "GA"), "H1": ("H1H", "H1A"), "T": ("TH", "TA"), "C": ("CH", "CA")}


def reales(df: pd.DataFrame, s: str) -> tuple[np.ndarray, np.ndarray]:
    if s == "K":
        return (df["YH"] + df["RH"]).to_numpy(float), (df["YA"] + df["RA"]).to_numpy(float)
    h, a = _COL[s]
    return df[h].to_numpy(float), df[a].to_numpy(float)


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Añade a los partidos lo que se sabía de ellos ANTES de jugarse."""
    r = ratings.calcular(df)
    p = sin_margen(df["O1"], df["OX"], df["O2"])
    q = sin_margen(df["O25"], df["U25"])
    r["mp1"], r["mpX"], r["mp2"] = p.T
    r["mp25"] = q[:, 0]
    tot = (r["Gh_l"] + r["Ga_l"]).to_numpy()
    r["mGh"], r["mGa"] = goles_implicitos(p[:, 0], p[:, 2], q[:, 0], tot)
    r["nivel"] = df["Div"].map(nivel).astype(float)
    mes = df["Fecha"].dt.month
    r["avance"] = ((mes - 7) % 12).astype(float)
    return pd.concat([df, r], axis=1)


def _matriz(x: pd.DataFrame, mercado: bool) -> np.ndarray:
    """Dos filas por partido: la del local y la del visitante, vistas desde cada equipo."""
    lados = []
    for yo, el, loc in (("h", "a", 1.), ("a", "h", 0.)):
        c = []
        for s in ratings.STATS:
            med = np.log(x[f"{s}{yo}_m"])
            c += [np.log(x[f"{s}{yo}_c"]) - med, np.log(x[f"{s}{yo}_l"]) - med,
                  np.log(x[f"{s}{el}_l"]) - np.log(x[f"{s}{el}_m"]), med]
        c += [x[f"desc_{yo}"], x[f"desc_{el}"], np.minimum(x[f"exp_{yo}"], 60), np.minimum(x[f"exp_{el}"], 60),
              x["nivel"], x["avance"], np.full(len(x), loc)]
        if mercado:
            mio, suyo = x["mG" + yo], x["mG" + el]
            c += [np.log(mio), np.log(suyo), np.log(mio) - np.log(suyo), mio + suyo]
        lados.append(np.column_stack([np.asarray(z, float) for z in c]))
    return np.vstack(lados)


@dataclass
class Modelo:
    """Predice la media esperada de cada equipo en cada estadística."""
    mercado: bool = True
    objetivos: list[str] = field(default_factory=lambda: list(OBJETIVOS))
    modelos: dict = field(default_factory=dict)

    def entrenar(self, x: pd.DataFrame) -> "Modelo":
        hoy = x["Fecha"].max()
        X = _matriz(x, self.mercado)
        edad = (hoy - x["Fecha"]).dt.days.to_numpy() / 365.25
        peso = np.tile(.5 ** (edad / 5), 2)          # lo de hace 5 años pesa la mitad
        for s in self.objetivos:
            h, a = reales(x, s)
            y = np.r_[h, a]
            base = np.r_[x[f"{s}h_l"], x[f"{s}a_l"]]
            ok = ~np.isnan(y) & (np.tile(np.minimum(x["exp_h"], x["exp_a"]) >= 5, 2))
            # Aprende la corrección sobre la valoración, no la media desde cero
            g = HistGradientBoostingRegressor(loss="poisson", learning_rate=.04, max_iter=220, max_leaf_nodes=12,
                                              min_samples_leaf=400, l2_regularization=20, max_bins=128, random_state=7)
            g.fit(X[ok], y[ok] / base[ok], sample_weight=peso[ok] * base[ok])
            self.modelos[s] = g
        return self

    def predecir(self, x: pd.DataFrame) -> pd.DataFrame:
        X, n, out = _matriz(x, self.mercado), len(x), {}
        for s, g in self.modelos.items():
            l = g.predict(X) * np.r_[x[f"{s}h_l"], x[f"{s}a_l"]]
            out[f"L{s}h"], out[f"L{s}a"] = l[:n], l[n:]
        return pd.DataFrame(out, index=x.index)
