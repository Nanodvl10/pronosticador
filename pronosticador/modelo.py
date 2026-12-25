"""De las valoraciones a las medias esperadas de cada estadística en cada partido.

Un modelo de árboles (Poisson) por estadística combina valoraciones de corto y largo plazo,
nivel de la liga, descanso y, si existen, los goles que descuenta el mercado.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor

from . import ratings
from .cuotas import goles_implicitos, sin_margen
from .ligas import nivel

OBJETIVOS = ["G", "H1", "S", "T", "C", "K"]
_COL = {"G": ("GH", "GA"), "H1": ("H1H", "H1A"), "S": ("SH", "SA"), "T": ("TH", "TA"), "C": ("CH", "CA")}


def reales(df: pd.DataFrame, s: str) -> tuple[np.ndarray, np.ndarray]:
    if s == "K":
        return (df["YH"] + df["RH"]).to_numpy(float), (df["YA"] + df["RA"]).to_numpy(float)
    h, a = _COL[s]
    return df[h].to_numpy(float), df[a].to_numpy(float)


def _consenso(df, media, casa):
    """Probabilidad según la media de casas; si falta, según una sola."""
    p, q = sin_margen(*(df[c] for c in media)), sin_margen(*(df[c] for c in casa))
    return np.where(np.isnan(p), q, p)


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Añade a los partidos lo que se sabía de ellos ANTES de jugarse."""
    r = ratings.calcular(df)
    r = pd.concat([r, ratings.severidad(df, r)], axis=1)
    # La media de muchas casas acierta algo más que una sola (comprobado a ciegas)
    p = _consenso(df, ["P1", "PX", "P2"], ["O1", "OX", "O2"])
    q = _consenso(df, ["PO25", "PU25"], ["O25", "U25"])
    r["mp1"], r["mpX"], r["mp2"] = p.T
    r["mp25"] = q[:, 0]
    tot = (r["Gh_l"] + r["Ga_l"]).to_numpy()
    r["mGh"], r["mGa"] = goles_implicitos(p[:, 0], p[:, 2], q[:, 0], tot)
    r["nivel"] = df["Div"].map(nivel).astype(float)
    mes = df["Fecha"].dt.month
    r["avance"] = ((mes - 7) % 12).astype(float)
    return pd.concat([df, r], axis=1)


def _matriz(x: pd.DataFrame, mercado: bool, arbitro=False) -> np.ndarray:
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
        if arbitro:
            c += [x["arb"], x["arb_n"]]
        lados.append(np.column_stack([np.asarray(z, float) for z in c]))
    return np.vstack(lados)


PESO_LINEAL = .7     # elegido con 2018-2022 y confirmado con 2023-2026


class Lineal:
    """Regresión de Poisson. Es más simple que los árboles y se equivoca en cosas distintas: juntos aciertan más."""

    def _z(self, X):
        Z = np.clip((X - self.mu) / self.sd, -6, 6)
        return np.hstack([np.nan_to_num(Z), np.isnan(X[:, self.huecos]).astype(float)])

    def fit(self, X, y, sample_weight):
        vacias = np.isnan(X).all(0)
        X = np.where(vacias, 0., X)
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0)
        self.sd[self.sd < 1e-9] = 1.
        self.huecos = np.flatnonzero(np.isnan(X).any(0))
        self.g = PoissonRegressor(alpha=1e-4, max_iter=300).fit(self._z(X), y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return np.clip(self.g.predict(self._z(X)), .3, 3.)


@dataclass
class Modelo:
    """Predice la media esperada de cada equipo en cada estadística."""
    mercado: bool = True
    arbitro: bool = True
    objetivos: list[str] = field(default_factory=lambda: list(OBJETIVOS))
    modelos: dict = field(default_factory=dict)

    def _x(self, x):
        """El árbitro solo se le enseña al modelo de tarjetas."""
        normal = _matriz(x, self.mercado)
        tarj = _matriz(x, self.mercado, True) if self.arbitro and "K" in self.objetivos else normal
        return lambda s: tarj if s == "K" else normal

    def entrenar(self, x: pd.DataFrame) -> "Modelo":
        hoy = x["Fecha"].max()
        Xs = self._x(x)
        edad = (hoy - x["Fecha"]).dt.days.to_numpy() / 365.25
        peso = np.tile(.5 ** (edad / 5), 2)          # lo de hace 5 años pesa la mitad
        for s in self.objetivos:
            X = Xs(s)
            h, a = reales(x, s)
            y = np.r_[h, a]
            base = np.r_[x[f"{s}h_l"], x[f"{s}a_l"]]
            ok = ~np.isnan(y) & (np.tile(np.minimum(x["exp_h"], x["exp_a"]) >= 5, 2))
            # Aprende la corrección sobre la valoración, no la media desde cero
            g = HistGradientBoostingRegressor(loss="poisson", learning_rate=.04, max_iter=220, max_leaf_nodes=12,
                                              min_samples_leaf=400, l2_regularization=20, max_bins=128, random_state=7)
            Z = X[ok]
            Z[:, np.isnan(Z).all(0)] = 0          # un dato que nadie publica no aporta nada, pero tampoco debe romper
            g.fit(Z, y[ok] / base[ok], sample_weight=peso[ok] * base[ok])
            self.modelos[s] = (g, Lineal().fit(X[ok], y[ok] / base[ok], peso[ok] * base[ok]))
        return self

    def predecir(self, x: pd.DataFrame) -> pd.DataFrame:
        Xs, n, out = self._x(x), len(x), {}
        for s, (g, lin) in self.modelos.items():
            X = Xs(s)
            l = g.predict(X) ** (1 - PESO_LINEAL) * lin.predict(X) ** PESO_LINEAL * np.r_[x[f"{s}h_l"], x[f"{s}a_l"]]
            out[f"L{s}h"], out[f"L{s}a"] = l[:n], l[n:]
        return pd.DataFrame(out, index=x.index)
