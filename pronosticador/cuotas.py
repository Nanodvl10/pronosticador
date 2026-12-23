"""Todo lo relativo a cuotas: quitar el margen de la casa y traducirlas a goles esperados."""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

MAXG = 12
_k = np.arange(MAXG + 1)
_lf = gammaln(_k + 1)


def sin_margen(*cuotas) -> np.ndarray:
    """Probabilidades sin margen (método de potencia). NaN donde falte alguna cuota.

    Busca c tal que la suma de (1/cuota)^c sea 1. Corrige que las casas carguen más margen
    en los resultados improbables, cosa que repartirlo a partes iguales no hace.
    """
    q = 1 / np.column_stack([np.asarray(c, float) for c in cuotas])
    ok = ~np.isnan(q).any(1)
    p = np.full_like(q, np.nan)
    if ok.any():
        lq = np.log(q[ok])
        lo, hi = np.full(ok.sum(), .5), np.full(ok.sum(), 3.)
        for _ in range(45):
            c = (lo + hi) / 2
            alto = np.exp(lq * c[:, None]).sum(1) > 1
            lo, hi = np.where(alto, c, lo), np.where(alto, hi, c)
        r = np.exp(lq * c[:, None])
        p[ok] = r / r.sum(1, keepdims=True)
    return p


def poisson(lam) -> np.ndarray:
    lam = np.clip(np.asarray(lam, float), 1e-3, None)[:, None]
    return np.exp(_k * np.log(lam) - lam - _lf)


def goles_implicitos(p1, p2, pover, total_modelo) -> tuple[np.ndarray, np.ndarray]:
    """Goles esperados (local, visitante) que mejor explican el 1X2 y el más/menos 2,5 del mercado.

    Si no hay cuota de goles, el total lo pone el modelo y solo se despeja la diferencia.
    """
    p1, p2, pover = (np.asarray(x, float) for x in (p1, p2, pover))
    tot = np.asarray(total_modelo, float).copy()
    con = ~np.isnan(pover)
    if con.any():
        rejilla = np.linspace(.6, 7, 641)
        pm = 1 - np.exp(-rejilla) * (1 + rejilla + rejilla ** 2 / 2)
        tot[con] = np.interp(pover[con], pm, rejilla)
    lo, hi = np.full(len(p1), -4.), np.full(len(p1), 4.)
    dif = p1 - p2
    for _ in range(30):
        s = (lo + hi) / 2
        a, b = poisson(tot / (1 + np.exp(-s))), poisson(tot / (1 + np.exp(s)))
        cb, ca = np.cumsum(b, 1), np.cumsum(a, 1)
        d = (a[:, 1:] * cb[:, :-1]).sum(1) - (b[:, 1:] * ca[:, :-1]).sum(1)
        alto = d > dif
        hi, lo = np.where(alto, s, hi), np.where(alto, lo, s)
    lh, la = tot / (1 + np.exp(-s)), tot / (1 + np.exp(s))
    falta = np.isnan(dif)
    lh[falta] = la[falta] = np.nan
    return lh, la
