"""Fuerza de cada equipo en cada estadística, actualizada partido a partido.

Para cada estadística (goles, córners, tarjetas...) cada equipo tiene un "ataque" (cuánto genera)
y una "defensa" (cuánto concede), en escala logarítmica y relativos a su liga:

    esperado_local = media_local_liga * exp(ataque_local + defensa_visitante)

Tras cada partido se corrige con el error cometido. Como la predicción de un día se calcula ANTES
de ver sus resultados, es imposible que se cuele información del futuro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ligas import nivel, pais

# G goles · H1 goles 1ª parte · S tiros · T tiros a puerta · C córners · F faltas · K tarjetas
STATS = ["G", "H1", "S", "T", "C", "F", "K"]
MEDIA0 = {"G": (1.5, 1.2), "H1": (.67, .52), "S": (13., 10.7), "T": (4.7, 3.9), "C": (5.4, 4.5), "F": (11.5, 11.8), "K": (1.9, 2.2)}
# (paso rápido, paso lento) y salto al cambiar de categoría; ajustados solo con partidos anteriores a 2018
PASOS = {"G": (.035, .015), "H1": (.020, .008), "S": (.070, .035), "T": (.060, .025),
         "C": (.040, .015), "F": (.060, .025), "K": (.035, .012)}
SALTO = {"G": .30, "H1": .25, "S": .15, "T": .20, "C": .10, "F": .0, "K": .0}
ENCOGE = 0.85  # tras el parón de verano se acerca a la media de la liga


def _resultados(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    k_h, k_a = df["YH"] + df["RH"], df["YA"] + df["RA"]
    h = np.column_stack([df["GH"], df["H1H"], df["SH"], df["TH"], df["CH"], df["FH"], k_h]).astype(float)
    a = np.column_stack([df["GA"], df["H1A"], df["SA"], df["TA"], df["CA"], df["FA"], k_a]).astype(float)
    return h, a


def calcular(df: pd.DataFrame, pasos=PASOS, salto=SALTO, encoge=ENCOGE) -> pd.DataFrame:
    """Devuelve, para cada fila de df (ordenado por fecha), lo esperado antes del partido."""
    if not df["Fecha"].is_monotonic_increasing:
        raise ValueError("los partidos deben ir ordenados por fecha")
    n, m = len(df), len(STATS)
    K = 2 * m  # cada estadística con memoria corta y larga
    paso = np.array([pasos[s][0] for s in STATS] + [pasos[s][1] for s in STATS])
    dsalto = np.array([salto[s] for s in STATS] * 2)
    yh, ya = _resultados(df)
    yh, ya = np.hstack([yh, yh]), np.hstack([ya, ya])

    paises = df["Div"].map(pais)
    claves = pd.concat([paises + "|" + df["Local"], paises + "|" + df["Visitante"]], ignore_index=True)
    cod, _ = pd.factorize(claves)
    ih, ia = cod[:n], cod[n:]
    div, nombres = pd.factorize(df["Div"])
    niv = np.array([nivel(x) for x in nombres])
    ne, nd = cod.max() + 1, len(nombres)

    A, D = np.zeros((ne, K)), np.zeros((ne, K))
    mh = np.tile([MEDIA0[s][0] for s in STATS] * 2, (nd, 1)).astype(float)
    ma = np.tile([MEDIA0[s][1] for s in STATS] * 2, (nd, 1)).astype(float)
    vistos = np.zeros((nd, K))
    ult = np.full(ne, -10**6)          # día del último partido
    jug = np.zeros(ne)                 # partidos jugados (cuánto nos fiamos)
    udiv = np.full(ne, -1)
    encogido = np.full(ne, -1)         # último parón ya aplicado (para no repetirlo si hay varios partidos pendientes)
    dia = (df["Fecha"].to_numpy().astype("datetime64[D]").astype(np.int64))

    LH, LA = np.empty((n, K)), np.empty((n, K))
    MH, MA = np.empty((n, m)), np.empty((n, m))
    DH, DA, NH, NA = (np.empty(n) for _ in range(4))
    cortes = np.flatnonzero(np.r_[True, dia[1:] != dia[:-1], True])
    for b, e in zip(cortes[:-1], cortes[1:]):
        h, a, d, hoy = ih[b:e], ia[b:e], div[b:e], dia[b]
        for t in (h, a):
            # cambio de categoría: el que sube rinde peor relativo a su nueva liga; el que baja, mejor
            pv = udiv[t]
            camb = (pv >= 0) & (pv != d)
            if camb.any():
                delta = (niv[pv[camb]] - niv[d[camb]])[:, None] * dsalto
                A[t[camb]] -= delta
                D[t[camb]] += delta
            par = (hoy - ult[t] > 45) & (jug[t] > 0) & (encogido[t] != ult[t])
            if par.any():
                A[t[par]] *= encoge
                D[t[par]] *= encoge
                encogido[t[par]] = ult[t[par]]
            udiv[t] = d
        lh = mh[d] * np.exp(np.clip(A[h] + D[a], -1.6, 1.6))
        la = ma[d] * np.exp(np.clip(A[a] + D[h], -1.6, 1.6))
        LH[b:e], LA[b:e] = lh, la
        MH[b:e], MA[b:e] = mh[d][:, :m], ma[d][:, :m]
        DH[b:e], DA[b:e] = np.minimum(hoy - ult[h], 30), np.minimum(hoy - ult[a], 30)
        NH[b:e], NA[b:e] = jug[h], jug[a]

        eh, ea = yh[b:e] - lh, ya[b:e] - la
        ok = ~(np.isnan(eh) | np.isnan(ea))
        if ok.any():
            rh = np.where(ok, eh / mh[d], 0.) * paso
            ra = np.where(ok, ea / ma[d], 0.) * paso
            A[h] += rh; D[a] += rh
            A[a] += ra; D[h] += ra
            fh = np.where(ok, yh[b:e] / lh, 0.); fa = np.where(ok, ya[b:e] / la, 0.)
            for q in np.unique(d):
                s = d == q
                c = ok[s].sum(0)
                vistos[q] += c
                w = np.minimum(c * np.maximum(.004, 1 / (vistos[q] + 20)), .5)
                c1 = np.maximum(c, 1)
                mh[q] *= np.where(c > 0, 1 + w * (fh[s].sum(0) / c1 - 1), 1)
                ma[q] *= np.where(c > 0, 1 + w * (fa[s].sum(0) / c1 - 1), 1)
        jugado = ok[:, 0]
        ult[h[jugado]] = hoy; ult[a[jugado]] = hoy
        jug[h[jugado]] += 1; jug[a[jugado]] += 1

    out = {}
    for j, s in enumerate(STATS):
        out[f"{s}h_c"], out[f"{s}a_c"] = LH[:, j], LA[:, j]
        out[f"{s}h_l"], out[f"{s}a_l"] = LH[:, m + j], LA[:, m + j]
        out[f"{s}h_m"], out[f"{s}a_m"] = MH[:, j], MA[:, j]
    out |= {"desc_h": DH, "desc_a": DA, "exp_h": NH, "exp_a": NA}
    return pd.DataFrame(out, index=df.index)


def severidad(df: pd.DataFrame, r: pd.DataFrame, previo=45., olvido=.985) -> pd.DataFrame:
    """Cuántas tarjetas saca cada árbitro respecto a las esperadas para los equipos que le tocan.

    0 = normal; 0,1 = un 10 % más. Con pocos partidos se queda cerca de 0. Usa solo lo anterior a cada día.
    """
    n = len(df)
    total = (df["YH"] + df["YA"] + df["RH"] + df["RA"]).to_numpy(float)
    esp = (r["Kh_l"] + r["Ka_l"]).to_numpy(float)
    con = (df["Arbitro"] != "").to_numpy()
    cod, nombres = pd.factorize(df["Div"].map(pais) + "|" + df["Arbitro"])
    act, exp_, jug = np.zeros(len(nombres)), np.zeros(len(nombres)), np.zeros(len(nombres))
    sev, exper = np.full(n, np.nan), np.zeros(n)
    dia = df["Fecha"].to_numpy().astype("datetime64[D]").astype(np.int64)
    cortes = np.flatnonzero(np.r_[True, dia[1:] != dia[:-1], True])
    for b, e in zip(cortes[:-1], cortes[1:]):
        k = np.arange(b, e)[con[b:e]]
        c = cod[k]
        sev[k] = np.log((act[c] + previo) / (exp_[c] + previo))
        exper[k] = jug[c]
        k = k[~np.isnan(total[k])]
        for i in k:
            q = cod[i]
            act[q], exp_[q], jug[q] = act[q] * olvido + total[i], exp_[q] * olvido + esp[i], jug[q] + 1
    return pd.DataFrame({"arb": sev, "arb_n": exper}, index=df.index)
