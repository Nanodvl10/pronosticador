"""Pago anticipado de Bet365: si tu equipo se pone 2 goles arriba, la apuesta al ganador se paga aunque luego no gane.

La cuota es la misma que sin oferta, así que cada apuesta vale un poco más de lo que dice el mercado. Aquí se calcula
cuánto: la probabilidad de ir 2 arriba en algún momento y no ganar, minuto a minuto, a partir de los goles que espera el mercado.

Lo que vale cada equipo lo dicen dos referencias (la media de casas y el mercado de intercambio) y se usa la menos optimista:
solo se elige si las dos creen que Bet365 paga de más.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from .cuotas import goles_implicitos, sin_margen
from .factores import corregir

# Las dos fuentes traen la cuota inglesa de Bet365. La de España es igual en la Premier, pero a los favoritos de la Championship les paga menos:
# el 26-12-2026, 1,96 por 2,00, 1,53 por 1,57, 2,20 por 2,25 y 1,81 por 1,85, con el empate y el otro equipo igual. En SP2 no se ha medido: va por prudencia
AQUI = {"E1": .978, "SP2": .978}
LIGAS_OFERTA = ("SP1", "SP2", "E0", "E1", "I1", "D1", "F1")     # las que cubre y de las que tenemos cuotas
COPAS_OFERTA = ("UCL", "UEL", "UEC", "CDR")
HASTA = "2027-06-30"                                              # último día publicado en bet365.es (mirado el 2-1-2027; hasta entonces ponía 31-12-2026)
VENTAJA, CUOTA_MAX, ERRATA = .01, 4., .15
CUOTA_DOBLE, AUMENTO, FUERTE = 2.6, .025, .05     # dobles: cuota máxima de cada una y lo que Bet365 añade a la ganancia ("combinadas aumentadas"). Desde FUERTE se le pone el doble
# Reparto de goles por parte y cuánto cambia el ritmo (local, visitante) según la diferencia en el marcador.
# Medido en 111.000 partidos comparando los goles de la 2ª parte con el marcador al descanso.
PARTE = (.438, .556)
RITMO = {-2: (1.107, 1.019), -1: (1.090, .972), 0: (.968, .974), 1: (.941, 1.096), 2: (.956, 1.100)}
# Las mismas reglas de 2012 a 2026 con las cuotas de Bet365 de entonces. `roi` es lo que pagaron; `fina`, lo que valían según el
# precio final del mercado, que quita casi todo el azar; `tarde`, lo mismo cogiendo la cuota de última hora; `sin`, sin contar la oferta
PRUEBA = {"n": 11869, "desde": "2012-07-01", "dicho": .383, "real": .382, "cuota": 2.90, "fina": {"roi": .033, "err": .002},
          "roi": {"casa": {"n": 11869, "roi": .025, "err": .024}, "sin": {"n": 11869, "roi": -.035, "err": .025}}}
PRUEBA_DOBLES = {"n": 4690, "desde": "2012-07-01", "dicho": .271, "real": .275, "cuota": 4.13, "meses": .51, "roi": {"n": 4690, "roi": .059, "err": .050},
                 "fina": {"roi": .060, "err": .003}, "fuertes": .083, "tarde": .019}
# Las elegidas del día: solo las que más de más se pagan, pocas y sin repetir partido. `temporadas`: acabadas en positivo; `racha`: fallos
# seguidos; `peor`: lo más que se llegó a perder, con 1 € a cada una. Se probaron ocho variantes de la regla y todas valían entre un 6 y un 7,5 %
DIA = {"doble": (.05, 2), "suelta": (.04, 3)}                    # ventaja mínima y cuántas al día
PRUEBA_DIA = {"n": 3451, "desde": "2012-07-01", "cobra": .296, "cuota": 4.00, "temporadas": [13, 15], "racha": 18, "peor": 36,
              "roi": {"roi": .131, "err": .059}, "fina": {"roi": .068, "err": .003}}
# Las del día: victorias de 1,50 a 2,40 que Bet365 paga algo de más y una doble de dos favoritos de los que sobran. `ventaja` mínima y
# cuántas al día. Las sueltas de `DIA` empiezan donde acaban estas, para que ninguna esté en los dos grupos
PROBABLE = {"cuota": (1.45, 2.4), "suelta": (.02, 3)}
CERCA = {"cuota": (1.3, 2.5), "pierde": -.05}      # las que se enseñan aunque no lleguen: a lo que pagan, de cada 100 se pierden como mucho 5
MARGEN = .02                     # lo que tiene que pagar de más una victoria para hacerla: con menos, el propio error se lo come
# Hasta 3 al día en las ligas de la oferta con un 2 % de valor o más. A la cuota publicada (2015-26) y a la FINAL de Bet365, la de justo antes de
# empezar (2019-26), que es la que se encuentra quien apuesta ese día. `fina`: lo que valían según el precio final de todo el mercado
PRUEBA_PROBABLE = {"n": 2720, "desde": "2015-07-01", "cobra": .527, "cuota": 2.00, "temporadas": [9, 12], "racha": 10, "peor": 28, "al_mes": 20, "mes": [.56, 10.9],
                   "roi": {"roi": .037, "err": .038}, "fina": {"roi": .021, "err": .003},
                   "final": {"dias": .42, "n": 1337, "desde": "2019-08-02", "cobra": .537, "cuota": 1.97, "al_mes": 15, "temporadas": [4, 8], "peor": 30, "roi": .037, "err": .053, "fina": .014}}     # ya con la cuota de aquí
# Lo que pasa con esas cuotas hasta el partido (19-nov a 24-dic de 2026, cuotas guardadas a diario): de las `n` que habría elegido, solo `siguen`
# pagando la mínima unas 5 horas antes. Las que mejor pagan son las que Bet365 corrige: bajan un 3,5 % de media y 19 bajaron un 5 % o más
BAJAN = {"n": 34, "siguen": 8, "dias": 35, "fina": -.017}
# El cálculo se queda corto: ir 2 arriba al descanso y no ganar pasó 1.406 veces y salían 1.230 (un 14 % más, ±6; en estas ligas, un 22 % ±10)
CORRECCION = 1.10
_G, _EJE = 9, np.arange(.2, 4.61, .2)


def dos_arriba(lh, la) -> tuple[np.ndarray, np.ndarray]:
    """P(el local va ganando de 2 en algún momento y no gana) y lo mismo para el visitante."""
    lh, la = np.atleast_1d(np.asarray(lh, float)), np.atleast_1d(np.asarray(la, float))
    h, a = np.mgrid[:_G, :_G]
    dif = np.clip(h - a, -2, 2)
    mh, ma = (np.vectorize(lambda k: RITMO[k][j], otypes=[float])(dif)[None, ..., None] for j in (0, 1))
    s = np.zeros((len(lh), _G, _G, 4))                            # último eje: +1 si el local ha ido 2 arriba, +2 si el visitante
    s[:, 0, 0, 0] = 1
    loc, vis = h - a >= 2, a - h >= 2
    for t in range(90):
        r = PARTE[t >= 45] / 45
        u, v = s * (lh[:, None, None, None] * r * mh), s * (la[:, None, None, None] * r * ma)
        s = s - u - v
        s[:, 1:] += u[:, :-1]
        s[:, -1] += u[:, -1]
        s[:, :, 1:] += v[:, :, :-1]
        s[:, :, -1] += v[:, :, -1]
        for w, bit in ((loc, 1), (vis, 2)):
            for k in (0, 3 - bit):
                s[:, w, k + bit] += s[:, w, k]
                s[:, w, k] = 0
    return s[:, h <= a][:, :, [1, 3]].sum((1, 2)), s[:, a <= h][:, :, [2, 3]].sum((1, 2))


@lru_cache(1)
def _tabla():
    a, b = np.meshgrid(_EJE, _EJE, indexing="ij")
    return [RegularGridInterpolator((_EJE, _EJE), z.reshape(a.shape)) for z in dos_arriba(a.ravel(), b.ravel())]


def con_oferta(x: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """Probabilidad de cobrar cada equipo con la oferta: la del mercado sin margen, corregida con los remates, más el pago anticipado. En `a`, lo que han movido los remates."""
    p, fina = sin_margen(x["P1"], x["PX"], x["P2"]), sin_margen(x["N1"], x["NX"], x["N2"])
    p[~x["Div"].isin(LIGAS_OFERTA + COPAS_OFERTA).to_numpy()] = np.nan
    po = sin_margen(x["PO25"], x["PU25"])[:, 0]
    lh, la = goles_implicitos(p[:, 0], p[:, 2], po, np.full(len(x), 2.65))
    ok = ~(np.isnan(lh) | np.isnan(la))
    out = pd.DataFrame(np.nan, index=range(len(x)), columns=["p0", "p2", "b0", "b2", "a0", "a2"])
    pr = np.column_stack([np.minimum(p[:, k], fina[:, k]) for k in (0, 2)])
    pc = corregir(pr, x.reset_index(drop=True), hist, LIGAS_OFERTA)
    if ok.any():
        q = np.clip(np.column_stack([lh, la])[ok], _EJE[0], _EJE[-1])
        for c, k, f in (("0", 0, _tabla()[0]), ("2", 2, _tabla()[1])):
            out.loc[ok, "b" + c] = CORRECCION * f(q)
            out.loc[ok, "p" + c] = pc[ok, k // 2] + out.loc[ok, "b" + c]
            out.loc[ok, "a" + c] = (pc - pr)[ok, k // 2]
    return out


def _compensan(f: pd.DataFrame, minimo: float, tope: float) -> pd.DataFrame:
    g = f[f["p2g"].notna() & f["cuota"].between(1.1, tope)].copy()
    g = g[(g["p2g"] - g["bono"]) * g["cuota"] - 1 < ERRATA]
    g["p"], g["ventaja"], g["nivel"] = g["p2g"], g["p2g"] * g["cuota"] - 1, "ventaja"
    g = g[g["ventaja"] >= minimo].sort_values(["ventaja", "i"], ascending=[False, True], kind="stable")
    return g.drop_duplicates("i")


def con_ventaja(f: pd.DataFrame, n=40) -> pd.DataFrame:
    """Victorias que Bet365 paga por encima de lo que valen contando la oferta. Una por partido."""
    return _compensan(f, VENTAJA, CUOTA_MAX).groupby("Fecha", sort=False).head(n).copy()


def cerca(f: pd.DataFrame, precios: dict, n=8, dias=2) -> list[dict]:
    """Las victorias de favoritos que menos cuestan aunque hoy no lleguen a la mínima: para tenerlas a la vista por si la cuota sube.

    `precios`: {(liga, local, visitante, clave): (cuota, hora)}, lo último que se sabe que paga Bet365. Una por partido y como mucho `n` al día."""
    lo, hi = CERCA["cuota"]
    g = f[f["p2g"].notna() & f["cuota"].notna() & f["clave"].isin(["1X2:0", "1X2:2"]) & (f["cara"] == 1)] if "p2g" in f else f.iloc[:0]
    out = []
    for r in g.itertuples():
        q, h = precios.get((r.Div, r.Local, r.Visitante, r.clave), (r.cuota, ""))
        if lo <= q <= hi and CERCA["pierde"] <= r.p2g * q - 1 < MARGEN:
            out.append({"f": f"{r.Fecha:%Y-%m-%d}", "Hora": r.Hora, "div": r.Div, "partido": f"{r.Local} - {r.Visitante}", "k": r.clave, "s": 1,
                        "apuesta": f"Gana {r.Local if r.clave == '1X2:0' else r.Visitante}", "prob": round(float(r.p2g), 4), "a": round(float(q), 2), "ah": h})
    out.sort(key=lambda x: (x["f"], -x["prob"] * x["a"]))
    vistos, cuantas, buenas = set(), {}, []
    for x in out:
        cuantas.setdefault(x["f"], 0)
        if (x["f"], x["partido"]) not in vistos and cuantas[x["f"]] < n and len(cuantas) <= dias:
            vistos.add((x["f"], x["partido"]))
            cuantas[x["f"]] += 1
            buenas.append(x)
    return buenas


def aqui(div: str, cuota: float) -> float:
    """Lo que paga Bet365 en España por una victoria, a partir de la cuota inglesa."""
    return round(cuota * AQUI[div], 2) if div in AQUI and cuota < 2.5 else cuota


def de_la_pareja(p, o, gana):
    """Ventaja y cuota mínima de una doble. `gana`: que ganen las dos sin pago anticipado, que es cuando hay aumento."""
    return p * o + AUMENTO * (o - 1) * gana - 1, (1 + AUMENTO * gana) / (p + AUMENTO * gana)


def dobles(f: pd.DataFrame, n=12) -> pd.DataFrame:
    """Parejas de favoritos que compensan, sin repetir partido: la mejor con la segunda, la tercera con la cuarta...

    Si las dos tienen ventaja, en una doble las ventajas se multiplican, y Bet365 añade un 2,5 % a la ganancia.
    Salen dos filas seguidas por doble, con el mismo `grupo` y los números de la pareja en las columnas `d_`."""
    g = _compensan(f, 0., CUOTA_DOBLE).sort_values("Fecha", kind="stable")
    puesto, total = g.groupby("Fecha").cumcount(), g.groupby("Fecha")["i"].transform("size")
    g = g[(puesto < total // 2 * 2) & (puesto < 2 * n)].copy()
    g["grupo"], g["nivel"] = g.groupby("Fecha").cumcount() // 2, "doble"
    k = [g["Fecha"], g["grupo"]]
    g["gana"] = g["p"] - g["bono"]                                # sin pago anticipado: solo entonces hay aumento
    p, o, w = (g.groupby(k)[c].transform("prod") for c in ("p", "cuota", "gana"))
    g["d_prob"], g["d_cuota"] = p, o
    g["d_ventaja"], g["d_min"] = de_la_pareja(p, o, w)
    return g
