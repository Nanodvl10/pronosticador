"""La mejor combinación de cada partido: dos apuestas de cualquier mercado en una sola («Crear apuesta» en Bet365).

Dos cosas del mismo partido no se multiplican sin más: se empujan (ganar y tirar a puerta) o se estorban (ganar y sacar córners).
Cuánto, se midió por tipos con 2016-2021. De 2022 a 2026, sin haberlos visto, 5,1 millones de parejas prometían un 52,8 % y salió un 52,8 %.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .mercados import juntas, matriz_goles
from .oferta import LIGAS_OFERTA

CATEGORIA = "Combis"
# donde Bet365 suele tener tiros, córners y tarjetas: las del pago anticipado y otras primeras divisiones
LIGAS = (*LIGAS_OFERTA, "N1", "P1", "B1", "T1", "G1", "SC0")
PAREJA, PATA = (.46, .60), (.55, .92)       # la cuota justa queda entre 1,67 y 2,17; y cada parte tiene que ser probable por sí sola
PEOR = -.07                                  # fuera las partes que Bet365 paga peor, cuando se conoce su cuota
# W gana, D gana o empata, G goles, B ambos marcan, T tiros a puerta, C córners, K tarjetas; con s, del equipo; Ko, del rival
RHO = {
    "W": {"Ts": .41, "T": .09, "Cs": -.17, "C": -.05, "Ks": -.08, "Ko": .00, "K": -.06},
    "D": {"Ts": .29, "T": -.06, "Cs": -.15, "C": .02, "Ks": -.02, "Ko": .06, "K": .03},
    "G": {"Ts": .36, "T": .53, "Cs": -.04, "C": -.04, "Ks": -.02, "Ko": -.01, "K": -.01},
    "B": {"Ts": .29, "T": .40, "Cs": .02, "C": .01, "Ks": .08, "Ko": .09, "K": .12},
    "Gs": {"Ts": .51, "T": .40, "Cs": -.10, "C": -.03, "Ks": -.03, "Ko": .05, "K": .00},
    "Ts": {"Cs": .17, "C": .11, "Ks": -.06, "Ko": .05, "K": -.00},
    "T": {"Cs": .09, "C": .14, "Ks": -.01, "Ko": -.02, "K": -.03},
    "Cs": {"Ks": -.04, "Ko": .03, "K": -.01},
    "C": {"Ks": -.00, "Ko": .00, "K": -.01},
}
# Victoria y goles dependen del marcador de cada partido: sale de él y se corrige con esta recta (en logit)
MARCADOR = {("W", "G1.5"): (-.017, .981), ("W", "G2.5"): (-.027, .979), ("W", "G3.5"): (-.056, .996), ("W", "G4.5"): (.024, 1.033), ("W", "BTTS"): (-.031, .977),
            ("D", "G1.5"): (.026, .996), ("D", "G2.5"): (.002, 1.015), ("D", "G3.5"): (.001, 1.011), ("D", "G4.5"): (.04, 1.037), ("D", "BTTS"): (.043, 1.043)}
GRUPO = {"W": "Resultado", "D": "Resultado", "G": "Goles", "B": "Goles", "Gs": "Goles", "T": "Tiros", "Ts": "Tiros", "C": "Córners", "Cs": "Córners", "K": "Tarjetas", "Ks": "Tarjetas", "Ko": "Tarjetas"}
VACIA = pd.DataFrame(columns=["i", "clave", "p", "normal", "sale"])
_TXT = {"T": "tiros a puerta", "C": "córners", "K": "tarjetas", "G": "goles"}


def _patas(s: str) -> list[tuple[str, str, int]]:
    """(familia, clave del mercado, cara) de lo que se puede juntar, visto desde un equipo: h el local, a el visitante."""
    o = "a" if s == "h" else "h"
    L = [("W", "1X2:0" if s == "h" else "1X2:2", 1), ("D", "DO:2" if s == "h" else "DO:0", 1), ("B", "BTTS", 1), ("B", "BTTS", 0)]
    L += [("G", f"G{x}", c) for x in (1.5, 2.5, 3.5, 4.5) for c in (1, 0)] + [("Gs", f"G{s}{x}", 1) for x in (.5, 1.5)]
    for k, total, equipo in (("T", np.arange(5.5, 13), np.arange(1.5, 8)), ("C", np.arange(6.5, 14), np.arange(2.5, 8)), ("K", np.arange(1.5, 8), np.arange(.5, 4))):
        L += [(k, f"{k}{x}", c) for x in total for c in (1, 0)] + [(k + "s", f"{k}{s}{x}", 1) for x in equipo]
    return L + [("Ko", f"K{o}{x}", 1) for x in np.arange(.5, 4)]


def texto(clave: str) -> str:
    """«1X2:2+Ta4.5» es «Gana {V} + {V} más de 4.5 tiros a puerta». Con ! al final, lo contrario."""
    out = []
    for k in clave.split("+"):
        no, k = k.endswith("!"), k.rstrip("!")
        if k[:3] in ("1X2", "DO:"):
            out.append({"1X2:0": "Gana {L}", "1X2:2": "Gana {V}", "DO:0": "{V} o empate", "DO:2": "{L} o empate"}[k])
        elif k == "BTTS":
            out.append("No marcan los dos" if no else "Ambos marcan")
        else:
            eq = {"h": "{L} ", "a": "{V} "}.get(k[1], "")
            que = "menos" if no else "más"
            out.append(f"{eq or ''}{que if eq else que.capitalize()} de {k.lstrip('GTCKha')} {_TXT[k[0]]}")
    return " + ".join(out)


def tipo(clave: str) -> tuple[str, str]:
    """De qué va cada parte, para no elegir tres veces lo mismo el mismo día."""
    return tuple(sorted("Resultado" if k[:3] in ("1X2", "DO:") else "Goles" if k == "BTTS!" else GRUPO[k[0]] for k in clave.split("+")))


def contraria(clave: str, victoria: str) -> bool:
    """Si la combinación necesita que gane (o no pierda) el rival de una victoria ya elegida."""
    return bool({"1X2:0": {"1X2:2", "DO:0"}, "1X2:2": {"1X2:0", "DO:2"}}.get(victoria, set()) & set(clave.split("+")))


def _del_marcador(M, u, v, p, q, recta):
    """Las dos a la vez con nuestras probabilidades finales, pero tan ligadas como en el marcador (misma razón de momios)."""
    a, b = np.indices(M.shape[1:])
    A = {"1X2:0": a > b, "1X2:2": b > a, "DO:2": a >= b, "DO:0": b >= a}[u]
    B = (a > 0) & (b > 0) if v == "BTTS" else a + b > float(v[1:])
    j, p0, q0 = (M * (A & B)).sum((1, 2)), (M * A).sum((1, 2)), (M * B).sum((1, 2))
    r = j * np.clip(1 - p0 - q0 + j, 1e-9, None) / np.clip((p0 - j) * (q0 - j), 1e-9, None)
    s = 1 + (p + q) * (r - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        j = np.where(np.abs(r - 1) < 1e-6, p * q, (s - np.sqrt(np.maximum(s * s - 4 * r * (r - 1) * p * q, 0))) / (2 * (r - 1)))
    j = np.clip(j, 1e-4, 1 - 1e-4)
    j = 1 / (1 + np.exp(-(recta[0] + recta[1] * np.log(j / (1 - j)))))
    return np.clip(j, np.maximum(0, p + q - 1), np.minimum(p, q))


def parejas(f: pd.DataFrame) -> pd.DataFrame:
    """Todas las que cumplen, con su probabilidad. `sale` es lo que más se aparta de lo normal en su liga la parte que menos se aparta."""
    f = f[f["Div"].isin(LIGAS)]
    si = f[f["cara"] == 1]
    P, N = (si.pivot(index="i", columns="clave", values=c) for c in ("p", "normal"))
    if P.empty:
        return VACIA
    # lo que Bet365 paga de más o de menos por cada parte, donde se conoce
    juez = np.fmin(f["p"], f["justa"]) if "justa" in f else f["p"]
    vale = (f["cuota"] * f["p2g"].fillna(juez) - 1).groupby([f["i"], f["clave"], f["cara"]]).first().unstack("i").reindex(columns=P.index)
    g = si.drop_duplicates("i").set_index("i").loc[P.index]
    M, idx, out = matriz_goles(g["lh"].to_numpy(), g["la"].to_numpy(), -.05), P.index.to_numpy(), []
    P, N = ({c: d[c].to_numpy(float) for c in d} for d in (P, N))
    for s in "ha":
        L = []
        for fam, k, c in _patas(s):
            if k in P:
                p, n = (P[k], N[k]) if c else (1 - P[k], 1 - N[k])
                v = vale.loc[(k, c)].to_numpy(float) if (k, c) in vale.index else np.full(len(p), np.nan)
                L.append((fam, k, c, p, p - n, (p >= PATA[0]) & (p <= PATA[1]) & ~(v < PEOR)))
        for (a, ka, ca, pa, ea, oa), (b, kb, cb, pb, eb, ob) in combinations(L, 2):
            if GRUPO[a] == GRUPO[b] or a in "WD" and b == "Gs" or s == "a" and len(a + b) == 2 and a not in "WD":
                continue                                             # lo mismo dos veces, o sin equipo y ya visto en la otra vuelta
            if a not in RHO or b not in RHO[a] and (a, kb) not in MARCADOR:
                a, ka, ca, pa, b, kb, cb, pb = b, kb, cb, pb, a, ka, ca, pa
            z = np.flatnonzero(oa & ob)
            if not len(z):
                continue

            def las_dos(D, z):
                p, q = D[ka][z], D[kb][z]
                j = _del_marcador(M[z], ka, kb, p, q, MARCADOR[a, kb]) if (a, kb) in MARCADOR else juntas(p, q, RHO[a][b])
                return j if ca and cb else p - j if ca else q - j if cb else 1 - p - q + j
            j = las_dos(P, z)
            ok = (j >= PAREJA[0]) & (j <= PAREJA[1])
            if ok.any():
                out.append(pd.DataFrame({"i": idx[z[ok]], "clave": f"{ka}{'' if ca else '!'}+{kb}{'' if cb else '!'}", "p": j[ok], "normal": las_dos(N, z[ok]), "sale": np.minimum(ea, eb)[z[ok]]}))
    return pd.concat(out, ignore_index=True) if out else VACIA


def mejores(f: pd.DataFrame, por_partido=1, al_dia: int | None = 15) -> pd.DataFrame:
    """Las mejores de cada partido, de tipos distintos, con las columnas de cualquier otro pronóstico.

    Buena es la que tiene las dos partes más probables de lo normal: así ninguna va de relleno. `apta`: se puede elegir para el día."""
    j = parejas(f).sort_values(["sale", "i", "clave"], ascending=[False, True, True], kind="stable")
    j["_t"] = [tipo(k) for k in j["clave"]]
    j = j.drop_duplicates(["i", "_t"]).groupby("i", sort=False).head(por_partido).drop(columns="_t")
    g = f.drop_duplicates("i")[[c for c in ("i", "Fecha", "Hora", "Div", "Local", "Visitante", "previo", "temporada") if c in f]]
    j = j.merge(g, on="i")
    j["categoria"], j["cara"], j["nivel"], j["ventaja"], j["casa"] = CATEGORIA, 1, "combi", j["sale"], ""
    j["plantilla"], j["apta"] = [texto(k) for k in j["clave"]], j["Div"].isin(LIGAS_OFERTA)
    j[["cuota", "cuota_max", "bwin", "p2g", "bono", "ok"]] = np.nan
    if len(j) and f["ok"].notna().any():                # en las pruebas ya se sabe lo que pasó
        y = f[f["cara"] == 1].set_index(["i", "clave"])["ok"]
        for n in (0, 1):
            k = j["clave"].str.split("+").str[n]
            v = y.reindex(pd.MultiIndex.from_arrays([j["i"], k.str.rstrip("!")])).to_numpy(float)
            v = np.where(k.str.endswith("!"), 1 - v, v)
            j["ok"] = v if n == 0 else j["ok"] * v
    return j.groupby("Fecha", sort=False).head(al_dia).reset_index(drop=True) if al_dia else j


def del_dia(c: pd.DataFrame, n: int) -> pd.DataFrame:
    """Las `n` primeras aptas de cada día, sin repetir tipo."""
    c = c[c["apta"]]
    t = pd.Series([tipo(k) for k in c["clave"]], c.index, dtype=object)
    return c[~pd.DataFrame({"f": c["Fecha"], "t": t}).duplicated()].groupby("Fecha", sort=False).head(n)
