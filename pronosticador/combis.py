"""Combinar varias apuestas del mismo partido en una sola («Crear apuesta» en Bet365).

Dos cosas del mismo partido no se multiplican sin más: se empujan (ganar y tirar a puerta) o se estorban (ganar y sacar córners).
- Resultado y goles salen del marcador: se retoca la tabla de marcadores del partido hasta que da nuestras probabilidades finales.
- Lo demás va de dos en dos, con lo que cada tipo de apuesta empuja a cada otro (`parejas.json`), medido con 2016-2021.
De 2022 a 2026, sin haberlas visto, 1,4 millones de parejas al azar prometían un 55,2 % y salió un 55,2 %; 770.000 tríos, 42,4 y 42,5 %;
292.000 de cuatro, 33,4 y 33,3 %. La app hace estas mismas cuentas en JavaScript para las que monte uno mismo.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .ligas import OTRAS
from .mercados import juntas, matriz_goles
from .oferta import LIGAS_OFERTA

CATEGORIA = "Combis"
# donde Bet365 suele tener tiros, remates, córners y tarjetas: las del pago anticipado y otras primeras divisiones
LIGAS = (*LIGAS_OFERTA, "N1", "P1", "B1", "T1", "G1", "SC0")
BASICO = {"Resultado", "Goles"}               # en las demás, solo lo que hay en cualquier partido
LEJOS = {"ARG", "BRA", "MEX", "USA", "JPN", "CHN", *OTRAS}   # para las de cada día, solo Europa y con histórico
# nivel: cuota que se busca, probabilidad (de menos a más), cuántas partes y cuánto tiene que salir cada una por sí sola
OBJETIVOS = {"combi15": (1.6, (.585, .67), (2,), (.66, .96)), "combi": (2, (.46, .585), (2,), (.55, .92)), "combi3": (3, (.29, .37), (2, 3), (.55, .92)), "combi5": (5, (.175, .235), (3, 4), (.52, .92))}
DIARIAS = {"combi15": 3, "combi": 2}          # cuántas se eligen cada día de cada cuota
PRUDENCIA = .98                              # al quedarse con las que mejor pintan, uno se pasa un poco de optimista: en las pruebas, un 2 %
# A ciegas, de julio de 2022 a diciembre de 2026, con la mejor de cada partido en estas ligas. `mia`: las que se habrían elegido cada día
PRUEBA = {"combi15": {"n": 19680, "desde": "2022-07-01", "dicho": .6186, "real": .6305, "mia": {"n": 2988, "dicho": .6219, "real": .6325}},
          "combi": {"n": 19680, "desde": "2022-07-01", "dicho": .5164, "real": .5235, "mia": {"n": 2089, "dicho": .5337, "real": .5395}},
          "combi3": {"n": 19680, "desde": "2022-07-01", "dicho": .3430, "real": .3436},
          "combi5": {"n": 19679, "desde": "2022-07-01", "dicho": .2186, "real": .2200}}
PEOR = -.07                                  # fuera las partes que Bet365 paga peor, cuando se conoce su cuota
RHO = json.loads((Path(__file__).parent / "parejas.json").read_text(encoding="utf-8"))
MARCADOR = {"W", "D", "E", "X", "B", "A", "G", "Gt"}                 # lo que se sabe con el marcador final
GRUPO = {"W": "Resultado", "D": "Resultado", "G": "Goles", "Gt": "Goles", "B": "Goles", "H": "Goles", "T": "Tiros", "Tt": "Tiros", "S": "Tiros", "St": "Tiros",
         "C": "Córners", "Ct": "Córners", "CW": "Córners", "K": "Tarjetas", "Kt": "Tarjetas"}
_N = 9
_h, _a = np.indices((_N, _N))


def familia(k: str) -> tuple[str, str]:
    """Tipo de apuesta y equipo (h el local, a el visitante, nada si es de los dos): «Ta4.5» es de tiros a puerta de un equipo, el visitante."""
    if ":" in k:
        m, c = k.split(":")
        if m == "DO":
            return {"0": ("D", "a"), "1": ("E", ""), "2": ("D", "h")}[c]
        if m == "EN":                 # el empate no cuenta: no se puede juntar con otras del partido
            return "N", "h" if c == "0" else "a"
        q = {"1X2": ("W", "X"), "H1X2": ("HW", "HX"), "C1X2": ("CW", "CX")}[m]
        return (q[1], "") if c == "1" else (q[0], "h" if c == "0" else "a")
    if k == "BTTS":
        return "B", ""
    if k.startswith("AH"):
        return "A", k[2]
    return (k[0] + "t", k[1]) if k[1] in "ha" else (k[0], "")


def empuje(a: str, b: str) -> float:
    """Cuánto empuja una apuesta a la otra, de -1 a 1."""
    (f, s), (g, u) = familia(a), familia(b)
    r = "" if not s or not u else " s" if s == u else " o"
    return RHO.get(f"{f} {g}{r}", RHO.get(f"{g} {f}{r}", 0.))


def en_el_marcador(k: str) -> np.ndarray:
    """En qué marcadores se cumple."""
    if ":" in k:
        m, c = k.split(":")
        s = np.where(_h > _a, 0, np.where(_h == _a, 1, 2))
        return s != int(c) if m == "DO" else s == int(c)
    if k == "BTTS":
        return (_h > 0) & (_a > 0)
    if k.startswith("AH"):
        return (_h - _a if k[2] == "h" else _a - _h) > float(k[3:])
    return (_h if k[1] == "h" else _a if k[1] == "a" else _h + _a) > float(k.lstrip("Gha"))


def marcadores(P: dict[str, np.ndarray], lh, la, vueltas=15) -> np.ndarray:
    """La probabilidad de cada marcador, retocada hasta que cada mercado de resultado y goles da lo que decimos en la app."""
    M = matriz_goles(lh, la, -.05)[:, :_N, :_N]
    M = M / M.sum((1, 2), keepdims=True)
    E = [(P[k], en_el_marcador(k)) for k in sorted(P) if familia(k)[0] in MARCADOR - {"D", "E"}]
    for _ in range(vueltas):
        for p, e in E:
            p, c = np.clip(p, 1e-3, 1 - 1e-3), np.clip(M[:, e].sum(1), 1e-6, 1 - 1e-6)
            M = M * np.where(e[None], (p / c)[:, None, None], ((1 - p) / (1 - c))[:, None, None])
        M = M / M.sum((1, 2), keepdims=True)
    return M


def _parte(clave: str) -> list[tuple[str, int]]:
    """«Th3.5+K4.5!» → [("Th3.5", 1), ("K4.5", 0)]: con ! al final, lo contrario."""
    return [(k.rstrip("!"), int(not k.endswith("!"))) for k in clave.split("+")]


def de_dos_en_dos(ks: list[str], caras, p, M) -> np.ndarray:
    """Tabla con la probabilidad de cada pareja de apuestas de un partido. `p`: la de cada una, ya con su cara. `M`: sus marcadores."""
    n, caras, p = len(ks), np.asarray(caras), np.asarray(p, float)
    i, j = np.triu_indices(n, 1)
    r = np.array([empuje(ks[a], ks[b]) for a, b in zip(i, j)])
    J = np.outer(p, p)
    J[i, j] = J[j, i] = juntas(p[i], p[j], np.where(caras[i] == caras[j], r, -r))     # lo contrario empuja al revés
    g = [z for z in range(n) if familia(ks[z])[0] in MARCADOR]
    if len(g) > 1:
        E = np.array([en_el_marcador(ks[z]).ravel() == caras[z] for z in g], float)
        J[np.ix_(g, g)] = (E * M.ravel()) @ E.T
    J = np.clip(J, np.maximum(0, p[:, None] + p - 1), np.minimum(p[:, None], p))
    J[np.arange(n), np.arange(n)] = p
    return J


def todas(clave: str, P: dict[str, float], M) -> float:
    """Probabilidad de que salgan todas las partes de una combinación, sean las que sean. `P`: la de cada mercado de ese partido."""
    ks, caras = zip(*_parte(clave))
    p = np.array([P[k] if c else 1 - P[k] for k, c in zip(ks, caras)])
    J, g = de_dos_en_dos(ks, caras, p, M), [familia(k)[0] in MARCADOR for k in ks]
    if sum(g) == 1:                       # con una sola del marcador no hace falta la tabla
        g = [False] * len(g)
    r = cota = 1.
    if any(g):
        r = cota = float(M[np.logical_and.reduce([en_el_marcador(k) == c for k, c, si in zip(ks, caras, g) if si])].sum())
    for q, si in zip(p, g):
        r *= 1 if si else q
    for a, b in combinations(range(len(ks)), 2):
        if not (g[a] and g[b]):
            r, cota = r * max(J[a, b], 1e-4) / max(p[a] * p[b], 1e-4), min(cota, J[a, b])
    return float(np.clip(r, 0, cota)) * (PRUDENCIA if len(ks) > 1 else 1)


def _igual_de_ligadas(J, p, q):
    """Las parejas de `J`, igual de ligadas (misma razón de momios), pero saliendo cada parte `q` en vez de `p`."""
    a, b, c, d = p[:, None], p[None], q[:, None], q[None]
    r = J * np.clip(1 - a - b + J, 1e-9, None) / np.clip((a - J) * (b - J), 1e-9, None)
    s = 1 + (c + d) * (r - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(np.abs(r - 1) < 1e-6, c * d, (s - np.sqrt(np.maximum(s * s - 4 * r * (r - 1) * c * d, 0))) / (2 * (r - 1)))
    return np.clip(x, np.maximum(0, c + d - 1), np.minimum(c, d))


def _busca(ks, caras, p, n, M, por: dict[str, int]) -> list[tuple]:
    """(nivel, partes, probabilidad, la normal en su liga, lo que sale de más la parte que menos) de las mejores de un partido."""
    fam = [familia(k) for k in ks]
    gr = np.array([GRUPO[f] for f, _ in fam])
    J, sale = de_dos_en_dos(ks, caras, p, M), p - n
    R, Q = J / np.outer(p, p), _igual_de_ligadas(J, p, n) / np.outer(n, n)
    distinto, out, cota = gr[:, None] != gr[None], [], {}
    for m in sorted({m for _, _, ms, _ in OBJETIVOS.values() for m in ms}):
        c = np.array(list(combinations(range(len(ks)), m)), int).reshape(-1, m)
        ij = list(combinations(range(m), 2))
        c = c[np.logical_and.reduce([distinto[c[:, a], c[:, b]] for a, b in ij])] if len(c) else c
        if not len(c):
            continue
        j, w = p[c].prod(1), n[c].prod(1)
        for a, b in ij:
            j, w = j * R[c[:, a], c[:, b]], w * Q[c[:, a], c[:, b]]
        j, w = (np.minimum(v, np.min([T[c[:, a], c[:, b]] for a, b in ij], 0)) for v, T in ((j, J), (w, Q * np.outer(n, n))))
        cota[m] = c, j * PRUDENCIA, w, sale[c].min(1), p[c].min(1), p[c].max(1)
    for niv, (_, (lo, hi), ms, (pa, pb)) in OBJETIVOS.items():
        t = [(s, tuple(c), j, w) for m in ms if m in cota for c, j, w, s, a, b in zip(*(v[(cota[m][1] >= lo) & (cota[m][1] <= hi) & (cota[m][4] >= pa) & (cota[m][5] <= pb)] for v in cota[m]))]
        vistos = set()
        for s, c, j, w in sorted(t, key=lambda v: (-v[0], v[1])):
            tp = tuple(sorted(gr[list(c)]))
            if len(vistos) < por[niv] and tp not in vistos:                    # de cada partido, de tipos distintos
                vistos.add(tp)
                out.append((niv, c, j, w, s))
    return out


ORDEN = ["W", "D", "G", "B", "Gt", "H", "T", "Tt", "S", "St", "C", "Ct", "CW", "K", "Kt"]
VACIA = pd.DataFrame(columns=["i", "clave", "p", "normal", "ventaja", "nivel"])


def combinaciones(f: pd.DataFrame, por: dict[str, int], lineas=2) -> pd.DataFrame:
    """Las mejores de cada partido para cada cuota que se busca.

    Buena es la que tiene TODAS sus partes más probables de lo normal en su liga: así ninguna va de relleno. `ventaja` es lo que
    más se aparta de lo normal la parte que menos se aparta."""
    if f.empty:
        return VACIA
    juez = np.fmin(f["p"], f["justa"]) if "justa" in f else f["p"]
    f = f.assign(_mal=f["cuota"] * f["p2g"].fillna(juez) - 1 < PEOR)
    si = f[f["cara"] == 1]
    P = si.pivot(index="i", columns="clave", values="p")
    P = P.fillna(1 - f[f["cara"] == 0].pivot(index="i", columns="clave", values="p").reindex(index=P.index, columns=P.columns))
    g = si.drop_duplicates("i").set_index("i").loc[P.index]
    gol = {k: P[k].fillna(.5).to_numpy(float) for k in P if familia(k)[0] in MARCADOR}
    M = dict(zip(P.index, marcadores(gol, g["lh"].to_numpy(float), g["la"].to_numpy(float))))
    lo, hi = min(o[3][0] for o in OBJETIVOS.values()), max(o[3][1] for o in OBJETIVOS.values())
    fam = {k: familia(k) for k in P}
    c = f[f["p"].between(lo, hi) & (f["p"] > f["normal"]) & ~f["_mal"]]
    c = c[[fam[k][0] in GRUPO and (s == 1 or not fam[k][1]) for k, s in zip(c["clave"], c["cara"])]]        # de un equipo, solo «más de»
    c = c[c["Div"].isin(LIGAS) | c["clave"].map({k: GRUPO.get(v[0]) in BASICO for k, v in fam.items()})]
    c = c.assign(_f=[ORDEN.index(fam[k][0]) for k in c["clave"]], _e=[fam[k][1] for k in c["clave"]], _s=c["p"] - c["normal"])
    c = c.sort_values(["i", "_s", "clave"], ascending=[True, False, True], kind="stable").groupby(["i", "_f", "_e", "cara"], sort=False).head(lineas)
    out = []
    for i, t in c.sort_values(["i", "_f", "clave"], kind="stable").groupby("i"):
        ks, caras = t["clave"].tolist(), t["cara"].to_numpy()
        for niv, z, p, w, s in _busca(ks, caras, t["p"].to_numpy(float), t["normal"].to_numpy(float), M[i], por):
            out.append((i, "+".join(ks[y] + ("" if caras[y] else "!") for y in z), p, w, s, niv))
    return pd.DataFrame(out, columns=VACIA.columns) if out else VACIA


def tipo(clave: str) -> tuple[str, ...]:
    """De qué va cada parte, para no elegir tres veces lo mismo el mismo día."""
    return tuple(sorted(GRUPO.get(familia(k)[0], "") for k, _ in _parte(clave)))


def contraria(clave: str, victoria: str) -> bool:
    """Si la combinación necesita que gane (o no pierda) el rival de una victoria ya elegida."""
    return bool({"1X2:0": {"1X2:2", "DO:0"}, "1X2:2": {"1X2:0", "DO:2"}}.get(victoria, set()) & {k for k, c in _parte(clave) if c})


def mejores(f: pd.DataFrame, por: dict[str, int] | int = 1, al_dia: int | None = 15) -> pd.DataFrame:
    """Las mejores de cada partido con las columnas de cualquier otro pronóstico. `apta`: se puede elegir para el día."""
    j = combinaciones(f, por if isinstance(por, dict) else dict.fromkeys(OBJETIVOS, por)).sort_values(["ventaja", "i", "clave"], ascending=[False, True, True], kind="stable")
    g = f.drop_duplicates("i")[[c for c in ("i", "Fecha", "Hora", "Div", "Local", "Visitante", "previo", "temporada") if c in f]]
    j = j.merge(g, on="i")
    j = j.iloc[np.argsort(~j["Div"].isin(LIGAS), kind="stable")]              # primero, las ligas que tienen de todo
    txt = f.drop_duplicates(["clave", "cara"]).set_index(["clave", "cara"])["plantilla"].to_dict()
    j["categoria"], j["cara"], j["casa"] = CATEGORIA, 1, ""
    j["plantilla"], j["apta"] = [" + ".join(txt[k] for k in _parte(c)) for c in j["clave"]], ~j["Div"].isin(LEJOS) & j["nivel"].isin(DIARIAS)
    j[["cuota", "cuota_max", "bwin", "p2g", "bono", "ok"]] = np.nan
    if len(j) and f["ok"].notna().any():                # en las pruebas ya se sabe lo que pasó
        y = f.set_index(["i", "clave", "cara"])["ok"].to_dict()
        j["ok"] = [np.prod([y.get((i, *k), np.nan) for k in _parte(c)]) for i, c in zip(j["i"], j["clave"])]
    return j.groupby(["Fecha", "nivel"], sort=False).head(al_dia).reset_index(drop=True) if al_dia else j


def del_dia(c: pd.DataFrame, n: int) -> pd.DataFrame:
    """Las `n` primeras aptas de cada día, sin repetir tipo."""
    c = c[c["apta"]]
    t = pd.Series([tipo(k) for k in c["clave"]], c.index, dtype=object)
    return c[~pd.DataFrame({"f": c["Fecha"], "t": t}).duplicated()].groupby("Fecha", sort=False).head(n)
