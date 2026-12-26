"""El análisis de cada partido: remates, goles, tabla, racha, cómo van en casa y fuera, enfrentamientos, descanso, copas, árbitro y bajas.

Todo sale del histórico menos las bajas, que se leen cada mañana en las previas y se guardan en `datos/noticias.json`.
De todo esto, a la cuenta de una victoria solo van los remates y la suerte (`factores.py`): lo demás ya lo lleva el precio. Sirve para entender la apuesta y para descartarla cuando hay una noticia que el precio aún no recoge.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import factores
from .combis import LIGAS, familia
from .ligas import pais
from .ranking import rachas

log = logging.getLogger(__name__)
AÑO_NATURAL = {"ARG", "BRA", "USA", "JPN", "CHN", "NOR", "SWE", "FIN", "IRL"}          # su liga empieza en primavera
MARCAS = {"Th": ("tiros a puerta", "T"), "Sh": ("remates", "S"), "Ch": ("córners", "C"), "Kh": ("tarjetas", "K"), "Gh": ("goles", "G")}


def _temporada(div: str, dia: pd.Timestamp) -> pd.Timestamp:
    if div in AÑO_NATURAL:
        return pd.Timestamp(dia.year, 1, 1)
    return pd.Timestamp(dia.year if dia.month >= 7 else dia.year - 1, 7, 1)


def _racha(v: list[int]) -> list | None:
    """[tipo, cuántos] de lo más llamativo que trae: G ganados seguidos, I sin perder, S sin ganar, P perdidos seguidos."""
    def seguidos(vale):
        return next((i for i, x in enumerate(reversed(v)) if not vale(x)), len(v))
    g, i, s, p = seguidos(lambda x: x == 3), seguidos(lambda x: x > 0), seguidos(lambda x: x < 3), seguidos(lambda x: x == 0)
    return ["G", g] if g >= 3 else ["P", p] if p >= 3 else ["I", i] if i >= 4 else ["S", s] if s >= 4 else None


def datos_de(x: pd.DataFrame, hist: pd.DataFrame, agenda: dict | None = None) -> dict[int, dict]:
    """Por partido: u (sus medias en los 10 últimos, `factores.DATOS`), k (la copa que juega cada uno en menos de 5 días), t (puesto, puntos y jugados de cada uno), ca y fu (ganados, empatados y perdidos en casa y fuera), ra (rachas), e (últimos entre ellos) y d (días de descanso)."""
    if x.empty:
        return {}
    pp = x["Div"].map(pais)
    quienes = {(p, e) for p, a, b in zip(pp, x["Local"], x["Visitante"]) for e in (a, b)}
    h = hist[(hist["Fecha"] >= x["Fecha"].min() - pd.Timedelta(days=3000)) & hist["GH"].notna()]
    h = h.assign(_p=h["Div"].map(pais)).sort_values("Fecha", kind="stable")
    de = [np.array([(p, e) in quienes for p, e in zip(h["_p"], h[c])], bool) for c in ("Local", "Visitante")]
    suyos: dict[tuple, list] = {k: [] for k in quienes}
    for r in h[de[0] | de[1]][["_p", "Div", "Fecha", "Local", "Visitante", "GH", "GA"]].itertuples(index=False, name=None):
        p, div, f, a, b, gh, ga = r
        pt = 3 if gh > ga else 1 if gh == ga else 0
        for e, casa, y in ((a, 1, pt), (b, 0, {3: 0, 1: 1, 0: 3}[pt])):
            if (p, e) in suyos:
                suyos[p, e].append((f, div, casa, y, a, b, int(gh), int(ga)))
    tablas, out, medias = {}, {}, [m.round(2).to_numpy(object) for m in factores.ultimos(x, hist)]
    for i, (div, p, dia, a, b) in enumerate(zip(x["Div"], pp, x["Fecha"], x["Local"], x["Visitante"])):
        ini, r = _temporada(div, dia), {}
        if (div, ini) not in tablas:
            t = h[(h["Div"] == div) & (h["Fecha"] >= ini)]
            d = np.sign(t["GH"] - t["GA"])
            z = pd.concat([pd.DataFrame({"e": t[c], "pt": np.select([s * d > 0, d == 0], [3, 1], 0), "dg": s * (t["GH"] - t["GA"]), "pj": 1}) for c, s in (("Local", 1), ("Visitante", -1))])
            z = z.groupby("e")[["pt", "dg", "pj"]].sum().sort_values(["pt", "dg"], ascending=False)
            tablas[div, ini] = {e: [n + 1, int(v.pt), int(v.pj)] for n, (e, v) in enumerate(z.iterrows())} if len(z) and z["pj"].median() >= 5 else {}
        t = tablas[div, ini]
        if a in t and b in t:
            r["t"] = [t[a], t[b]]
        A, B = ([y for y in suyos.get((p, e), []) if y[0] < dia] for e in (a, b))
        for k, v, casa in (("ca", A, 1), ("fu", B, 0)):
            w = [y[3] for y in v if y[2] == casa and y[1] == div and y[0] >= ini]
            if len(w) >= 3:
                r[k] = [w.count(3), w.count(1), w.count(0)]
        ra = [_racha([y[3] for y in v if y[0] >= dia - pd.Timedelta(days=300)][-20:]) for v in (A, B)]
        if any(ra):
            r["ra"] = ra
        e = [[f"{y[0]:%Y-%m-%d}", y[4], y[6], y[7]] for y in A if b in y[4:6]][-6:][::-1]
        if e:
            r["e"] = e
        if A and B:
            ds = [(dia - v[-1][0]).days for v in (A, B)]
            if max(ds) <= 21:
                r["d"] = ds
        if all(m[i, 0] == m[i, 0] for m in medias):
            r["u"] = [[None if v != v else v for v in m[i]] for m in medias]
        ks = [min(((abs((f - dia).days), (f - dia).days, que) for f, que in (agenda or {}).get((p, e), []) if 0 < abs((f - dia).days) <= 4), default=None) for e in (a, b)]
        if any(ks):
            r["k"] = [k and [k[1], k[2]] for k in ks]
        out[i] = r
    return out


def noticias(ruta: str | Path) -> dict[tuple[str, str], dict]:
    """{(fecha, "Local - Visitante"): {l y v: bajas de cada uno, n: el resumen, c: {clave: [cuota, hora]}, q: {clave: 1, 0 o -1}, u: enlaces, h: hora}}."""
    try:
        d = json.loads(Path(ruta).read_text(encoding="utf-8"))
        return {(f, m): v for f, ms in d.items() if re.fullmatch(r"\d{4}-\d\d-\d\d", f) for m, v in ms.items() if isinstance(v, dict)}
    except FileNotFoundError:
        return {}
    except (ValueError, AttributeError) as e:            # un fichero mal escrito no puede dejar la app sin pronósticos
        log.warning("Noticias sin leer: %s", e)
        return {}


def precios(nn: dict, donde: dict) -> dict:
    """Las cuotas de Bet365 vistas esa mañana, como `casas.precios` pero con su hora. `donde`: {(fecha, partido): (liga, local, visitante)}."""
    out = {}
    for k, v in nn.items():
        for clave, par in (v.get("c") or {}).items():
            if k in donde and isinstance(par, list) and len(par) == 2 and 1 < float(par[0]) < 100:
                out[(*donde[k], clave)] = float(par[0]), str(par[1])
    return out


def razonar(dias: list[dict], fichas: dict, nn: dict, hist: pd.DataFrame, hoy: str) -> None:
    """Escribe en cada elegida por jugar lo que tiene a favor y en contra. `fichas`: {(fecha, partido): (liga, sus datos)}."""
    ps = [p for d in dias if d["f"] >= hoy for x in d["j"] for p in x.get("p", [x])]
    ps = [p for p in ps if (p["fecha"], p["partido"]) in fichas]
    t = [(n, fichas[p["fecha"], p["partido"]][0], *p["partido"].split(" - ", 1), k.rstrip("!"), 0 if k.endswith("!") or not p["s"] else 1) for n, p in enumerate(ps) for k in p["k"].split("+") if ":" not in k]
    v = rachas(pd.DataFrame(t, columns=["i", "Div", "Local", "Visitante", "clave", "cara"]), hist) if t else {}
    for n, p in enumerate(ps):
        c = (p["fecha"], p["partido"])
        p["por"] = razones(p["k"], p["s"], *p["partido"].split(" - ", 1), fichas[c][1], nn.get(c), {(k, s): [w[:2], w[2:]] for (i, k, s), w in v.items() if i == n}, fichas[c][2] if len(fichas[c]) > 2 else None)
        if (s := fichas[c][1].get("s")) and p["k"] in ("1X2:0", "1X2:2"):
            p["por"]["aj"] = s[p["k"] == "1X2:2"]


def _n(n: int, que: str) -> str:
    return f"{n} {que}{'' if n == 1 else 's'}"


def _lista(ns, tope=4) -> str:
    ns = [str(n) for n in ns]
    return ", ".join(ns[:tope]) + (f" y {len(ns) - tope} más" if len(ns) > tope else "")


def _d(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def razones(clave: str, cara: int, l: str, v: str, an: dict, nn: dict | None = None, veces: dict | None = None, arb: list | None = None) -> dict:
    """Lo que hay a favor y en contra de una apuesta. `veces`: {clave: [(cuántas, de cuántos) del local, y del visitante]} en sus últimos partidos."""
    partes = [(k.rstrip("!"), 0 if k.endswith("!") else 1) for k in clave.split("+")] if "+" in clave else [(clave, cara)]
    lados = {familia(k)[1] for k, s in partes if s} - {""}
    si, no, mal = [], [], nn or {}
    if len(lados) == 1:
        q = "ha".index(lados.pop())
        yo, el = (l, v)[q], (l, v)[1 - q]
        gana = any(re.match(r"1X2:[02]|DO:[02]|EN:[02]", k) for k, _ in partes)
        if "u" in an:
            a, b = (dict(zip(factores.DATOS, an["u"][k])) for k in (q, 1 - q))
            if None not in (*a.values(), *b.values()):
                d = (a["sf"] - a["sc"]) - (b["sf"] - b["sc"])
                if d >= 3.5 or d <= -1:
                    (si if d > 0 else no).append(f"Remates por partido: {yo} hace {_d(a['sf'])} y recibe {_d(a['sc'])}; {el}, {_d(b['sf'])} y {_d(b['sc'])}")
                s = [(x["gf"] - x["gc"]) - factores.POR_TIRO * (x["tf"] - x["tc"]) for x in (a, b)]
                if abs(s[0] - s[1]) >= .4:
                    n = 0 if abs(s[0]) >= abs(s[1]) else 1
                    (si if s[0] < s[1] else no).append(f"{(yo, el)[n]} {'lleva más goles de los que merecen sus tiros' if s[n] > 0 else 'juega mejor de lo que dicen sus resultados'}")
                g = (a["gf"] - a["gc"]) - (b["gf"] - b["gc"])
                if g >= .8 or g <= -.3:
                    (si if g > 0 else no).append(f"Goles por partido: {yo} marca {_d(a['gf'])} y encaja {_d(a['gc'])}; {el}, {_d(b['gf'])} y {_d(b['gc'])}")
        for e, quien in ((q, yo), (1 - q, el)):
            if k := (an.get("k") or [None, None])[e]:
                (no if e == q else si).append(f"{quien} {'juega' if k[0] > 0 else 'jugó'} {k[1]} {'en' if k[0] > 0 else 'hace'} {abs(k[0])} {'día' if abs(k[0]) == 1 else 'días'}: puede rotar")
        if "t" in an:
            (a, pa, _), (b, pb, _) = an["t"][q], an["t"][1 - q]
            if b - a >= 4:
                si.append(f"{yo} va {a}.º con {pa} puntos y {el}, {b}.º con {pb}")
            elif a > b:
                no.append(f"{yo} va {a}.º con {pa} puntos, por detrás de {el} ({b}.º, {pb})")
        TX = {"G": "ha ganado los {} últimos", "I": "lleva {} sin perder", "S": "lleva {} sin ganar", "P": "ha perdido los {} últimos"}
        for e, quien, buena in ((q, yo, "GI"), (1 - q, el, "SP")):
            if ra := (an.get("ra") or [None, None])[e]:
                (si if ra[0] in buena else no).append(f"{quien} {TX[ra[0]].format(ra[1])}")
        for e, quien in ((q, yo), (1 - q, el)):
            w = an.get("fu" if e else "ca")
            if w and sum(w) >= 5:
                de, tx = sum(w), f"{quien} {'fuera' if e else 'en casa'}: {_n(w[0], 'victoria')}, {_n(w[1], 'empate')} y {_n(w[2], 'derrota')}"
                bien = w[0] / de >= .5 if e == q else w[0] / de <= .25
                mala = w[0] / de <= .3 if e == q else w[0] / de >= .5
                if bien or mala:
                    (si if bien else no).append(tx)
        if gana and len(E := an.get("e") or []) >= 4:
            g = sum((a > b) == (c == yo) and a != b for _, c, a, b in E)
            tx = f"Entre ellos, {yo} ganó {g} de los últimos {len(E)}"
            if g / len(E) >= .5:
                si.append(tx)
            elif g / len(E) <= .2:
                no.append(tx)
        if "d" in an and an["d"][q] <= 3 < an["d"][1 - q] - 1:
            no.append(f"{yo} descansa {an['d'][q]} días y {el}, {an['d'][1 - q]}")
        suyas, otras = ([n for n in mal.get("lv"[y]) or [] if "duda" not in str(n)] for y in (q, 1 - q))         # una duda no es una baja
        if len(otras) >= 3:
            si.append(f"{el}, con {len(otras)} bajas: {_lista(otras)}")
        if len(suyas) >= 3:
            no.append(f"{yo}, con {len(suyas)} bajas: {_lista(suyas)}")
    for k, s in partes:
        for q, w in enumerate((veces or {}).get((k, s)) or []):
            m = re.match(r"([GTSCK])([ha]?)(\d+\.5)$", k)
            if not m or not w or w[1] < 6 or (m[2] and "ha".index(m[2]) != q):
                continue
            nom = MARCAS[m[1] + "h"][0]
            (si if w[0] / w[1] >= .65 else no if w[0] / w[1] <= .5 else []).append(
                f"{'Más' if s else 'Menos'} de {m[3].replace('.', ',')} {nom} {'de ' if m[2] else 'en los partidos de '}{(l, v)[q]}: {w[0]} de sus últimos {w[1]}")
    if arb and abs(arb[1]) >= .05 and (t := [s for k, s in partes if familia(k)[0] in ("K", "Kt")]):
        (si if (arb[1] > 0) == bool(t[0]) else no).append(f"El árbitro, {arb[0]}, saca un {100 * abs(arb[1]):.0f} % {'más' if arb[1] > 0 else 'menos'} de tarjetas de lo normal")
    for destino, c in ((si, "si"), (no, "no")):             # lo leído esa mañana: rotaciones, entrenador nuevo, lo que se juegan, el tiempo…
        destino += [str(x)[:120] for x in ((mal.get("f") or {}).get(clave) or {}).get(c) or []][:3]
    # lo primero, lo que más dice de esta apuesta: sus propias marcas, las bajas y cómo va cada uno en su campo
    peso = lambda t: next((n for n, k in enumerate((r": \d+ de sus últimos", r"^Remates por", r"merecen sus tiros|juega mejor de", r"^El árbitro", r"con \d+ bajas", r"^Goles por",  r" (fuera|en casa): ", r" (lleva|ha ganado|ha perdido) ", r"^Entre ellos")) if re.search(k, t)), 9)
    return {"si": sorted(si, key=peso), "no": sorted(no, key=peso)}


def ordenar(picks: pd.DataFrame, fichas: dict, hist: pd.DataFrame) -> pd.DataFrame:
    """Las combinaciones que pueden salir elegidas, con las que tienen más a favor delante. Todas salen igual de a menudo: es solo para elegir entre iguales."""
    if "apta" not in picks or not (si := picks["apta"].eq(True)).any():
        return picks
    c = picks[si]
    dias = [{"f": "9", "j": [{"fecha": f"{x.Fecha:%Y-%m-%d}", "partido": f"{x.Local} - {x.Visitante}", "k": x.clave, "s": 1} for x in c.itertuples()]}]
    razonar(dias, fichas, {}, hist, "")
    n = np.array([len(j["por"]["si"]) - 2 * len(j["por"]["no"]) if "por" in j else -9 for j in dias[0]["j"]])
    lleno = c["Div"].isin(LIGAS).to_numpy()
    return pd.concat([picks[~si], c.iloc[np.lexsort((np.arange(len(c)), -n, ~lleno))]])
