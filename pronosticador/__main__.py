"""Uso:
  python -m pronosticador hoy                   ranking de los próximos partidos (entrena solo si hace falta)
  python -m pronosticador entrenar              reentrena con todo lo jugado
  python -m pronosticador arbitros --paginas 8  rellena hacia atrás los árbitros de España
  python -m pronosticador backtest --historico Matches.csv
  python -m pronosticador demo --historico Matches.csv --desde 2026-08-28 --hasta 2026-08-31
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

from . import backtest as bt
from . import analisis, arbitros, calendario, casas, combis, copas, datos, jugadores, lectura, registro, web
from .ligas import PRINCIPALES, nombre, pais_de
from .oferta import AQUI, BAJAN, COPAS_OFERTA, FUERTE, HASTA, LIGAS_OFERTA, PRUEBA, PRUEBA_DIA, PRUEBA_DOBLES, MARGEN, PRUEBA_PROBABLE, aqui, cerca, con_ventaja, dobles
from .mercados import CATEGORIAS, Motor
from .modelo import Modelo, preparar
from .ranking import BOMBAZO, NIVELES, bombazos, candidatas, catalogo, compensan, contexto, cuota_minima, elegir, fichas, hora_espanola, lo_mejor, presentar, presentar_dobles, rachas

log = logging.getLogger("pronosticador")
DATOS, WEB = Path(os.getenv("PRON_DATOS", "datos")), Path(os.getenv("PRON_WEB", "web"))
GRANDES = ["E0", "SP1", "I1", "D1", "F1", "UCL", "UEL", "UEC", "E1", "SP2", "SC0", "N1", "P1", "B1", "T1", "G1"]
MODELO, REGISTRO, ARBITROS = DATOS / "modelo.joblib", DATOS / "registro.csv", DATOS / "arbitros.csv"
NOTICIAS = DATOS / "noticias.json"           # las bajas del día, que se escriben cada mañana leyendo las previas
CADUCA_HORAS, VERSION = 20, 16
MADRID = ZoneInfo("Europe/Madrid")


def _roi(v: dict) -> dict:
    return {"n": int(v["n"]), "roi": round(float(v["roi"]), 4), "err": round(float(v["err"]), 4)}


def fiabilidad(f: pd.DataFrame) -> dict:
    """Qué habría pasado con cada nivel del ranking en la prueba a ciegas."""
    out = {"desde": f"{f['Fecha'].min():%Y-%m-%d}", "hasta": f"{f['Fecha'].max():%Y-%m-%d}", "partidos": int(f["i"].nunique()), "niveles": {}}
    grandes = f[f["Div"].isin(PRINCIPALES) & f["ok"].notna()]
    con = grandes[grandes["cuota"].notna()]
    for niv, (_, _, (a, b)) in NIVELES.items():
        top, cat = lo_mejor(f, niv), elegir(f, niv)
        top, cat = top[top["ok"].notna()], cat[cat["ok"].notna()]
        cats = cat.groupby("categoria").agg(n=("ok", "size"), dicho=("p", "mean"), real=("ok", "mean"))
        tramo = con[(con["cuota"] >= a) & (con["cuota"] < b)]
        out["niveles"][niv] = {
            "n": int(len(top)), "dicho": round(float(top["p"].mean()), 4), "real": round(float(top["ok"].mean()), 4),
            "categorias": [{"c": c, "n": int(cats.at[c, "n"]), "dicho": round(float(cats.at[c, "dicho"]), 4), "real": round(float(cats.at[c, "real"]), 4)}
                           for c in CATEGORIAS if c in cats.index and cats.at[c, "n"] >= 100],
            "todas": _roi(bt.rentabilidad(tramo)), "compensan": _roi(bt.rentabilidad(tramo[tramo["cuota"] * tramo["p"] >= 1]))}
    tramo = con[con["cuota"].between(1.15, 2.2999)]
    out["b365"] = {"todas": _roi(bt.rentabilidad(tramo)), "compensan": _roi(bt.rentabilidad(tramo[tramo["cuota"] * tramo["p"] >= 1]))}
    # Solo ligas grandes: en las otras el histórico trae cuotas de cierre, que no son las que se ven al apostar
    b = bombazos(grandes)
    b = b[b["ok"].notna() & b["cuota"].notna() & (b["ventaja"] <= BOMBAZO["errata"])].sort_values("Fecha", kind="stable")
    if len(b) > 1:
        saldo = (b["ok"] * b["cuota_max"] - 1).cumsum()
        out["niveles"]["bombazo"] = {
            "n": int(len(b)), "dicho": round(float(b["p"].mean()), 4), "real": round(float(b["ok"].mean()), 4), "cuota": round(float(b["cuota_max"].mean()), 2),
            "dias": round(float(b["Fecha"].nunique() / f.loc[f["Div"].isin(PRINCIPALES), "Fecha"].nunique()), 3),
            "peor": round(float((saldo.cummax().clip(lower=0) - saldo).max()), 1),
            "roi": {"casa": _roi(bt.rentabilidad(b, "cuota")), "mejor": _roi(bt.rentabilidad(b, "cuota_max"))}}
    return out


def entrenar(hist: pd.DataFrame, temporadas_ciegas=8) -> dict:
    x = preparar(hist)
    fin = int(bt.temporada(x["Fecha"]).max())
    print(f"Entrenando con {len(x):,} partidos hasta el {x['Fecha'].max():%d/%m/%Y}. Tarda unos minutos.", flush=True)
    l = bt.predicciones_ciegas(x, fin - temporadas_ciegas, fin, avisar=lambda m: print("  prueba a ciegas,", m, flush=True), cache=DATOS / "ciegos")
    f = bt.ejecutar(x, l, fin - temporadas_ciegas + 3)
    paquete = {"version": VERSION, "fecha": datetime.now(MADRID), "motor": Motor().ajustar(x.loc[l.index], l),
               "modelo": Modelo().entrenar(x[bt.temporada(x["Fecha"]) >= bt.DESDE]), "fiabilidad": fiabilidad(f), "previo": entrenar_previo(x, fin), "partidos": len(x), "ultimo": f"{x['Fecha'].max():%Y-%m-%d}"}
    MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, MODELO, compress=3)
    return paquete


def entrenar_previo(x: pd.DataFrame, fin: int) -> dict:
    """El modelo para los partidos que aún no tienen cuotas. Se calibra con las dos últimas temporadas, predichas sin verlas."""
    t = bt.temporada(x["Fecha"])
    antes, ult = x[(t < fin - 1) & (t >= bt.DESDE)], x[t >= fin - 1]
    return {"motor": Motor().ajustar(ult, Modelo(mercado=False).entrenar(antes).predecir(ult)), "modelo": Modelo(mercado=False).entrenar(x[t >= bt.DESDE])}


def modelo_vigente(hist: pd.DataFrame) -> dict:
    if MODELO.exists():
        try:
            p = joblib.load(MODELO)
            reciente = (datetime.now(MADRID) - p["fecha"]).total_seconds() < CADUCA_HORAS * 3600
            if p["version"] == VERSION and reciente and p["partidos"] == len(hist):   # con resultados nuevos, aprende ya
                return p
        except Exception as e:  # un modelo corrupto o de otra versión de scikit-learn se rehace
            log.warning("Modelo guardado no utilizable (%s): se reentrena", e)
    return entrenar(hist)


def con_arbitros(hist: pd.DataFrame, paginas=1) -> tuple[pd.DataFrame, str]:
    """La tabla de árbitros al día. Si las webs de las designaciones fallan o cambian, se sigue con lo guardado."""
    try:
        return arbitros.actualizar(ARBITROS, hist, pd.Timestamp(datetime.now(MADRID).date()), paginas)
    except Exception as e:
        log.warning("No se han podido leer las designaciones (%s): sigo sin ellas", e)
        return arbitros.leer(ARBITROS), ""


def predecir(hist: pd.DataFrame, prox: pd.DataFrame, paquete: dict) -> tuple[pd.DataFrame, dict]:
    """Candidatas y contexto de los partidos sin jugar. `hist` solo aporta lo ya jugado."""
    clave = ["Div", "Fecha", "Local", "Visitante"]
    ya = set(map(tuple, hist[clave].itertuples(index=False)))
    prox = prox[[t not in ya for t in map(tuple, prox[clave].itertuples(index=False))]].copy()
    if prox.empty:
        return pd.DataFrame(), {}
    prox[datos.STATS] = float("nan")
    todo = pd.concat([hist.assign(_n=0), prox.assign(_n=1)], ignore_index=True).sort_values(["Fecha", "_n"], kind="stable").reset_index(drop=True)
    x = preparar(todo)
    x = x[x["_n"] == 1]
    l = paquete["modelo"].predecir(x)
    return candidatas(x, l, paquete["motor"], hist), contexto(x, l, paquete["motor"], hist)


def predecir_todo(hist: pd.DataFrame, prox: pd.DataFrame, sin_cuotas: pd.DataFrame, paquete: dict) -> tuple[pd.DataFrame, dict]:
    """Los que ya tienen cuotas y, detrás, los que aún no, cada grupo con su modelo."""
    f, ctx = predecir(hist, prox, paquete)
    f = f.assign(previo=False) if len(f) else f
    if len(sin_cuotas):
        g, cg = predecir(hist, sin_cuotas, paquete["previo"])
        n = max(ctx, default=-1) + 1
        ctx |= {i + n: {**c, "sc": 1} for i, c in cg.items()}
        g = g.assign(i=g["i"] + n, previo=True) if len(g) else g
        f = pd.concat([d for d in (f, g) if len(d)], ignore_index=True) if len(f) + len(g) else f
    return f, ctx


def cabecera(paquete: dict, reg: dict | None, prueba: bool) -> dict:
    return {"generado": f"{datetime.now(MADRID):%Y-%m-%d %H:%M}", "prueba": prueba, "categorias": CATEGORIAS, "mercados": [], "dias": [],
            "modelo": {"fecha": f"{paquete['fecha']:%Y-%m-%d %H:%M}", "partidos": paquete["partidos"], "ultimo": paquete["ultimo"]},
            "oferta": HASTA, "registro": reg,
            "fiabilidad": {**paquete["fiabilidad"], "niveles": {**paquete["fiabilidad"]["niveles"], "ventaja": PRUEBA, "doble": PRUEBA_DOBLES, "mia": PRUEBA_DIA, "probable": {**PRUEBA_PROBABLE, "bajan": BAJAN},  **combis.PRUEBA}},
            "junta": {"rho": combis.RHO, "prudencia": combis.PRUDENCIA, "ligas": LIGAS_OFERTA + COPAS_OFERTA}}


def armar(f: pd.DataFrame, ctx: dict, hist: pd.DataFrame, paquete: dict, reg: dict | None, prueba: bool, por_cat=12) -> dict:
    listas = {"bombazo": bombazos(f), "ventaja": con_ventaja(f)}
    for n in NIVELES:
        listas |= {n: elegir(f, n, por_cat), n + "-top": lo_mejor(f, n), n + "-365": compensan(f, n)}
    racha = rachas(pd.concat(listas.values()).drop_duplicates(["i", "clave", "cara"]), hist)
    info = cabecera(paquete, reg, prueba)
    info["mercados"], par = catalogo(f), dobles(f)
    info["fuerte"] = FUERTE
    varias = combis.mejores(f, por={"combi15": 4, "combi": 4, "combi3": 3, "combi5": 3}, al_dia=None)
    for i, g in varias.groupby("i"):           # las de cada partido, de tipos distintos: o la cuota que se busca, n lo normal en su liga, v lo que se aparta
        ctx.setdefault(i, {})["co"] = [{"k": k, "o": combis.OBJETIVOS[o][0], "p": round(float(p), 3), "n": round(float(n), 3), "v": round(float(v), 3)}
                                       for k, o, p, n, v in zip(g["clave"], g["nivel"], g["p"], g["normal"], g["ventaja"])]
    info["dias"] = [{"fecha": f"{d:%Y-%m-%d}", "partidos": fichas(g, info["mercados"], ctx), "doble": presentar_dobles(par[par["Fecha"] == d]),
                     **{o: presentar(t[t["Fecha"] == d], racha) for o, t in listas.items()}} for d, g in f.groupby("Fecha")]
    return info


def a_apuntar(f: pd.DataFrame) -> pd.DataFrame:
    if "previo" in f:                 # sin cuotas es provisional: se apunta cuando las haya
        f = f[~f["previo"].astype(bool)]
    if f.empty:
        return f.assign(nivel="", ventaja=0.)
    b = bombazos(f)
    return pd.concat([dobles(f), con_ventaja(f), b[b["ventaja"] <= BOMBAZO["errata"]]] + [compensan(f, n=15), combis.mejores(f, por={**dict.fromkeys(combis.OBJETIVOS, 1), "combi15": 3}, al_dia=30)] + [lo_mejor(f, n) for n in NIVELES])


def imprimir(dia: dict, n=5) -> None:
    print(f"\n=== {dia['fecha']} · {len(dia['partidos'])} partidos ===")
    for p in dia["doble"]:
        print(f"  DOBLE {p['v']:+.1%}  {' + '.join(q['apuesta'] for q in p['p'])}  cuota {p['b365']:.2f}, mínima {p['cuota_min']:.2f}")
    for p in dia["ventaja"]:
        print(f"  VENTAJA {p['v']:+.1%}  {p['apuesta']}  [{p['partido']}, {p['liga']}]  Bet365 {p['b365']:.2f}, mínima {p['cuota_min']:.2f}")
    for p in dia["bombazo"]:
        print(f"  BOMBAZO  {p['apuesta']}  [{p['partido']}, {p['liga']}]  {p['cuota']:.2f} en {next(iter(p['casas']))}, tocaría {p['cuota_min']:.2f}")
    for niv in NIVELES:
        print(f"\nCuota {int(niv[1:]) / 100:.2f}")
        for p in dia[niv + "-top"][:n]:
            fin = {1: "  ACIERTO", 0: "  FALLO"}.get(p.get("acierto"), "")
            print(f"  {p['prob']:.0%}  {p['apuesta']}  [{p['partido']}, {p['liga']}]  cuota mínima {p['cuota_min']:.2f}{fin}")


def ultimos_precios(t: pd.DataFrame, prox: pd.DataFrame, vistos: dict) -> dict:
    """{(liga, local, visitante, clave): (cuota, hora)} de cada victoria, con el precio más reciente de todos los que se conocen."""
    out, v = {}, casas.version()
    fd = datos.fecha_cuotas(DATOS / "csv")
    if fd and len(prox) and {"O1", "O2"} <= set(prox):
        for x in prox[["Div", "Local", "Visitante", "O1", "O2"]].itertuples(index=False, name=None):
            out |= {(*x[:3], k): (aqui(x[0], float(q)), fd) for k, q in (("1X2:0", x[3]), ("1X2:2", x[4])) if q == q}
    for otros in ({k: (aqui(k[0], q), v["f"]) for k, q in casas.precios(t).items()} if v else {}, vistos):
        out |= {k: x for k, x in otros.items() if x[1] >= out.get(k, (0, ""))[1]}
    return out


def para_la_tarea(ruta: Path, info: dict, r: pd.DataFrame, hoy: str, destacan: list[dict] = ()) -> None:
    """`hoy.json`: todos los partidos de hoy que quedan por jugar, con lo que se sabe de cada uno, lo que más destaca de todo el mercado (`destacan`), cuántos hay de cada país y cuántos en las ligas grandes. Lo lee la tarea que los analiza."""
    try:
        antes = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        antes = {}
    dia = next((d for d in info["dias"] if d["fecha"] == hoy), {"partidos": []})
    n = sum(p["div"] in GRANDES for p in dia["partidos"])
    mias = r[(r["fecha"] == hoy) & (r["mia"] > 0) & r["acierto"].isna() & (r["anulado"] == 0)] if len(r) else r
    out, paises = [], {}
    for p in dia["partidos"]:
        m = f"{p['l']} - {p['v']}"
        g = mias[(mias["local"] == p["l"]) & (mias["visitante"] == p["v"])] if len(mias) else mias
        px = [k for k in g.loc[g["mia"] != 3, "clave"] if k in ("1X2:0", "1X2:2")] if len(g) else []
        px += [c["k"] for c in info.get("cerca", []) if c["fecha"] == hoy and c["partido"] == m and c["k"] not in px]
        j = any(x.get("e") for x in p["e"].get("j", []))
        ps = pais_de(p["div"])
        paises[ps] = paises.get(ps, 0) + 1
        out.append({"partido": m, "pais": ps, "div": p["div"], "liga": nombre(p["div"]), "hora": p["hora"], "elegidas": sorted(set(g["clave"])) if len(g) else [], "precio": sorted(set(px)), **({"jugadores": 1} if j else {}), "datos": lectura.dossier(p, info.get("mercados", []))})
    out.sort(key=lambda x: (GRANDES.index(x["div"]) if x["div"] in GRANDES else 99, x["hora"]))         # por lo que importa el partido, no por lo que paga
    d = {"fecha": hoy, "generado": info["generado"], "grandes": max(n, antes.get("grandes", 0) if antes.get("fecha") == hoy else 0), "quedan": len(dia["partidos"]),
         "total": max(len(dia["partidos"]), antes.get("total", 0) if antes.get("fecha") == hoy else 0),
         "paises": dict(sorted(paises.items(), key=lambda x: -x[1])), "destacan": list(destacan), "partidos": out}
    # un partido por línea: son todos los del día, y así el fichero ocupa la tercera parte
    txt = lambda v: "[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in v) + "\n]" if isinstance(v, list) and v else json.dumps(v, ensure_ascii=False)
    ruta.write_text("{" + ",\n".join(f"{json.dumps(k)}: {txt(v)}" for k, v in d.items()) + "}\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pronosticador", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orden", choices=["hoy", "entrenar", "arbitros", "backtest", "demo"])
    ap.add_argument("--historico", help="Matches.csv del histórico público")
    ap.add_argument("--desde")
    ap.add_argument("--hasta")
    ap.add_argument("--paginas", type=int, default=1)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    if a.orden in ("backtest", "demo"):
        if not a.historico:
            ap.error("falta --historico")
        hist = datos.cargar_historico(a.historico)
        if a.orden == "backtest":
            fb = entrenar(hist)["fiabilidad"]
            for niv, v in fb["niveles"].items():
                print(f"\n{niv}: {v['n']:,} pronósticos a ciegas, decía {v['dicho']:.1%}, acertó {v['real']:.1%}")
                for c in v.get("categorias", []):
                    print(f"  {c['c']:<27}{c['n']:>6}   decía {c['dicho']:.1%}   acertó {c['real']:.1%}")
            return 0
        if not (a.desde and a.hasta):
            ap.error("demo necesita --desde y --hasta")
        d0, d1 = pd.Timestamp(a.desde), pd.Timestamp(a.hasta)
        antes, dias = hist[hist["Fecha"] < d0], hist[hist["Fecha"].between(d0, d1)]
        paquete = entrenar(antes.reset_index(drop=True))
        f, ctx = predecir(antes, dias, paquete)
        # solo ahora se miran los resultados, para poner acierto o fallo
        from .mercados import Mercado, acierto, resultados
        clave = ["Div", "Fecha", "Local", "Visitante"]
        dias = dias.reset_index(drop=True)
        res = resultados(dias)
        pos = f[clave].merge(dias[clave].assign(pos=range(len(dias))), on=clave, how="left")["pos"].to_numpy()
        for (k, cara), g in f.groupby(["clave", "cara"]):
            y = acierto(Mercado(k, "", ""), *res)[pos[g.index]]
            f.loc[g.index, "ok"] = y if cara else 1 - y
        info = armar(f, ctx, antes, paquete, None, True)
    else:
        hist = datos.descargar(DATOS / "csv")
        tabla, desig = con_arbitros(hist, a.paginas)
        if a.orden == "arbitros":
            print(tabla.tail(25).to_string(index=False))
            return 0
        hist = arbitros.poner(hist, tabla)
        if a.orden == "entrenar":
            entrenar(hist)
            return 0
        paquete = modelo_vigente(hist)
        ahora = datetime.now(MADRID)
        dos = casas.dos_goles(DATOS / "csv", hist, LIGAS_OFERTA)
        r0, nn = registro.leer(REGISTRO), analisis.noticias(NOTICIAS)       # de las copas y ligas sin histórico, los resultados de las que tengan algo apuntado o analizado hace poco
        desde = f"{ahora - pd.Timedelta(days=20):%Y-%m-%d}"
        vistas = (set(r0.loc[r0["fecha"] >= desde, "div"]) if len(r0) else set()) | {str(v.get("d") or "") for (d, _), v in nn.items() if d >= desde}
        vistas &= set(copas.TODAS)
        jugadas = copas.resultados(DATOS / "csv", hist, vistas)
        dos |= copas.dos_goles(DATOS / "csv", hist, jugadas, set(COPAS_OFERTA) & vistas)
        con_copas = pd.concat([hist, jugadas], ignore_index=True) if len(jugadas) else hist
        registro.liquidar(REGISTRO, con_copas, dos)
        t = casas.cuotas(DATOS / "csv", hist, pd.Timestamp(ahora))
        tc = copas.cuotas(DATOS / "csv", hist, pd.Timestamp(ahora))
        publicados = datos.proximos(DATOS / "csv")
        prox = datos.sin_empezar(publicados, pd.Timestamp(ahora))
        mas = casas.partidos(t, prox)
        prox = pd.concat([prox, mas], ignore_index=True) if len(mas) else prox
        sin = calendario.adelanto(DATOS / "csv", hist, pd.concat([publicados, mas], ignore_index=True), pd.Timestamp(ahora))       # con los ya empezados: el calendario a veces no trae la hora y volvían a salir
        tabla = arbitros.de_noticias(tabla, nn, prox, hist) if len(prox) else tabla
        f, ctx = predecir_todo(hist, arbitros.poner(prox, tabla), arbitros.poner(sin, tabla), paquete)
        fc, cc = copas.predecir(tc, hist, paquete["motor"])
        if len(fc):
            n = max(ctx, default=-1) + 1
            ctx |= {i + n: {**c, "cp": 1} for i, c in cc.items()}
            fc = fc.assign(i=fc["i"] + n, previo=False)
            f, t = pd.concat([f, fc], ignore_index=True) if len(f) else fc, pd.concat([t, tc], ignore_index=True)
        f = casas.poner(f, t)
        if f.empty:
            print("No hay partidos próximos publicados. La web se actualiza igualmente.")
            r = registro.leer(REGISTRO)
            info = cabecera(paquete, registro.resumen(r), False)
        else:
            u = f.drop_duplicates("i").set_index("i")[["Fecha", "Div", "Local", "Visitante"]]
            sube = f[f["sube"].notna()].pivot_table(index="i", columns="clave", values="sube")
            for i, an in zip(u.index, analisis.datos_de(u.reset_index(drop=True), hist, copas.agenda(DATOS / "csv", hist, pd.Timestamp(ahora))).values()):
                if i in sube.index:                # lo que mueven los remates la probabilidad de cada uno
                    an["s"] = [round(float(sube.at[i, k]), 4) for k in ("1X2:0", "1X2:2")]
                ctx[i] = {**ctx.get(i, {}), "an": an, **({"no": no} if (no := nn.get((f"{u.at[i, 'Fecha']:%Y-%m-%d}", f"{u.at[i, 'Local']} - {u.at[i, 'Visitante']}"))) else {})}
            suyo = {(f"{x.Fecha:%Y-%m-%d}", f"{x.Local} - {x.Visitante}"): (x.Div, x.Local, x.Visitante) for x in u.itertuples()}
            m = f["Div"].isin(AQUI) & f["clave"].isin(["1X2:0", "1X2:2"]) & (f["cara"] == 1) & f["cuota"].notna()
            f.loc[m, "cuota"] = [aqui(d, q) for d, q in zip(f.loc[m, "Div"], f.loc[m, "cuota"])]
            for (*k, c), (q, _) in (vistos := analisis.precios(nn, suyo)).items():      # la cuota vista esta mañana manda sobre la guardada: con ella se elige
                f.loc[(f["Div"] == k[0]) & (f["Local"] == k[1]) & (f["Visitante"] == k[2]) & (f["clave"] == c) & (f["cara"] == 1), "cuota"] = q
            fichas_ = {k: (d[0], ctx[i].get("an", {}), ctx[i].get("arb")) for i, (k, d) in zip(u.index, suyo.items())}
            registro.apuntar(REGISTRO, analisis.ordenar(a_apuntar(f), fichas_, hist), f"{ahora:%Y-%m-%d %H:%M}", repone=(casas.version() or {}).get("f", "") >= f"{ahora - pd.Timedelta(hours=12):%Y-%m-%d %H:%M}")
            ultimos = ultimos_precios(t, prox, vistos)
            r = registro.mirar(REGISTRO, ultimos, {(*k, c): q for k, v in nn.items() for c, q in (v.get("q") or {}).items()}, f"{ahora:%Y-%m-%d %H:%M}")
            info = armar(f, ctx, hist, paquete, registro.resumen(r), False)
            info["cerca"] = [{"fecha": x.pop("f"), "hora": hora_espanola(x.pop("Hora")), "liga": nombre(x["div"]), **x, "cuota_min": cuota_minima(x["prob"] / (1 + MARGEN))} for x in cerca(f, ultimos)]
            info["coste"], nuevos = casas.coste(f), set(pd.concat([mas, tc])[casas.PARTIDO].itertuples(index=False, name=None))
            for d in info["dias"]:             # días en los que todas las cuotas son de open-matchday: su hora es otra
                con = [(p["div"], p["l"], p["v"]) in nuevos for p in d["partidos"] if not p["e"].get("sc")]
                if con and all(con):
                    d["om"] = 1
        info["jugados"] = registro.jugados(con_copas, pd.Timestamp(ahora.date()), dos)
        info |= {"elegidas": registro.elegidas(r, 2), "altas": registro.elegidas(r, 1), "combis": registro.combis(r), "casas": casas.version(), "cuotas": datos.fecha_cuotas(DATOS / "csv"), "fuente": datos.fuente(DATOS / "csv"), "designaciones": desig}
        if not f.empty:
            info["jugadores"] = jugadores.poner(info["dias"], DATOS / "csv", hist, nn, pd.Timestamp(f"{ahora:%Y-%m-%d %H:%M}"), REGISTRO.with_name("jugadores.csv"))
            onces = {(d["fecha"], f"{p['l']} - {p['v']}"): jugadores.puntos_del_once(p["e"]["l"], p["e"]["on"]) for d in info["dias"] for p in d["partidos"] if p["e"].get("on")}
            for d in info["elegidas"]["dias"]:
                for x in d["j"]:
                    p = x["p"][0]
                    if len(x["p"]) == 1 and p["k"] in ("1X2:0", "1X2:2") and "ok" not in p and (o := onces.get((p["fecha"], p["partido"]))):
                        for y in (p, x):
                            jugadores.con_el_once(y, p["k"] == "1X2:2", o, MARGEN, cuota_minima)
            for x in info.get("cerca", []):
                if o := onces.get((x["fecha"], x["partido"])):
                    jugadores.con_el_once(x, x["k"] == "1X2:2", o, MARGEN, cuota_minima)
            for g in ("elegidas", "altas", "combis"):
                analisis.razonar(info[g]["dias"], fichas_, nn, hist, f"{ahora:%Y-%m-%d}")
        info["sinhist"] = [d for d in copas.OTRAS if any(p["div"] == d for x in info["dias"] for p in x["partidos"])]
        info["lecturas"] = lectura.reunir(nn, con_copas, info["dias"])
        para_la_tarea(REGISTRO.with_name("hoy.json"), info, r, f"{ahora:%Y-%m-%d}", lectura.criba(f, hist, f"{ahora:%Y-%m-%d}", f"{ahora:%Y-%m-%d %H:%M}") if len(f) else [])
    for d in info["dias"]:
        imprimir(d)
    print(f"\nPágina: {web.escribir(info, WEB)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
