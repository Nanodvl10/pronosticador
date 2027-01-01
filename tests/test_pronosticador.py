import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pronosticador import calendario, casas, combis, datos, ratings, registro
from pronosticador import __main__ as app
from pronosticador.__main__ import predecir
from pronosticador.cuotas import goles_implicitos, poisson, sin_margen
from pronosticador.mercados import Motor, _nb, matriz_goles
from pronosticador.modelo import Lineal, Modelo, preparar
from pronosticador.ranking import BOMBAZO, NIVELES, bombazos, candidatas, catalogo, compensan, cuota_minima, elegir, fichas, forma, hora_espanola, lo_mejor, presentar, presentar_dobles, rachas


@pytest.fixture(scope="module")
def liga():
    """Tres temporadas inventadas de dos ligas: LaLiga con todo y Noruega solo con goles y cuotas."""
    rng, filas = np.random.default_rng(1), []
    for div in ("SP1", "NOR"):
        fuerza = rng.normal(0, .25, 20)
        for t in range(3):
            for k in range(38):
                orden = rng.permutation(20)
                for a, b in orden.reshape(-1, 2):
                    lh, la = 1.5 * np.exp(fuerza[a] - fuerza[b]), 1.2 * np.exp(fuerza[b] - fuerza[a])
                    p, q = poisson([lh])[0], poisson([la])[0]
                    m = np.outer(p, q)
                    w, d, l = np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()
                    g = {"Div": div, "Fecha": pd.Timestamp(2020 + t, 8, 1) + pd.Timedelta(days=7 * k), "Local": f"E{a}", "Visitante": f"E{b}",
                         "GH": rng.poisson(lh), "GA": rng.poisson(la), "O1": .95 / w, "OX": .95 / d, "O2": .95 / l}
                    g |= {"M1": g["O1"] * 1.04, "MX": g["OX"] * 1.04, "M2": g["O2"] * 1.04}
                    if div == "SP1":
                        g |= {"H1H": rng.binomial(g["GH"], .45), "H1A": rng.binomial(g["GA"], .45), "O25": 1.9, "U25": 1.9, "MO25": 1.95, "MU25": 1.95}
                        for s, h, v in (("T", 4.7, 3.9), ("C", 5.4, 4.5), ("Y", 1.9, 2.2), ("F", 11, 12)):
                            g[s + "H"], g[s + "A"] = rng.poisson(h), rng.poisson(v)
                        g |= {"SH": 2 * g["TH"] + 3, "SA": 2 * g["TA"] + 3, "RH": 0, "RA": 0}
                    filas.append(g)
    return datos.limpiar(pd.DataFrame(filas))


@pytest.fixture(scope="module")
def motor(liga):
    x = preparar(liga)
    corte = x["Fecha"] < "2022-08-01"
    mod = Modelo().entrenar(x[corte])
    l = mod.predecir(x[~corte])
    return mod, Motor().ajustar(x[~corte], l), x[~corte], l


def test_no_se_cuela_el_futuro(liga):
    """Cambiar un resultado no altera nada de ese día ni de antes, y sí lo de después."""
    otro, dia = liga.copy(), liga["Fecha"].unique()[50]
    otro.loc[otro["Fecha"] == dia, datos.STATS] = 9.0
    a, b = ratings.calcular(liga), ratings.calcular(otro)
    antes = (liga["Fecha"] <= dia).to_numpy()
    pd.testing.assert_frame_equal(a[antes], b[antes])
    assert not np.allclose(a[~antes]["Gh_c"], b[~antes]["Gh_c"])


def test_exige_orden(liga):
    with pytest.raises(ValueError):
        ratings.calcular(liga.iloc[::-1])


def test_sin_margen():
    p = sin_margen([1.5, np.nan], [4.2, 3], [7, 3])
    assert p[0].sum() == pytest.approx(1) and p[0, 0] > p[0, 1] > p[0, 2]
    assert np.isnan(p[1]).all()


def test_goles_implicitos_recupera_lo_que_puse():
    lh, la = 1.9, .9
    m = np.outer(poisson([lh])[0], poisson([la])[0])
    i, j = np.indices(m.shape)
    a, b = goles_implicitos([m[i > j].sum()], [m[i < j].sum()], [m[i + j > 2.5].sum()], [2.5])
    assert a[0] == pytest.approx(lh, abs=.02) and b[0] == pytest.approx(la, abs=.02)


def test_distribuciones_suman_uno():
    assert _nb([9.8], 20., 45).sum() == pytest.approx(1, abs=1e-6)
    assert matriz_goles([1.6], [1.1], -.05).sum() == pytest.approx(1)


def test_probabilidades_coherentes(motor):
    _, mt, x, l = motor
    p = {m.clave: v for m, v in mt.probabilidades(x, l).items()}
    assert all(((v[~np.isnan(v)] > 0) & (v[~np.isnan(v)] < 1)).all() for v in p.values())
    np.testing.assert_allclose(p["1X2:0"] + p["1X2:1"] + p["1X2:2"], 1)
    np.testing.assert_allclose(p["DO:2"], p["1X2:0"] + p["1X2:1"])
    assert (p["G1.5"] >= p["G2.5"]).all() and (p["C8.5"] >= p["C9.5"]).all()


def test_liga_sin_corners_no_da_corners(motor, liga):
    _, mt, x, l = motor
    f = candidatas(x, l, mt, liga)
    assert "Córners" not in set(f.loc[f["Div"] == "NOR", "categoria"])
    assert {"Córners", "Tarjetas", "Resultado"} <= set(f.loc[f["Div"] == "SP1", "categoria"])


def test_ranking(motor, liga):
    _, mt, x, l = motor
    f = candidatas(x, l, mt, liga)
    for niv, (a, b, _) in NIVELES.items():
        t, u = elegir(f, niv), lo_mejor(f, niv)
        for v in (t, u):
            assert len(v) and v["p"].between(a, b).all() and not (v["cuota"] < 1 / b - 1e-9).any()
        assert t.groupby(["Fecha", "categoria"]).size().max() <= 5 and not t.duplicated(["Fecha", "categoria", "i"]).any()
        assert u.groupby("Fecha").size().max() <= 10 and not u.duplicated(["Fecha", "i"]).any()


def test_cuota_minima_nunca_pierde():
    for p in np.linspace(.05, .95, 50):
        assert p * cuota_minima(p) >= 1


def test_partidos_por_jugar(motor, liga):
    """El camino diario da lo mismo que el backtest y no usa el resultado aunque venga en el fichero."""
    mod, mt, x, _ = motor
    corte = liga["Fecha"].max()
    hist, prox = liga[liga["Fecha"] < corte], liga[liga["Fecha"] == corte]
    f, ctx = predecir(hist, prox, {"modelo": mod, "motor": mt})
    assert set(f["i"]) <= set(ctx) and all("C" not in c for c, d in zip(ctx.values(), prox["Div"]) if d == "NOR")
    y = x[x["Fecha"] == corte]
    g = candidatas(y, mod.predecir(y), mt, hist)
    c = ["Div", "Local", "clave", "cara"]
    m = f.merge(g, on=c)
    assert len(m) == len(f) == len(g)
    np.testing.assert_allclose(m["p_x"], m["p_y"], atol=1e-9)
    assert predecir(liga, prox, {"modelo": mod, "motor": mt})[0].empty   # ya jugados


def test_registro(tmp_path, motor, liga):
    mod, mt, *_ = motor
    corte, ruta = liga["Fecha"].max(), tmp_path / "r.csv"
    prox = liga[liga["Fecha"] == corte]
    t = app.a_apuntar(predecir(liga[liga["Fecha"] < corte], prox, {"modelo": mod, "motor": mt})[0])
    registro.apuntar(ruta, t, "ahora")
    n = len(registro.apuntar(ruta, t.assign(p=.99), "luego"))
    r = registro.leer(ruta)
    assert n == len(r) and r["prob"].max() < .95 and registro.resumen(r)["n"] == 0
    r = registro.liquidar(ruta, liga)
    assert (r["acierto"].isin([0, 1]) | r["clave"].str.startswith("EN") & (r["anulado"] == 1)).all()          # los empates que devuelven no cuentan
    r = r[r["anulado"] == 0]
    n = 0
    for uno in r[r["clave"].isin(["1X2:0", "DO:0", "G2.5"])].itertuples():
        q = prox[(prox["Local"] == uno.local) & (prox["Div"] == uno.div)].iloc[0]
        real = {"1X2:0": q["GH"] > q["GA"], "DO:0": q["GH"] <= q["GA"], "G2.5": (q["GH"] + q["GA"] > 2.5) == bool(uno.cara)}[uno.clave]
        assert uno.acierto == float(real)
        n += 1
    assert n


def test_formato_football_data():
    raw = pd.DataFrame({"\ufeffDiv": ["SP1", "SP1"], "Date": ["29/08/2026", "30/08/26"], "Time": ["21:00", "18:30"], "HomeTeam": ["Betis", "Getafe"],
                        "AwayTeam": ["Celta", "Girona"], "FTHG": [2, 0], "FTAG": [1, 0], "HC": [7, 3], "AC": [4, 99], "HST": [5, 20], "HS": [12, 4], "AS": [9, 9], "AST": [3, 3],
                        "B365H": [2.0, 2.2], "B365D": [3.4, 3.2], "B365A": [3.8, .5], "MaxH": [2.1, 2.3], "B365>2.5": [1.9, np.nan], "B365<2.5": [1.9, np.nan], "Avg>2.5": [1.8, 2.2], "Avg<2.5": [2.0, 1.7]})
    d = datos.normalizar_fd(raw)
    assert list(d["Fecha"].dt.day) == [29, 30] and d.loc[0, "CH"] == 7 and d.loc[0, "M1"] == 2.1
    assert np.isnan(d.loc[1, "CA"]) and np.isnan(d.loc[1, "TH"]) and np.isnan(d.loc[1, "O1"])   # erratas fuera
    assert d.loc[1, "O25"] == 2.2                                                                # usa la media si falta Bet365


def test_formato_liga_extra():
    raw = pd.DataFrame({"Country": ["Norway"], "League": ["Eliteserien"], "Season": [2026], "Date": ["01/05/2026"], "Time": ["18:00"], "Home": ["Brann"],
                        "Away": ["Molde"], "HG": [1], "AG": [1], "AvgCH": [2.1], "AvgCD": [3.5], "AvgCA": [3.4], "MaxCH": [2.2], "MaxCD": [3.6], "MaxCA": [3.6]})
    d = datos.normalizar_fd(raw, "NOR")
    assert d.loc[0, "O1"] == 2.1 and d.loc[0, "M2"] == 3.6 and np.isnan(d.loc[0, "CH"])


def test_hora():
    assert hora_espanola("17:30") == "18:30" and hora_espanola("23:15").startswith("00:15") and hora_espanola("") == ""


def test_descarta_los_empezados():
    d = pd.DataFrame({"Fecha": pd.to_datetime(["2026-12-23"] * 3 + ["2026-12-22"]), "Hora": ["18:00", "19:45", "", "20:00"], "Local": list("abcd")})
    ahora = pd.Timestamp("2026-12-23 19:30", tz="Europe/Madrid")       # 18:30 en Londres
    assert list(datos.sin_empezar(d, ahora)["Local"]) == ["b", "c"]


def test_fichas(motor, liga):
    _, mt, x, l = motor
    f = candidatas(x, l, mt, liga)
    dia = f[f["Fecha"] == f["Fecha"].min()]
    cat = catalogo(dia)
    ks = [m["k"] for m in cat]
    fs = fichas(dia, cat)
    assert len(fs) == dia["i"].nunique() and fs[0]["div"] == "SP1" and fs[-1]["div"] == "NOR"
    for m in fs:
        assert len(m["p"]) == len(ks) and sum(m["p"][ks.index(f"1X2:{c}")] for c in range(3)) == pytest.approx(1, abs=.002)
        assert (m["p"][ks.index("C9.5")] is None) == (m["div"] == "NOR")


def test_vigilancia_por_categoria():
    r = pd.DataFrame({"fecha": "2026-12-23", "div": "E0", "local": "a", "visitante": "b", "apuesta": "x", "prob": .72, "anulado": 0, "nivel": "c150",
                      "categoria": ["Córners"] * 100 + ["Goles"] * 100, "acierto": [1.] * 50 + [0.] * 50 + [1.] * 70 + [0.] * 30})
    obs = {c["c"]: c["observar"] for c in registro.resumen(r)["categorias"]}
    assert obs == {"Córners": True, "Goles": False}


def test_arbitros():
    """Uno saca el doble que el otro: se nota, no se usa su propio partido y sin árbitro no hay dato."""
    n = 400
    d = pd.DataFrame({"Div": "E0", "Fecha": pd.date_range("2020-08-01", periods=n), "Local": [f"E{i % 10}" for i in range(n)], "Visitante": [f"E{(i + 3) % 10}" for i in range(n)],
                      "Arbitro": ["Mike Dean" if i % 2 else "Mr. A Taylor" for i in range(n)], "GH": 1, "GA": 1, "YH": [3 if i % 2 else 1 for i in range(n)], "YA": 2, "RH": 0, "RA": 0})
    d.loc[n - 1, "Arbitro"] = None
    d = datos.limpiar(d)
    assert set(d["Arbitro"]) == {"M DEAN", "A TAYLOR", ""}
    s = ratings.severidad(d, ratings.calcular(d))
    assert s["arb"].iloc[0] == 0 and s["arb"].iloc[-3] > .1 and s["arb"].iloc[-2] < -.1 and np.isnan(s["arb"].iloc[-1])
    otro = d.copy()
    otro.loc[200, "YH"] = 9
    np.testing.assert_allclose(ratings.severidad(otro, ratings.calcular(otro))["arb"][:201], s["arb"][:201])


def test_designaciones(monkeypatch, tmp_path):
    """El acta de la RFEF y la página de la Lega: equipos seguidos, nombres cortos, tocayos y tablas que se guardan."""
    from pronosticador import arbitros as A
    acta = """20-12-2026 Rayo Vallecano de Madrid Málaga CF 14:00
Árbitro:Adrián Cordero 4º Árbitro:Pedro Oreiro
A. Asistente 1: Israel Bárcena VAR: Iván Caparrós
Oficial Informador: Óliver De La Fuente | TV Observer Árbitro: Rubén Eiriz
20-12-2026 RC Deportivo Real Madrid CF 21:00
Árbitro:José María Sánchez 4º Árbitro:Nadie Más
20-12-2026 Real Madrid CF Málaga CF 21:00
Árbitra: Marta Huerta 4º Árbitro:Otro Cualquiera"""
    lega = """<p><b>CAGLIARI – MILAN</b> <em>Sabato 02/01 h. 20.45</em></p><p>LA PENNA</p><p>ROSSI L. – BARONE</p>
<p>COMO – UDINESE (Domenica 03/01 h. 12.30)</p><p>GALIPO’ (ZINGARELLI – MORO) IV: PAIRETTO</p>"""
    assert [x[1:] for x in A.leer_rfef(acta)] == [("Rayo Vallecano de Madrid Málaga CF", "Adrián Cordero"), ("RC Deportivo Real Madrid CF", "José María Sánchez"), ("Real Madrid CF Málaga CF", "Marta Huerta")]
    assert A.leer_lega(lega, pd.Timestamp("2026-12-30")) == [(pd.Timestamp("2027-01-02"), "CAGLIARI – MILAN", "LA PENNA"), (pd.Timestamp("2027-01-03"), "COMO – UDINESE", "GALIPO’")]
    assert A.leer_lega(lega, pd.Timestamp("2025-12-30")) == []          # el 2 de enero de 2026 fue viernes: es de otra temporada
    assert A.equipos("Real Sociedad de Fútbol Athletic Club", ["Real Madrid", "Sociedad", "Ath Bilbao", "Ath Madrid"]) == ("Sociedad", "Ath Bilbao")
    con = {"José María Sánchez Martínez": 80, "José María Sánchez Santos": 1, "Manuel Ángel Pérez Lima": 9, "Manuel Ángel Pérez Hernández": 9, "Alejandro José Hernández Hernández": 5}
    assert A.identificar("José María Sánchez", con) == "José María Sánchez Martínez" and A.identificar("Alejandro Hernández", con) == "Alejandro José Hernández Hernández"
    assert A.identificar("Manuel Ángel Pérez", con) == "" and A.identificar("Pepe Nuevo", con) == "Pepe Nuevo"
    h = pd.DataFrame({"Div": ["SP1"] * 4 + ["I1"] * 4, "Fecha": pd.Timestamp("2026-10-01"), "Local": ["Vallecano", "Malaga", "La Coruna", "Real Madrid", "Cagliari", "Milan", "Como", "Udinese"],
                      "Visitante": ["Malaga", "Vallecano", "Real Madrid", "La Coruna", "Milan", "Cagliari", "Udinese", "Como"], "Arbitro": ""})
    monkeypatch.setattr(A, "_pide", lambda u: b'<a href="/es/noticias/designaciones-estos-son-los-arbitros-x">' if u.endswith(A.LISTA) else None)
    monkeypatch.setattr(A, "_de_rfef", lambda lista: [("SP1", A.leer_rfef(acta))])
    monkeypatch.setattr(A, "_de_lega", lambda hoy: [("I1", A.leer_lega(lega, hoy))])
    for _ in range(2):                                     # leer dos veces lo mismo no duplica
        t, marca = A.actualizar(tmp_path / "a.csv", h, pd.Timestamp("2026-12-30"))
    assert len(t) == len(A.leer(tmp_path / "a.csv")) == 5 and len(marca) == 32
    p = A.poner(h, A.leer(tmp_path / "a.csv"))
    assert list(p["Arbitro"]) == ["Adrián Cordero", "", "José María Sánchez", "", "La Penna", "", "Galipo’", ""]
    assert (A.poner(h.assign(Arbitro="M DEAN"), t)["Arbitro"] == "M DEAN").all()
    monkeypatch.setattr(A, "_pide", lambda u: None)          # webs caídas
    monkeypatch.undo()


def test_historial_cupo_y_anulados(tmp_path, motor, liga):
    """Aunque el ranking cambie, solo cuentan los 5 primeros; y un partido que no llega a jugarse se anula."""
    mod, mt, *_ = motor
    corte, ruta = liga["Fecha"].max(), tmp_path / "r.csv"
    f = predecir(liga[liga["Fecha"] < corte], liga[liga["Fecha"] == corte], {"modelo": mod, "motor": mt})[0]
    a = registro.apuntar(ruta, app.a_apuntar(f), "1")
    b = registro.apuntar(ruta, app.a_apuntar(f.assign(p=lambda d: 1 - (1 - d["p"]) * .93)), "2")
    assert b[b["nivel"].isin(list(NIVELES))].groupby(["fecha", "nivel"]).size().max() <= 10
    assert a[registro.ID + ["prob"]].values.tolist() == b[registro.ID + ["prob"]].iloc[:len(a)].values.tolist()
    sin = liga[(liga["Fecha"] < corte)]
    r = registro.liquidar(ruta, sin)
    assert r["acierto"].isna().all() and (r["anulado"] == 0).all()                      # aún es pronto
    luego = pd.concat([sin, liga[liga["Fecha"] < corte].tail(1).assign(Fecha=corte + pd.Timedelta(days=30))])
    r = registro.liquidar(ruta, luego)
    assert (r["anulado"] == 1).all() and {k: v for k, v in registro.resumen(r).items() if k != "dobles"} == {"n": 0, "pendientes": 0, "espera": []}


def test_partido_movido_un_dia(tmp_path, motor, liga):
    mod, mt, *_ = motor
    corte, ruta = liga["Fecha"].max(), tmp_path / "r.csv"
    registro.apuntar(ruta, app.a_apuntar(predecir(liga[liga["Fecha"] < corte], liga[liga["Fecha"] == corte], {"modelo": mod, "motor": mt})[0]), "1")
    movido = liga.assign(Fecha=liga["Fecha"].where(liga["Fecha"] < corte, corte + pd.Timedelta(days=1)))
    r = registro.liquidar(ruta, movido)
    assert (r["acierto"].notna() | (r["anulado"] == 1) & r["clave"].str.startswith("EN")).all()


def test_historial_antiguo_sin_columna_anulado(tmp_path):
    (tmp_path / "r.csv").write_text("fecha,div,local,visitante,categoria,clave,cara,apuesta,prob,cuota,apuntado,acierto\n2026-12-23,SC1,Ayr,Morton,Goles,G2.5,1,x,0.7,,a,\n")
    r = registro.leer(tmp_path / "r.csv")
    assert r["anulado"].tolist() == [0] and r["nivel"].tolist() == ["media"]


def test_rachas_y_forma():
    """Ayr: 3 victorias (una fuera) y 1 derrota. Se cuentan igual jugase donde jugase."""
    d = datos.limpiar(pd.DataFrame({"Div": "SC1", "Fecha": pd.to_datetime(["2026-12-01", "2026-12-05", "2026-12-09", "2026-12-12"]), "Local": ["Ayr", "X", "Ayr", "Ayr"],
                                    "Visitante": ["X", "Ayr", "Morton", "Morton"], "GH": [2, 0, 0, 3], "GA": [0, 1, 1, 0], "CH": [8, 2, 3, 9], "CA": [1, 7, 6, 2]}))
    t = pd.DataFrame({"i": 0, "Div": "SC1", "Local": "Ayr", "Visitante": "Morton", "clave": ["1X2:0", "Ch4.5", "G2.5"], "cara": [1, 1, 0]})
    r = rachas(t, d)
    assert r[(0, "1X2:0", 1)] == [3, 4, 1, 2] and r[(0, "Ch4.5", 1)] == [3, 4, 1, 2] and r[(0, "G2.5", 0)] == [3, 4, 1, 2]
    assert forma(t.head(1), d) == {0: ["GGPG", "GP"]}


def test_reentrena_si_hay_resultados_nuevos(monkeypatch, tmp_path, liga):
    import joblib
    monkeypatch.setattr(app, "MODELO", tmp_path / "m.joblib")
    monkeypatch.setattr(app, "entrenar", lambda h: "nuevo")
    joblib.dump({"version": app.VERSION, "fecha": app.datetime.now(app.MADRID), "partidos": len(liga)}, tmp_path / "m.joblib")
    assert app.modelo_vigente(liga) != "nuevo"
    assert app.modelo_vigente(liga.iloc[:-1]) == "nuevo"
    (tmp_path / "m.joblib").write_bytes(b"roto")
    assert app.modelo_vigente(liga) == "nuevo"


def test_web_caida(monkeypatch, tmp_path):
    """Sin conexión y sin copia no hay partidos, pero nada revienta; con copia, se usa."""
    import requests
    monkeypatch.setattr(datos.time, "sleep", lambda s: None)
    monkeypatch.setattr(datos.requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError()))
    v = datos.sin_empezar(datos.proximos(tmp_path), pd.Timestamp("2026-12-23", tz="Europe/Madrid"))
    assert v.empty
    (tmp_path / "fixtures.csv").write_text("Div,Date,Time,HomeTeam,AwayTeam\n")          # publicado pero vacío
    assert datos.proximos(tmp_path).empty
    (tmp_path / "fixtures.csv").write_text("Div,Date,Time,HomeTeam,AwayTeam\nSP1,24/12/2026,20:00,Betis,Celta\n")
    import os
    os.utime(tmp_path / "fixtures.csv", (0, 0))
    assert len(datos.proximos(tmp_path)) == 1


def test_temporada_cerrada_a_medias(tmp_path):
    import os
    f = tmp_path / "SP1.csv"
    f.write_text("x")
    os.utime(f, (datos.datetime(2025, 5, 1).timestamp(),) * 2)
    assert datos._caduca_cerrada(f, 2024) == 24                 # la copia es de mayo: faltan jornadas
    os.utime(f, (datos.datetime(2025, 8, 1).timestamp(),) * 2)
    assert datos._caduca_cerrada(f, 2024) is None


def test_lineal_aguanta_huecos():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 4))
    y = np.exp(.3 * X[:, 0])
    X[:, 3], X[::7, 2] = np.nan, np.nan
    m = Lineal().fit(X, y, np.ones(3000))
    assert np.corrcoef(m.predict(X), y)[0, 1] > .95
    raro = np.array([[50., np.nan, np.nan, 1e9]])
    assert .3 <= m.predict(raro)[0] <= 3


def test_bombazos(tmp_path):
    """Solo entra lo que paga un 5 % de más, a 2,00 o más, y uno por partido. El saldo sale de la cuota apuntada."""
    dia = pd.Timestamp("2026-12-26")
    f = pd.DataFrame({"i": [0, 0, 1, 2, 3], "Fecha": dia, "Hora": "15:00", "Div": "E0", "Local": list("AABCD"), "Visitante": list("EEFGH"), "categoria": "Resultado",
                      "clave": ["1X2:0", "1X2:1", "1X2:0", "1X2:0", "1X2:2"], "cara": 1, "plantilla": "Gana {L}", "p": [.50, .30, .40, .70, .20], "normal": .45, "ok": np.nan,
                      "cuota": 2.0, "cuota_max": [2.30, 3.60, 2.55, 1.90, 9.0], "bwin": np.nan, "casa": "Bwin"})
    b = bombazos(f)
    assert list(b["i"]) == [0] and b["cuota_max"].iloc[0] == 2.30 and BOMBAZO["ventaja"] == .05
    r = registro.apuntar(tmp_path / "r.csv", b, "x")
    r["acierto"] = 1.
    assert registro.resumen(r)["niveles"]["bombazo"] == {"n": 1, "aciertos": 1, "dicho": .5, "saldo": 1.3}


def test_compensan_en_bet365(tmp_path):
    f = pd.DataFrame({"i": [0, 1, 2, 3], "Fecha": pd.Timestamp("2026-12-26"), "Div": "E0", "Local": list("ABCD"), "Visitante": list("EFGH"), "categoria": "Resultado", "clave": "1X2:0",
                      "cara": 1, "plantilla": "Gana {L}", "p": [.65, .65, .65, .52], "ok": np.nan, "cuota": [1.60, 1.50, np.nan, 2.0], "cuota_max": 2.1, "casa": ""})
    assert list(compensan(f, "c150")["i"]) == [0] and list(compensan(f, "c200")["i"]) == [3] and set(compensan(f)["i"]) == {0, 3}
    r = registro.apuntar(tmp_path / "r.csv", compensan(f), "x")
    r["acierto"] = [1., 0.]
    assert registro.resumen(r)["niveles"]["compensa"]["saldo"] in (0., -.4)       # se cuenta a la cuota de Bet365, no a la mejor


def test_mejor_casa():
    raw = pd.DataFrame({"Div": ["E0", "E0"], "Date": ["26/12/2026"] * 2, "HomeTeam": ["A", "B"], "AwayTeam": ["C", "D"], "B365H": [2.0, 2.1], "BWH": [2.2, 2.0], "MaxH": [2.2, 2.5]})
    d = datos.normalizar_fd(raw, casas=True)
    assert d["C1"].tolist() == ["Bwin", ""] and d["W1"].tolist() == [2.2, 2.0]
    assert datos.normalizar_fd(raw)["C1"].tolist() == ["", ""]


def test_pagina(tmp_path):
    """La página lleva los datos dentro sin que un nombre raro la rompa, y todos sus ficheros."""
    import json
    import re
    from pronosticador import web
    p = web.escribir({"x": "</script><b>A & B</b>"}, tmp_path)
    h = p.read_text(encoding="utf-8")
    assert "__DATOS__" not in h and "__EQUIPACIONES__" not in h and h.count("</script>") == 2
    assert json.loads(re.search(r'type="application/json">(.*?)</script>', h, re.S)[1])["x"].startswith("</script>")
    for f in re.findall(r'(?:href|src)="([\w.-]+)"|url\(([\w.-]+)\)', h):
        assert (tmp_path / (f[0] or f[1])).exists(), f
    kits = json.loads(web.EQUIPACIONES.read_text(encoding="utf-8"))
    assert all(re.fullmatch(r"[svhmbcdegq] ([0-9a-f]{3}|[0-9a-f]{6}) ([0-9a-f]{3}|[0-9a-f]{6})", v) for v in kits.values())


def test_dos_arriba():
    """El pago anticipado coincide con una simulación partido a partido y nunca es negativo."""
    from pronosticador import oferta
    rng, n = np.random.default_rng(3), 60000
    a, b = np.zeros(n, int), np.zeros(n, int)
    fa, fb = np.zeros(n, bool), np.zeros(n, bool)
    m = np.array([oferta.RITMO[k] for k in range(-2, 3)])
    for t in range(90):
        r, d, u = oferta.PARTE[t >= 45] / 45, np.clip(a - b, -2, 2) + 2, rng.random(n)
        p, q = 1.7 * r * m[d, 0], 1.3 * r * m[d, 1]
        a, b = a + (u < p), b + ((u >= p) & (u < p + q))
        fa, fb = fa | (a - b >= 2), fb | (b - a >= 2)
    x, y = oferta.dos_arriba(1.7, 1.3)
    assert abs(x[0] - (fa & (a <= b)).mean()) < .0025 and abs(y[0] - (fb & (b <= a)).mean()) < .0025


def test_con_ventaja(tmp_path):
    """Solo ligas con la oferta, cuotas hasta 4 y al menos un 1 % a favor. Si iba 2 arriba al descanso, se cobra."""
    from pronosticador import oferta
    x = pd.DataFrame({"Div": ["SP1", "NOR", "E0"], "P1": [1.9, 1.9, np.nan], "PX": 3.5, "P2": 4.2, "N1": 1.95, "NX": 3.8, "N2": 4.6, "PO25": 1.9, "PU25": 1.9,
                      "Local": "A", "Visitante": "E", "Fecha": pd.Timestamp("2026-12-26")})
    nada = pd.DataFrame({"Div": "SP1", "Fecha": pd.Timestamp("2026-12-01"), "Local": ["X"], "Visitante": ["Y"], **{k + q: 1. for k in "GST" for q in "HA"}})
    c = oferta.con_oferta(x, nada)
    assert c.loc[0, "p0"] > c.loc[0, "b0"] > .005 and c.loc[0, "a0"] == 0 and c.loc[1:].isna().all().all()                  # sin datos de remates, la del precio
    p = c.loc[0, "p0"]
    f = pd.DataFrame({"i": [0, 0, 1, 2], "Fecha": pd.Timestamp("2026-12-26"), "Div": "SP1", "Local": list("AABC"), "Visitante": list("EEFG"), "categoria": "Resultado",
                      "clave": ["1X2:0", "1X2:2", "1X2:0", "1X2:0"], "cara": 1, "plantilla": "Gana {L}", "p": .5, "ok": np.nan, "p2g": [p, .2, p, .5], "bono": .015,
                      "cuota": [1.03 / p, 5.2, .99 / p, 4.5], "cuota_max": 9., "casa": ""})
    g = oferta.con_ventaja(f)
    assert list(g["i"]) == [0] and abs(g["ventaja"].iloc[0] - .03) < 1e-9 and g["p"].iloc[0] == p
    registro.apuntar(tmp_path / "r.csv", g, "x")
    h = datos.limpiar(pd.DataFrame([{"Div": "SP1", "Fecha": pd.Timestamp("2026-12-26"), "Local": "A", "Visitante": "E", "GH": 2, "GA": 2, "H1H": 2, "H1A": 0}]))
    assert registro.liquidar(tmp_path / "r.csv", h)["acierto"].tolist() == [1.]
    h["H1H"] = 1.
    registro.apuntar(tmp_path / "s.csv", g, "x")
    assert registro.liquidar(tmp_path / "s.csv", h)["acierto"].tolist() == [0.]


def test_dobles(tmp_path):
    """Parejas sin repetir partido; una vez apuntadas no se deshacen, y se cobran solo si salen las dos."""
    from pronosticador import oferta
    dia = pd.Timestamp("2026-12-26")
    f = pd.DataFrame({"i": range(5), "Fecha": dia, "Hora": "15:00", "Div": "SP1", "Local": list("ABCDE"), "Visitante": list("VWXYZ"), "categoria": "Resultado", "clave": "1X2:0", "cara": 1,
                      "plantilla": "Gana {L}", "p": .5, "normal": .45, "ok": np.nan, "p2g": .52, "bono": .015, "cuota": [2.05, 2.0, 1.98, 1.96, 2.7], "cuota_max": 9., "bwin": np.nan, "casa": ""})
    d = oferta.dobles(f)
    assert list(d["i"]) == [0, 1, 2, 3] and list(d["grupo"]) == [0, 0, 1, 1]          # la de 2,70 queda fuera
    o, p, w = 2.05 * 2, .52 ** 2, .505 ** 2
    assert abs(d["d_ventaja"].iloc[0] - (p * o + .025 * (o - 1) * w - 1)) < 1e-9
    m = d["d_min"].iloc[0]
    assert abs(p * m + .025 * (m - 1) * w - 1) < 1e-9
    x = presentar_dobles(d)
    assert len(x) == 2 and [q["partido"] for q in x[0]["p"]] == ["A - V", "B - W"] and x[0]["b365"] == 4.1
    ruta = tmp_path / "r.csv"
    registro.apuntar(ruta, d, "x")
    otra = oferta.dobles(f.assign(cuota=[2.05, 1.95, 2.02, 1.96, 2.5]))               # cambia el orden: A con C
    r = registro.apuntar(ruta, otra, "y")
    assert r.groupby("grupo")["local"].agg("".join).to_dict() == {0: "AB", 1: "CD"}
    g = lambda a, v, gh, ga, h1=0, h2=0: {"Div": "SP1", "Fecha": dia, "Local": a, "Visitante": v, "GH": gh, "GA": ga, "H1H": h1, "H1A": h2, "Z1": 2.0, "ZX": 4.0, "Z2": 4.0}
    registro.liquidar(ruta, datos.limpiar(pd.DataFrame([g("A", "V", 1, 0), g("B", "W", 2, 2, 2), g("C", "X", 0, 1)])))
    c = registro.leer(ruta)["cierre"].dropna()
    assert len(c) == 3 and np.allclose(c, .5 + .015)                                  # precio final (2, 4 y 4 sin margen) más el pago anticipado
    n = registro.resumen(registro.leer(ruta))["dobles"]
    assert (n["n"], n["aciertos"], n["pendientes"], n["saldo"]) == (2, 1, 0, round(4.1 - 1 - 1, 2))      # la B cobró por la oferta: sin aumento


def _ve(ruta, dia="2026-12-26", **otras):
    """El día del partido, Bet365 sigue pagando lo apuntado (salvo `otras`, por equipo local)."""
    r = registro.leer(ruta)
    return registro.mirar(ruta, {(u.div, u.local, u.visitante, u.clave): (otras.get(u.local, u.cuota), f"{dia} 09:00") for u in r.itertuples()}, {}, f"{dia} 09:05")


def test_elegidas(tmp_path):
    """Como mucho 2 dobles y 3 sueltas al día, sin repetir partido, y lo elegido no cambia aunque salgan más cuotas."""
    from pronosticador import oferta
    dia = pd.Timestamp("2026-12-26")
    def f(desde, cuotas):
        k = len(cuotas)
        return pd.DataFrame({"i": range(k), "Fecha": dia, "Hora": "15:00", "Div": "SP1", "Local": [f"L{desde + j}" for j in range(k)], "Visitante": [f"V{desde + j}" for j in range(k)],
                             "categoria": "Resultado", "clave": "1X2:0", "cara": 1, "plantilla": "Gana {L}", "p": .4, "normal": .45, "ok": np.nan, "p2g": .42, "bono": .015,
                             "cuota": cuotas, "cuota_max": 9., "bwin": np.nan, "casa": ""})
    apunta = lambda g, t: registro.apuntar(tmp_path / "r.csv", pd.concat([oferta.dobles(g), oferta.con_ventaja(g)]), t)
    apunta(f(0, [2.59, 2.58, 2.57, 2.50, 2.41, 2.40]), "a")                 # dos dobles fuertes y ninguna suelta libre que llegue al 4 %
    e = registro.elegidas(registro.leer(tmp_path / "r.csv"), 1)
    assert [[p["partido"][:2] for p in x["p"]] for x in e["dias"][0]["j"]] == [["L0", "L1"], ["L2", "L3"]] and e["pendientes"] == 2
    r = apunta(f(6, [2.60, 2.60, 2.80, 2.70, 2.75, 2.50, 2.50]), "b")           # ya hay dos dobles: solo entran sueltas, y tres
    e = registro.elegidas(r, 1)["dias"][0]["j"]
    assert [len(x["p"]) for x in e] == [2, 2, 1, 1, 1] and [x["p"][0]["partido"][:2] for x in e[:2]] == ["L0", "L2"]
    assert e[2]["b365"] == 2.8 and e[2]["p"][0]["hora"] == "16:00" and e[2]["cuota_min"] == cuota_minima(.42 / (1 + oferta.MARGEN))
    usados = [p["partido"] for x in e for p in x["p"]]
    assert len(usados) == len(set(usados))
    g = lambda j, gh, ga: {"Div": "SP1", "Fecha": dia, "Local": f"L{j}", "Visitante": f"V{j}", "GH": gh, "GA": ga, "H1H": 0, "H1A": 0, "Z1": 2.4, "ZX": 3.5, "Z2": 3.2}
    _ve(tmp_path / "r.csv")
    registro.liquidar(tmp_path / "r.csv", datos.limpiar(pd.DataFrame([g(0, 1, 0), g(1, 2, 0), g(2, 0, 1), g(8, 3, 0)])))
    t = registro.elegidas(registro.leer(tmp_path / "r.csv"), 1)
    o = 2.59 * 2.58
    assert (t["n"], t["cobradas"], t["pendientes"]) == (3, 2, 2) and t["saldo"] == round(o + .025 * (o - 1) - 1 - 1 + 1.8, 2)
    assert [x.get("ok") for x in t["dias"][0]["j"]] == [1, 0, 1, None, None]


def test_probables(tmp_path):
    """Las victorias a cuota baja van en su grupo: hasta 3 al día, con su cuenta, y sin mezclarse con las de cuota alta."""
    from pronosticador import oferta
    n = 6
    cuotas, p = [1.60, 1.90, 2.10, 1.50, 2.60, 1.40], [.65, .54, .50, .67, .42, .74]           # +4 %, +2,6 %, +5 %, +0,5 %, cuota alta y demasiado baja
    g = pd.DataFrame({"i": range(n), "Fecha": pd.Timestamp("2026-12-26"), "Hora": "15:00", "Div": "SP1", "Local": [f"L{j}" for j in range(n)], "Visitante": [f"V{j}" for j in range(n)], "categoria": "Resultado", "clave": "1X2:0",
                      "cara": 1, "plantilla": "Gana {L}", "p": np.array(p) - .015, "normal": .45, "ok": np.nan, "p2g": p, "bono": .015, "cuota": cuotas, "cuota_max": 9., "bwin": np.nan, "casa": ""})
    r = registro.apuntar(tmp_path / "r.csv", oferta.con_ventaja(g), "a")
    prob, alta = registro.elegidas(r, 2), registro.elegidas(r, 1)
    assert [x["p"][0]["partido"][:2] for x in prob["dias"][0]["j"]] == ["L2", "L0", "L1"] and [x["b365"] for x in alta["dias"][0]["j"]] == [2.6]
    r = registro.apuntar(tmp_path / "r.csv", oferta.con_ventaja(g.assign(Local=g["Local"] + "b", Visitante=g["Visitante"] + "b")), "b")
    assert registro.elegidas(r, 2)["pendientes"] == 3 and registro.elegidas(r, 1)["pendientes"] == 2          # las 3 del día ya estaban


def test_combis(motor, liga):
    """Varias cosas del mismo partido, de cualquier mercado: se empujan o se estorban, pero nunca pasan más que la menos probable."""
    from pronosticador.mercados import Mercado, acierto, juntas, resultados
    assert juntas(.6, .7, 0.) == pytest.approx(.42, abs=1e-6) and juntas(.6, .7, -.2) < .42 < juntas(.6, .7, .4) < .6
    assert list(juntas(np.array([.6, .6]), .7, np.array([0., .4]))) == pytest.approx([.42, juntas(.6, .7, .4)])
    h = pd.DataFrame({"GH": [2., 2, 0, 1], "GA": [0., 0, 1, 0], "SH": 9., "SA": 9., "TH": [6., 3, 7, np.nan], "TA": [1., 1, 5, 2], "H1H": 0., "H1A": 0., "CH": 1., "CA": 1., "YH": 0., "YA": 0., "RH": 0., "RA": 0.})
    y = acierto(Mercado("1X2:0+Th4.5", "", ""), *resultados(h))
    assert list(y[:3]) == [1, 0, 0] and np.isnan(y[3]) and list(acierto(Mercado("G1.5!+DO:0", "", ""), *resultados(h))) == [0, 0, 1, 0]
    assert combis.tipo("Gh0.5+Kh1.5") == combis.tipo("Kh1.5+BTTS!") == ("Goles", "Tarjetas") and combis.tipo("Sh9.5+1X2:0+Ca4.5") == ("Córners", "Resultado", "Tiros")
    assert combis.contraria("DO:0+G1.5", "1X2:0") and not combis.contraria("1X2:0+G1.5", "1X2:0") and not combis.contraria("G1.5+T7.5", "1X2:0")
    assert combis.empuje("1X2:0", "Th4.5") > .2 > 0 > combis.empuje("1X2:0", "Ta4.5") and combis.empuje("Th4.5", "1X2:0") == combis.empuje("1X2:0", "Th4.5")
    mod, mot, x, l = motor
    f = candidatas(x.tail(60), l.tail(60), mot, liga, con_resultado=True)
    j = combis.combinaciones(f, dict.fromkeys(combis.OBJETIVOS, 3))
    p = f.pivot(index="i", columns=["clave", "cara"], values="p")
    assert set(j["nivel"]) == set(combis.OBJETIVOS) and j.groupby(["i", "nivel"]).size().max() <= 3
    for r in j.sample(200, random_state=0).itertuples():
        _, (lo, hi), n, (a, b) = combis.OBJETIVOS[r.nivel]
        v = [p.at[r.i, k] for k in combis._parte(r.clave)]
        assert lo <= r.p <= hi and len(v) in n and a <= min(v) and max(v) <= b and r.p <= min(v) and len(set(combis.tipo(r.clave))) == len(v)
        assert r.p >= max(0, sum(v) - len(v) + 1) * combis.PRUDENCIA - .02 and 0 < r.normal < 1
    m = combis.mejores(f)
    assert not m[["i", "nivel"]].duplicated().any() and m["ok"].notna().all() and m.groupby(["Fecha", "nivel"]).size().max() <= 15
    assert m["plantilla"].str.count(r" \+ ").eq(m["clave"].str.count(r"\+")).all() and set(m.loc[m["apta"], "nivel"]) == set(combis.DIARIAS)
    v = combis.mejores(f, por=4, al_dia=None)
    assert not pd.DataFrame({"i": v["i"], "n": v["nivel"], "t": v["clave"].map(combis.tipo)}).duplicated().any()
    d = combis.del_dia(m, 3)
    assert d.groupby("Fecha").size().max() <= 3 and presentar(d)[0]["cuota_min"] == cuota_minima(d["p"].iloc[0])
    # una parte que Bet365 paga mucho peor de lo que vale no entra
    k = f["clave"].eq("G1.5") & f["cara"].eq(1)
    caro = f.assign(cuota=np.where(k, .85 / f["p"], np.nan))
    assert v["clave"].str.contains(r"G1\.5(?!!)").any() and not combis.mejores(caro, por=4, al_dia=None)["clave"].str.contains(r"(?:^|\+)G1\.5(?!!)").any()


def test_los_marcadores_dan_lo_que_decimos(motor, liga):
    """La tabla de marcadores retocada suma nuestras probabilidades finales, y la cuenta suelta da lo mismo que la de la lista."""
    mod, mot, x, l = motor
    f = candidatas(x.tail(30), l.tail(30), mot, liga)
    f = f[f["Div"] == "SP1"]
    for i, g in list(f.groupby("i"))[:5]:
        P = g[g["cara"] == 1].set_index("clave")["p"].to_dict()
        r = g.iloc[0]
        M = combis.marcadores({k: np.array([p]) for k, p in P.items()}, [r["lh"]], [r["la"]])[0]
        assert M.sum() == pytest.approx(1)
        for k in ("1X2:0", "G2.5", "BTTS", "Gh1.5", "DO:0"):
            assert M[combis.en_el_marcador(k)].sum() == pytest.approx(P[k], abs=.05)          # en la liga inventada los mercados no cuadran tan bien entre sí como en las de verdad
            assert combis.todas(k, P, M) == pytest.approx(P[k])
        assert combis.todas("1X2:0+DO:0", P, M) < P["1X2:0"] * .2 + .3 and combis.todas("1X2:0+1X2:2", P, M) == 0
        for c in combis.combinaciones(g, dict.fromkeys(combis.OBJETIVOS, 3)).itertuples():
            assert combis.todas(c.clave, P, M) == pytest.approx(c.p, abs=.006)


def test_lo_jugado_para_el_movil():
    """Lo que necesita el móvil para resolver las apuestas de uno."""
    h = datos.limpiar(pd.DataFrame([{"Div": "SP1", "Fecha": pd.Timestamp("2026-12-20"), "Local": "A", "Visitante": "B", "GH": 2, "GA": 2, "H1H": 2, "H1A": 0, "SH": 11, "SA": 7, "TH": 5, "TA": 4, "CH": 6, "CA": 3, "YH": 2, "YA": 1, "RH": 1, "RA": 0},
                                    {"Div": "NOR", "Fecha": pd.Timestamp("2026-12-21"), "Local": "C", "Visitante": "D", "GH": 1, "GA": 1}, {"Div": "SP1", "Fecha": pd.Timestamp("2026-11-01"), "Local": "A", "Visitante": "C", "GH": 1, "GA": 1}]))
    j = registro.jugados(h, pd.Timestamp("2026-12-25"), {("NOR", "2026-12-21", "C", "D", "1X2:2")})
    json.dumps(j)
    assert j["2026-12-20|A - B"] == [2, 2, 2, 0, 11, 7, 5, 4, 6, 3, 3, 1, 1]
    assert j["2026-12-21|C - D"][:3] == [1, 1, None] and j["2026-12-21|C - D"][-1] == 2 and len(j) == 2


def test_combis_elegidas(tmp_path):
    """Hasta 3 al día, solo las aptas y de tipos distintos; no se cambian después, y se cuentan sin dinero."""
    claves = ["1X2:0+Th3.5", "G2.5+T7.5", "1X2:0+Th3.5", "1X2:0+G1.5", "C8.5+K3.5", "Gh0.5+Ch3.5"]
    g = pd.DataFrame({"i": range(6), "Fecha": pd.Timestamp("2026-12-26"), "Hora": "15:00", "Div": "SP1", "Local": [f"L{j}" for j in range(6)], "Visitante": [f"V{j}" for j in range(6)], "categoria": "Combis",
                      "clave": claves, "cara": 1, "plantilla": claves, "p": .52, "normal": np.nan, "ok": np.nan, "bono": np.nan, "cuota": np.nan, "cuota_max": np.nan, "bwin": np.nan, "casa": "",
                      "nivel": "combi15", "ventaja": .01, "apta": [False, True, True, True, True, True]})
    f = tmp_path / "r.csv"
    otra = g.head(1).assign(categoria="Resultado", clave="1X2:0", nivel="c150", apta=np.nan)
    registro.apuntar(f, pd.concat([otra, g.head(2)]), "a")                # al principio solo hay una apta; luego salen más
    r = registro.apuntar(f, pd.concat([otra, g]), "b")
    c = registro.combis(r)
    assert [x["partido"][:2] for x in c["dias"][0]["j"]] == ["L1", "L2", "L3"] and c["dias"][0]["j"][0]["cuota_min"] == 1.97 and c["dias"][0]["j"][0]["apuesta"] == "G2,5+T7,5"
    assert registro.elegidas(r, 1)["pendientes"] == registro.elegidas(r, 2)["pendientes"] == 0
    h = datos.limpiar(pd.DataFrame([{"Div": "SP1", "Fecha": pd.Timestamp("2026-12-26"), "Local": f"L{j}", "Visitante": f"V{j}", "GH": 3 if j == 1 else 1, "GA": 0, "H1H": 0, "H1A": 0, "TH": 8 if j == 1 else 4, "TA": 1} for j in range(6)]))
    c = registro.combis(registro.liquidar(f, h))
    assert (c["n"], c["ok"], c["pendientes"]) == (3, 2, 0) and [x["ok"] for x in c["dias"][0]["j"]] == [1, 1, 0]
    assert registro.combis(registro.leer(tmp_path / "no.csv"))["n"] == 0
    # de 1,50 a 1,70, 3 al día; a cuota 2, 2 al día; sin repetir partido entre ellas
    dos = pd.concat([g.assign(apta=True, nivel="combi", p=.5), g.assign(apta=True, p=.62)])
    d = registro.combis(registro.apuntar(tmp_path / "t.csv", dos, "a"))["dias"][0]["j"]
    assert sorted(x["o"] for x in d) == [1.6, 1.6, 1.6, 2, 2] and len({x["partido"] for x in d}) == 5
    # si hay pocos partidos, se llega a 3 repitiendo tipo o, si no queda otra, partido
    uno = g.iloc[[1, 1, 1]].assign(clave=["G2.5+T7.5", "1X2:0+T7.5", "DO:0+Kh1.5"])
    d = registro.combis(registro.apuntar(tmp_path / "u.csv", uno, "a"))["dias"][0]["j"]
    assert len(d) == 3 and {x["partido"] for x in d} == {"L1 - V1"}
    d = registro.combis(registro.apuntar(tmp_path / "v.csv", g.iloc[[0, 1, 2]].assign(clave="1X2:0+Th3.5", apta=True), "a"))["dias"][0]["j"]
    assert len(d) == 3
    # si ese día ya está elegida la victoria del rival, la combinación contraria no entra; y del mismo tipo, solo una
    rival = g.iloc[2:3].assign(categoria="Resultado", clave="1X2:2", nivel="ventaja", p=.3, cuota=3.8, bono=.02, apta=np.nan)
    c = registro.combis(registro.apuntar(tmp_path / "s.csv", pd.concat([rival, g.assign(clave=["1X2:0+Th3.5"] * 3 + ["DO:0+T7.5", "C8.5+K3.5", "Gh0.5+Ch3.5"], apta=True).iloc[2:]]), "a"))
    assert [x["partido"][:2] for x in c["dias"][0]["j"]] == ["L3", "L4", "L5"]


def test_factores():
    """El que remata más y lleva menos goles de los que merece sube; el rival, baja lo mismo. Solo cuenta lo de antes del partido."""
    from pronosticador import factores
    dia = pd.Timestamp("2026-12-26")
    fila = lambda n, l, v, g, r, t: {"Div": "E0", "Fecha": dia - pd.Timedelta(days=7 * n), "Local": l, "Visitante": v, "GH": g[0], "GA": g[1], "SH": r[0], "SA": r[1], "TH": t[0], "TA": t[1]}
    h = pd.DataFrame([f for n in range(1, 8) for f in (fila(n, "A", "X", (1, 1), (20, 8), (7, 2)), fila(n, "Y", "B", (0, 2), (18, 9), (6, 3)))] + [fila(-1, "A", "X", (9, 0), (40, 0), (30, 0))])
    x = pd.DataFrame({"Div": ["E0", "E0", "NOR"], "Fecha": dia, "Local": ["A", "A", "A"], "Visitante": ["B", "Z", "B"]})
    a, b = factores.ultimos(x, h)
    assert a.loc[0, ["pt", "gf", "sf", "tc"]].tolist() == [1, 1, 20, 2] and b.loc[0, ["pt", "gf", "gc", "sf", "sc"]].tolist() == [3, 2, 0, 9, 18] and b.loc[1].isna().all()
    assert factores.suerte(a)[0] == pytest.approx(-1.5) and factores.suerte(b)[0] == pytest.approx(2.9)
    p = np.array([[.5, .25]] * 3)
    q = factores.corregir(p, x, h, ("E0", "E1"))
    assert q[0, 0] > .55 and q[0, 1] < .22 and (q[1:] == p[1:]).all()                      # sin datos o fuera de la oferta, igual


def test_mas_razones():
    """Remates, goles, copas entre semana, árbitro y lo que se lee en las previas."""
    from pronosticador import analisis, arbitros
    an = {"u": [[1, 1, 1.2, 9, 15, 3, 5], [2, 2, .8, 17, 9, 6, 3]], "k": [None, [3, "la Champions"]]}
    r = analisis.razones("1X2:2", 1, "L", "V", an, {"f": {"1X2:2": {"si": ["L estrena entrenador"], "no": []}}})
    assert r["si"] == ["Remates por partido: V hace 17,0 y recibe 9,0; L, 9,0 y 15,0", "Goles por partido: V marca 2,0 y encaja 0,8; L, 1,0 y 1,2", "L estrena entrenador"]
    assert r["no"] == ["V juega la Champions en 3 días: puede rotar"]
    r = analisis.razones("K3.5+T7.5", 1, "L", "V", an, None, None, ["A Taylor", .12, 90])
    assert r["si"] == ["El árbitro, A Taylor, saca un 12 % más de tarjetas de lo normal"]
    h = pd.DataFrame({"Div": "E0", "Fecha": pd.Timestamp("2026-12-01"), "Arbitro": ["A Taylor"] * 9 + ["S Attwell"] * 5})
    prox = pd.DataFrame({"Div": ["E0"], "Fecha": [pd.Timestamp("2026-12-26")], "Local": ["L"], "Visitante": ["V"]})
    t = arbitros.de_noticias(arbitros.leer(Path("no-existe.csv")), {("2026-12-26", "L - V"): {"a": "Anthony Taylor"}}, prox, h)
    assert t["Arbitro"].tolist() == ["A Taylor"] and arbitros.de_noticias(t, {}, prox, h) is t


def test_empate_devuelve(tmp_path, motor, liga):
    """No cuenta los empates: ni en la probabilidad ni al liquidar."""
    from pronosticador.mercados import Mercado, acierto, resultados
    h = pd.DataFrame({"GH": [2., 1, 0], "GA": [0., 1, 1], "H1H": 0., "H1A": 0., **{c + q: 1. for c in ("S", "T", "C", "Y", "R") for q in "HA"}})
    y = acierto(Mercado("EN:0", "", ""), *resultados(h))
    assert y[0] == 1 and np.isnan(y[1]) and y[2] == 0
    mod, mot, x, l = motor
    f = candidatas(x.tail(20), l.tail(20), mot, liga)
    p = f[f["cara"] == 1].pivot(index="i", columns="clave", values="p")
    assert (p["EN:0"] - p["1X2:0"] / (p["1X2:0"] + p["1X2:2"])).abs().max() < 1e-9 and (p["EN:0"] + p["EN:2"] - 1).abs().max() < 1e-9
    assert not combis.mejores(f, por=3, al_dia=None)["clave"].str.contains("EN").any()
    g = f[f["clave"].eq("EN:0")].head(1).assign(nivel="c150", ventaja=.1, Fecha=pd.Timestamp("2026-12-26"), Div="SP1", Local="A", Visitante="B")
    registro.apuntar(tmp_path / "r.csv", g, "a")
    j = datos.limpiar(pd.DataFrame([{"Div": "SP1", "Fecha": pd.Timestamp("2026-12-26"), "Local": "A", "Visitante": "B", "GH": 1, "GA": 1}]))
    r = registro.liquidar(tmp_path / "r.csv", j).iloc[0]
    assert np.isnan(r["acierto"]) and r["anulado"] == 1


def test_calendario():
    """Lee fechas, horas heredadas, cambio de año y aplazados; pasa la hora a la del Reino Unido y empareja nombres."""
    from pronosticador import calendario
    t = """= Spain Primera División 2026/27

▪ Matchday 17
  Sat Dec 19 2026
    21:00  Sevilla FC              v Real Racing Club de Santander  2-1 (0-1)
  Wed Dec 30
    21:00  Athletic Club           v Club Atlético de Madrid
           Real Betis Balompié     v FC Barcelona
    18:30  Getafe CF               v Valencia CF  [postponed]
  Sat Jan 2
           Real Madrid CF          v Sevilla FC
"""
    p = calendario.leer(t, "Europe/Madrid")
    assert p.values.tolist() == [[pd.Timestamp("2026-12-30"), "20:00", "Athletic Club", "Club Atlético de Madrid"], [pd.Timestamp("2026-12-30"), "20:00", "Real Betis Balompié", "FC Barcelona"],
                                 [pd.Timestamp("2027-01-02"), "", "Real Madrid CF", "Sevilla FC"]]
    n = calendario.emparejar(["Athletic Club", "Club Atlético de Madrid", "Real Betis Balompié", "FC Barcelona", "Real Madrid CF", "Un Equipo Nuevo"], ["Ath Bilbao", "Ath Madrid", "Barcelona", "Betis", "Real Madrid", "Zaragoza"])
    assert n == {"Athletic Club": "Ath Bilbao", "Club Atlético de Madrid": "Ath Madrid", "Real Betis Balompié": "Betis", "FC Barcelona": "Barcelona", "Real Madrid CF": "Real Madrid"}


def test_sin_cuotas_no_se_apunta(motor, liga):
    """Los partidos sin cuotas llevan su propio modelo, no se mezclan con los otros y no entran en el historial."""
    mod, mot, _, _ = motor
    x = preparar(liga)
    pre = Modelo(mercado=False).entrenar(x[x["Fecha"] < "2022-08-01"])
    paquete = {"modelo": mod, "motor": mot, "previo": {"modelo": pre, "motor": mot}}
    corte = liga["Fecha"].max()
    hist, prox = liga[liga["Fecha"] < corte], liga[(liga["Fecha"] == corte) & (liga["Div"] == "SP1")].reset_index(drop=True)
    con, sin = prox.iloc[:6], prox.iloc[6:].copy()
    sin[datos.CUOTAS] = np.nan
    f, ctx = app.predecir_todo(hist, con, sin, paquete)
    assert f["i"].nunique() == len(prox) == len(ctx) and [bool(c.get("sc")) for _, c in sorted(ctx.items())] == [False] * 6 + [True] * 4
    a = app.a_apuntar(f)
    assert len(a) and set(a["Local"]) <= set(con["Local"])
    f, ctx = app.predecir_todo(hist, con.iloc[:0], sin, paquete)
    assert f["i"].nunique() == 4 and app.a_apuntar(f).empty and all(c["sc"] for c in ctx.values())


def test_medidor():
    """El valor según el precio final, con su margen; con pocas apuestas no dice nada."""
    assert registro._valor([.03, np.nan, .02]) == {}
    v = registro._valor([.02, .04] * 50 + [np.nan])["valor"]
    assert v["n"] == 100 and v["roi"] == .03 and .0019 < v["err"] < .0021


def _cuotas_om(casas=("bet365", "A", "B", "C", "D", "E"), rotas=()):
    """Un fichero como los de open-matchday: cada mercado con sus cuotas en cada casa. Bet365 paga menos que las demás."""
    filas = []
    for c in casas:
        k = .95 if c == "bet365" else 1.
        for mk, parte, linea, sel, o in (("home_draw_away", "full_time", None, "home", 2.0), ("home_draw_away", "full_time", None, "draw", 3.6), ("home_draw_away", "full_time", None, "away", 4.0),
                                         ("double_chance", "full_time", None, "1X", 1.28), ("double_chance", "full_time", None, "X2", 1.9), ("double_chance", "full_time", None, "12", 1.33),
                                         ("over_under", "full_time", 2.5, "over", 1.9), ("over_under", "full_time", 2.5, "under", 2.0), ("over_under", "first_half", .5, "over", 1.4), ("over_under", "first_half", .5, "under", 3.0),
                                         ("draw_no_bet", "full_time", None, "home", 1.45), ("draw_no_bet", "full_time", None, "away", 2.8), ("asian_handicap", "full_time", 0., "home", 1.45), ("asian_handicap", "full_time", 0., "away", 2.9),
                                         ("asian_handicap", "full_time", .5, "home", 1.32), ("asian_handicap", "full_time", .5, "away", 1.8), ("asian_handicap", "full_time", -1.5, "home", 3.5), ("asian_handicap", "full_time", 1.5, "away", 1.32), ("over_under", "second_half", 1.5, "over", 2.2), ("cosa_nueva", "full_time", 1., "rara", 2.)):
            filas.append(("ESP_20260105T2000_e-uno_vs_e-dos", c, mk, parte, linea, sel, 9. if (c, mk) in rotas else round(o * k, 2)))
    return pd.DataFrame(filas, columns=["match_id", "bookmaker", "market", "scope", "line", "selection", "odds"])


def test_cuotas_de_mas_mercados():
    t = casas.leer(_cuotas_om(), "SP1", ["E Uno", "E Dos", "Otro"])
    q = t.set_index(["clave", "cara"])
    assert set(zip(t["Local"], t["Visitante"])) == {("E Uno", "E Dos")} and f"{t['hora'].iloc[0]:%d %H:%M}" == "05 20:00"
    assert q.at[("1X2:0", 1), "b365"] == 1.9 and q.at[("BTTS" if "BTTS" in t["clave"].values else "G2.5", 1), "b365"] == pytest.approx(1.8, abs=.01)
    assert q.loc[["1X2:0", "1X2:1", "1X2:2"], "justa"].sum() == pytest.approx(1)
    assert q.at[("DO:2", 1), "justa"] == pytest.approx(1 - q.at[("1X2:2", 1), "justa"]) and (q.at[("DO:2", 1), "b365"], q.at[("DO:2", 1), "asia"]) == (1.25, True)      # local o empate: paga más en el hándicap +0,5
    assert not q.at[("DO:0", 1), "asia"] and q.at[("DO:0", 1), "b365"] == pytest.approx(1.8, abs=.01) and not q.at[("1X2:0", 1), "asia"]
    a = q.loc["1X2:0", "justa"].iloc[0]
    assert q.at[("EN:0", 1), "justa"] == pytest.approx(a / (a + q.at[("1X2:2", 1), "justa"])) and not q.at[("EN:0", 1), "asia"] and q.at[("EN:2", 1), "asia"]      # a igual precio, su propio mercado
    assert q.at[("AHh1.5", 1), "b365"] == pytest.approx(3.32, abs=.01) and q.at[("AHh1.5", 0), "b365"] == 1.25                       # local -1,5 y visitante +1,5
    assert ("H0.5", 1) in q.index and not any(k.startswith("cosa") for k in t["clave"])
    # con pocas casas no se dice lo que vale, y una casa con cuotas absurdas no cuenta
    assert casas.leer(_cuotas_om(("bet365", "A", "B")), "SP1", ["E Uno", "E Dos"])["justa"].isna().all()
    r = casas.leer(_cuotas_om(rotas={("E", "home_draw_away")}), "SP1", ["E Uno", "E Dos"]).set_index(["clave", "cara"])
    assert np.isnan(r.at[("1X2:0", 1), "justa"]) and r.at[("1X2:0", 1), "b365"] == 1.9


def test_partidos_que_faltaban(monkeypatch, tmp_path, liga):
    """Los que football-data aún no trae entran con las cuotas de open-matchday; los que ya trae, no se tocan."""
    f = tmp_path / "x.csv"
    _cuotas_om().to_csv(f, index=False)
    monkeypatch.setattr(casas, "_bajar", lambda c, div, cual, señal: f if div == "SP1" else None)
    monkeypatch.setattr(calendario, "emparejar", lambda a, b: {"e uno": "E1", "e dos": "E2"})
    monkeypatch.setattr(datos, "temporada_actual", lambda h=None: 2022)
    ahora = pd.Timestamp("2026-01-03 10:00", tz="Europe/Madrid")
    t = casas.cuotas(tmp_path, liga, ahora)
    p = casas.partidos(t, liga.iloc[:0])
    assert len(p) == 1 and p.at[0, "Hora"] == "20:00" and p.at[0, "O1"] == 1.9 and p.at[0, "P1"] == 2.0 and np.isnan(p.at[0, "M1"])
    fina = sin_margen(p["N1"], p["NX"], p["N2"])[0]
    assert fina[0] == pytest.approx(t.set_index(["clave", "cara"]).at[("1X2:0", 1), "justa"] - casas.PRUDENCIA, abs=1e-3)
    assert casas.partidos(t, p).empty and casas.partidos(t.iloc[:0], p).empty
    assert casas.precios(t) == {("SP1", "E1", "E2", "1X2:0"): 1.9, ("SP1", "E1", "E2", "1X2:2"): 3.8}
    assert casas.cuotas(tmp_path, liga, ahora + pd.Timedelta(days=3)).empty          # ya empezado
    f.write_text("match_id,otra\n1,2\n")
    assert casas.cuotas(tmp_path, liga, ahora).empty                                  # si cambian el formato, se sigue sin ello


def test_el_precio_se_juzga_con_lo_mas_prudente(motor, liga):
    mod, mot, x, l = motor
    f = candidatas(x.tail(20), l.tail(20), mot, liga)
    k = f["clave"].eq("DO:2")
    f.loc[k, "cuota"] = 1.02 / f.loc[k, "p"]                     # según nosotros, todas compensan
    t = f.loc[k, casas.APUESTA].assign(b365=1.5, justa=f.loc[k, "p"] * .9)
    solo = compensan(f[k].assign(cuota=lambda d: d["cuota"].clip(1.2, 2.2)))
    con = casas.poner(f, t)
    assert con.loc[k, "cuota"].equals(f.loc[k, "cuota"]) and compensan(con[k]).empty and solo is not None      # pero las demás casas dicen que no
    m = fichas(con, catalogo(con))
    assert all("DO:2" in p["b"] and "DO:2|1" not in p.get("c", []) for p in m)
    # en las victorias, con el precio más bajo de los dos que se conocen
    w = f["clave"].eq("1X2:0") & f["cuota"].notna()
    for q, sale in ((.9, .9), (1.2, 1.)):
        v = casas.poner(f, f.loc[w, casas.APUESTA].assign(b365=f.loc[w, "cuota"] * q, justa=.5))
        assert np.allclose(v.loc[w, "cuota"], f.loc[w, "cuota"] * sale) and w.any()
    c = con[k].assign(cuota=1.2)
    assert casas.poner(f.iloc[:0], t).empty and casas.coste(pd.concat([c, c]))["Doble oportunidad"] == pytest.approx((c["justa"] * 1.2 - 1).mean(), abs=1e-3)


def test_dos_goles_en_la_segunda_parte(tmp_path):
    h = datos.limpiar(pd.DataFrame([{"Div": "SP1", "Fecha": pd.Timestamp("2026-12-26"), "Local": a, "Visitante": b, "GH": 2, "GA": 2, "H1H": 0, "H1A": 0} for a, b in (("Betis", "Celta"), ("Elche", "Getafe"))]))
    g = pd.DataFrame([("Betis", "Celta", 1, 0), ("Betis", "Celta", 2, 0), ("Betis", "Celta", 2, 1), ("Betis", "Celta", 2, 2), ("Elche", "Getafe", 1, 0), ("Elche", "Getafe", 2, 0)], columns=["home", "away", "score_home", "score_away"])
    dos = casas.llegaron_a_dos(g, h, "SP1")
    assert dos == {("SP1", "2026-12-26", "Betis", "Celta", "1X2:0")}                     # al otro le faltan goles: no se usa
    f = tmp_path / "r.csv"
    base = {"fecha": "2026-12-26", "div": "SP1", "categoria": "Resultado", "clave": "1X2:0", "cara": 1, "prob": .5, "cuota": 2.1, "apuntado": "x", "acierto": np.nan, "anulado": 0, "bono": .03, "mia": 1, "hora": "16:00", "casa": "", "mejor": 2.1, "vista": 2.1, "vista_h": "2026-12-26 09:00", "juicio": np.nan}
    pd.DataFrame([{**base, "local": a, "visitante": b, "apuesta": "Gana " + a, "nivel": n} for a, b in (("Betis", "Celta"), ("Elche", "Getafe")) for n in ("ventaja", "c200")]).to_csv(f, index=False)
    r = registro.liquidar(f, h)
    assert list(r["acierto"]) == [0, 0, 0, 0]
    r = registro.liquidar(f, h, dos)                                                      # los minutos pueden llegar otro día
    assert list(r["acierto"]) == [1, 0, 0, 0] and list(r["oferta"]) == [1, 0, 0, 0]
    assert registro.elegidas(r, 1)["cobradas"] == 1


def test_precio_de_ahora(tmp_path):
    """Una elegida solo cuenta si el día del partido seguía pagando la mínima, y a lo que pagaba ese día."""
    base = {"fecha": "2026-12-26", "div": "E0", "clave": "1X2:0", "cara": 1, "prob": .5, "bono": .02, "cuota": 2.1, "acierto": np.nan, "cierre": np.nan, "anulado": 0, "nivel": "ventaja", "oferta": 0, "mia": 1, "hora": "16:00"}
    f = tmp_path / "r.csv"
    def cuenta(px, q={}, hora="2026-12-26 10:00"):
        pd.DataFrame([{**dict.fromkeys(registro.COLS), **base, "local": "A", "visitante": "B", "apuesta": "Gana A"}]).to_csv(f, index=False)
        r = registro.mirar(f, {("E0", "A", "B", "1X2:0"): px} if px else {}, q, hora)
        x = registro.elegidas(r, 1)["dias"][0]["j"][0]
        r["acierto"] = 1.
        t = registro.elegidas(r, 1)
        return x, t["n"], t["saldo"], t["dias"][0]["j"][0].get("nc", "")
    x, n, saldo, nc = cuenta((2.05, "2026-12-26 09:00"))
    assert x["p"][0]["a"] == 2.05 and x["p"][0]["b365"] == 2.1 and (n, saldo, nc) == (1, 1.05, "")
    assert cuenta((1.95, "2026-12-26 09:00"))[1:] == (0, 0, "Ya pagaba menos de la mínima")
    assert cuenta((2.1, "2026-12-24 15:30"))[1:] == cuenta(None)[1:] == (0, 0, "No sé si seguía pagando la mínima")
    assert cuenta((2.1, "2026-12-26 09:00"), {("2026-12-26", "A - B", "1X2:0"): -1})[1:] == (0, 0, "La descarté antes")
    assert cuenta((1.5, "2026-12-26 17:00"), hora="2026-12-26 17:30")[0]["p"][0].get("a") is None                 # empezado el partido, ya no se toca





def test_analisis(tmp_path):
    """Tabla, campo, rachas, enfrentamientos y bajas, y lo que pesa a favor y en contra de cada apuesta."""
    from pronosticador import analisis
    dia, eq = pd.Timestamp("2026-12-26"), ["A", "B", "C", "D"]
    filas, n = [], 0
    for v in range(4):                                        # A gana siempre, D pierde siempre
        for a in eq:
            for b in eq:
                if a != b:
                    d = eq.index(b) - eq.index(a)
                    filas.append({"Div": "E0", "Fecha": pd.Timestamp("2026-08-01") + pd.Timedelta(days=3 * n), "Local": a, "Visitante": b, "GH": 2 if d > 0 else 0, "GA": 0 if d > 0 else 2, "H1H": 0, "H1A": 0, "TH": 8, "TA": 3})
                    n += 1
    h = datos.limpiar(pd.DataFrame(filas))
    x = pd.DataFrame({"Div": "E0", "Fecha": dia, "Local": ["D"], "Visitante": ["A"]})
    an = analisis.datos_de(x, h)[0]
    assert an["t"] == [[4, 0, 24], [1, 72, 24]] and an["ca"] == [0, 0, 12] and an["fu"] == [12, 0, 0] and an["ra"] == [["P", 20], ["G", 20]]
    assert len(an["e"]) == 6 and an["e"][0][1:] == ["D", 0, 2]
    nn = {"l": ["x", "y", "z (duda)"], "v": ["1", "2", "3", "4", "5", "6"]}
    r = analisis.razones("1X2:2", 1, "D", "A", {**an, "t": [[9, 0, 24], [1, 72, 24]]}, nn)
    assert any("ganó 6 de los últimos 6" in t for t in r["si"]) and any(t.startswith("A fuera: 12 victorias, 0 empates") for t in r["si"]) and any("va 1.º" in t for t in r["si"])
    assert r["no"] == ["A, con 6 bajas: 1, 2, 3, 4 y 2 más"] and not any("bajas" in t for t in r["si"])              # una duda no es una baja
    r = analisis.razones("DO:2+Th4.5", 1, "D", "A", an, None, {("Th4.5", 1): [(9, 10), (2, 10)]})
    assert r["si"] == ["Más de 4,5 tiros a puerta de D: 9 de sus últimos 10"] and "A ha ganado los 20 últimos" in r["no"]
    # las noticias mal escritas no paran la app, y sus cuotas mandan si son más recientes
    f = tmp_path / "n.json"
    assert analisis.noticias(f) == {}
    f.write_text("{mal")
    assert analisis.noticias(f) == {}
    f.write_text('{"2026-12-26": {"D - A": {"c": {"1X2:2": [1.65, "2026-12-26 07:27"], "1X2:0": 3}}}, "nota": 1}')
    assert analisis.precios(analisis.noticias(f), {("2026-12-26", "D - A"): ("E0", "D", "A")}) == {("E0", "D", "A", "1X2:2"): (1.65, "2026-12-26 07:27")}


def test_copas(tmp_path, monkeypatch):
    """Copas: marcador a 90 minutos, nombres sin confusiones y pronóstico con lo que dicen las casas."""
    from types import SimpleNamespace as N
    from pronosticador import casas, copas
    g = lambda *v: pd.DataFrame(v, columns=["minute", "score_home", "score_away"])
    m = lambda a, b, *v, puede=True: copas._a_los_90(N(ft_home=a, ft_away=b), g(*v) if v else None, puede)
    assert m(2, 1, (10, 1, 0), (80, 1, 1), (110, 2, 1)) == (1, 1)              # ganó en la prórroga: a los 90, empate
    assert m(2, 1, (10, 1, 0), (50, 2, 0), (93, 2, 1)) == (2, 1) and m(3, 1, puede=False) == (3, 1) == m(3, 1)
    assert np.isnan(m(1, 0, (95, 1, 0))[0]) and np.isnan(m(2, 1)[0]) and m(0, 0) == (0, 0)      # descuento o prórroga: no se sabe
    # una liga con dos equipos y una copa con ellos y uno parecido que no es
    hist = pd.DataFrame({"Div": "D1", "Fecha": pd.Timestamp("2026-12-01"), "Local": ["FC Koln", "Dortmund"], "Visitante": ["Dortmund", "FC Koln"]})
    tablas = {("D1", "results"): pd.DataFrame({"home": ["1. FC Köln"], "away": ["Borussia Dortmund"]}),
              ("DFB", "fixtures"): pd.DataFrame({"date": ["2026-12-08"] * 2, "home": ["Viktoria Köln", "Borussia Dortmund"], "away": ["Borussia Dortmund II", "FC Cologne"]}),
              ("DFB", "results"): pd.DataFrame({"date": ["2026-12-02", "2026-12-02"], "home": ["Borussia Dortmund", "Viktoria Köln"], "away": ["FC Cologne", "Aue"], "ft_home": [3, 1], "ft_away": [1, 0]}),
              ("DFB", "goals"): pd.DataFrame({"date": ["2026-12-02"] * 4, "home": ["Borussia Dortmund"] * 4, "away": ["FC Cologne"] * 4, "minute": [5, 9, 30, 70], "score_home": [1, 2, 2, 3], "score_away": [0, 0, 1, 1]})}
    filas = []
    for idp, o in (("DFB_20261208T1945_dortmund_vs_fc-koln", (1.5, 4.5, 6.2)), ("DFB_20261208T1700_viktoria-koln_vs_dortmund-ii", (2.4, 3.4, 2.9))):
        for k in range(7):
            casa = "bet365" if k == 0 else f"casa{k}"
            filas += [(idp, casa, "home_draw_away", "full_time", np.nan, c, q) for c, q in zip(("home", "draw", "away"), o)]
            filas += [(idp, casa, "over_under", "full_time", 2.5, c, 1.9) for c in ("over", "under")]
    tablas[("DFB", "odds_markets")] = pd.DataFrame(filas, columns=["match_id", "bookmaker", "market", "scope", "line", "selection", "odds"])
    monkeypatch.setattr(copas, "_leer", lambda c, div, cual, señal, de=None: tablas.get((div, cual), pd.DataFrame()).copy())
    t = copas.cuotas(tmp_path, hist, pd.Timestamp("2026-12-07 10:00", tz="Europe/Madrid"))
    assert set(t["Local"]) == {"Dortmund", "Viktoria Köln"} and set(t["Visitante"]) == {"FC Koln", "Borussia Dortmund II"}
    r = copas.resultados(tmp_path, hist, {"DFB"})
    assert r[["Local", "Visitante", "GH", "GA"]].values.tolist() == [["Dortmund", "FC Koln", 3, 1]]                 # el 1-0 sin minuto se queda fuera
    assert copas.dos_goles(tmp_path, hist, r, {"DFB"}) == {("DFB", "2026-12-02", "Dortmund", "FC Koln", "1X2:0")}
    assert set(casas.partidos(t, hist.iloc[:0])["Div"]) == {"DFB"}
    # una liga sin histórico: entra con sus cuotas, su resultado no lleva prórroga y todas tienen país, nombre y carpeta
    from pronosticador import ligas
    assert set(copas.OTRAS) == set(ligas.OTRAS) and not set(ligas.OTRAS) & (set(ligas.LIGAS) | set(ligas.COPAS)) and all(ligas.pais_de(d) for d in ligas.TODAS) and ligas.pais_de("X") == ""
    tablas[("MAR", "fixtures")] = pd.DataFrame({"date": ["2026-12-08"], "home": ["Wydad"], "away": ["Raja"]})
    tablas[("MAR", "results")] = pd.DataFrame({"date": ["2026-12-02"], "home": ["Raja"], "away": ["Wydad"], "ft_home": [2], "ft_away": [1]})
    tablas[("MAR", "odds_markets")] = tablas["DFB", "odds_markets"].query("match_id.str.contains('dortmund_vs')").assign(match_id="MAR_20261208T1900_wydad_vs_raja")
    t = copas.cuotas(tmp_path, hist, pd.Timestamp("2026-12-07 10:00", tz="Europe/Madrid"))
    assert set(t.loc[t["Div"] == "MAR", "Local"]) == {"Wydad"}
    sin = t[t["Div"] == "MAR"].assign(b365=np.nan)                 # sin la cuota de Bet365 también vale, pero solo en estas
    assert len(casas.partidos(sin, hist.iloc[:0], copas.OTRAS)) == 1 and casas.partidos(sin, hist.iloc[:0]).empty
    assert copas.resultados(tmp_path, hist, {"MAR"})[["Local", "GH", "GA"]].values.tolist() == [["Raja", 2, 1]]


def test_si_sube_la_cuota_sube_la_minima(tmp_path):
    """Una cuota que sube dice que el mercado se fía menos: baja el porcentaje y sube la mínima. Si baja, la mínima no se toca y la apuesta se cae."""
    from pronosticador import oferta
    dia = pd.Timestamp("2026-12-26")
    f = pd.DataFrame({"i": range(3), "Fecha": dia, "Hora": "15:00", "Div": "SP1", "Local": ["L0", "L1", "L2"], "Visitante": ["V0", "V1", "V2"], "categoria": "Resultado", "clave": "1X2:0", "cara": 1, "plantilla": "Gana {L}",
                      "p": np.array([.574, .675, .50]) - .015, "normal": .45, "ok": np.nan, "p2g": [.574, .675, .50], "bono": .015, "cuota": [1.85, 1.57, 2.10], "cuota_max": 9., "bwin": np.nan, "casa": ""})
    registro.apuntar(tmp_path / "r.csv", oferta.con_ventaja(f), "a")
    r = registro.mirar(tmp_path / "r.csv", {("SP1", l, v, "1X2:0"): (q, "2026-12-26 08:40") for l, v, q in (("L0", "V0", 1.91), ("L1", "V1", 1.48), ("L2", "V2", 2.12))}, {}, "2026-12-26 08:45")
    x = {j["p"][0]["partido"][:2]: j for j in registro.elegidas(r, 2)["dias"][0]["j"]}
    assert x["L0"]["cuota_min"] == cuota_minima(.574 / 1.02 * 1.85 / 1.91) and abs(x["L0"]["prob"] - .574 * 1.85 / 1.91) < 1e-3
    assert x["L1"]["cuota_min"] == cuota_minima(.675 / 1.02) and x["L2"]["prob"] == .5            # baja, o sube menos de un 2 %: igual
    assert list(r.loc[registro._caidas(r) & (r["mia"] == 2), "local"]) == ["L1"]


def test_las_caidas_dejan_sitio(tmp_path):
    """Con cuotas de hoy, el sitio de las que bajaron lo ocupa otra que ya estaba apuntada. Con cuotas viejas no se cambia nada, y nunca entra una que ya ha empezado."""
    from pronosticador import oferta
    dia, k = pd.Timestamp("2026-12-26"), 5
    f = pd.DataFrame({"i": range(k), "Fecha": dia, "Hora": ["15:00"] * 4 + ["08:00"], "Div": "SP1", "Local": [f"L{j}" for j in range(k)], "Visitante": [f"V{j}" for j in range(k)], "categoria": "Resultado", "clave": "1X2:0", "cara": 1, "plantilla": "Gana {L}",
                      "p": np.array([.574, .675, .50, .661, .66]) - .015, "normal": .45, "ok": np.nan, "p2g": [.574, .675, .50, .661, .66], "bono": .015, "cuota": [1.85, 1.57, 2.13, 1.555, 1.555], "cuota_max": 9., "bwin": np.nan, "casa": ""})
    ruta, mias = tmp_path / "r.csv", lambda r: sorted(r.loc[r["mia"] == 2, "local"])
    assert mias(registro.apuntar(ruta, oferta.con_ventaja(f), "2026-12-26 08:08")) == ["L0", "L1", "L2"]
    registro.mirar(ruta, {("SP1", "L1", "V1", "1X2:0"): (1.48, "2026-12-26 08:40"), ("SP1", "L2", "V2", "1X2:0"): (1.96, "2026-12-26 08:40")}, {}, "2026-12-26 08:45")
    assert mias(registro.apuntar(ruta, oferta.con_ventaja(f), "2026-12-26 09:15")) == ["L0", "L1", "L2"]
    assert mias(registro.apuntar(ruta, oferta.con_ventaja(f), "2026-12-26 09:20", repone=True)) == ["L0", "L1", "L2", "L3"]


def test_cuota_de_aqui():
    """Los favoritos de segunda pagan menos en España; la Premier, los no favoritos y el resto se quedan igual."""
    from pronosticador.oferta import aqui
    assert [aqui("E1", q) for q in (2.0, 1.57, 2.25, 1.85)] == [1.96, 1.54, 2.2, 1.81]
    assert aqui("E1", 3.3) == 3.3 and aqui("E0", 1.91) == 1.91 and aqui("B1", 1.5) == 1.5


def test_jugadores(tmp_path):
    """El que más remata sale con más probabilidad, las bajas no salen, y solo cuentan los que fueron titulares."""
    from pronosticador import jugadores as J
    filas = []
    for n in range(12):
        for lado, eq in (("H", "A" if n % 2 else "B"), ("A", "B" if n % 2 else "A")):
            for k in range(11):
                pu = "G" if k == 0 else "F" if k == 1 else "CM" if k < 6 else "CD-L"
                filas.append({"Div": "E0", "Fecha": pd.Timestamp("2026-09-01") + pd.Timedelta(days=7 * n), "Local": "A" if n % 2 else "B", "Visitante": "B" if n % 2 else "A", "side": lado, "player_id": k + (100 if eq == "B" else 0),
                              "name": f"Nombre{'abcdefghijk'[k]} {'De' if k == 2 else ''} Apellido{'abcdefghijk'[k]}{eq}", "puesto": {"G": "P", "F": "F", "CM": "M"}.get(pu, "D"), "starter": 1, "minutes": 90, "shots": 4 if k == 1 else int(k == 3 and n % 2), "sot": 2 if k == 1 else 0,
                              "goals": int(k == 1 and n % 3 == 0), "assists": 0, "ga": int(k == 1 and n % 3 == 0), "fouls_committed": 1, "fouls_suffered": 1, "yellow": 0})
    p = pd.DataFrame(filas)
    # la liga necesita más partidos para tener una media
    m = J.Memoria(p)
    assert len(m.once("E0", "A")) == 11
    x, y = (m.medias(i, "E0", "A", "B", True) for i in (1, 7))
    assert x["shots"] > 2 > y["shots"] and J.al_menos("shots", x["shots"], 1) > J.al_menos("shots", x["shots"], 2) > J.al_menos("shots", x["shots"], 3)
    js = J.del_partido(m, "E0", "A", "B")
    assert js and all(.3 <= j["p"] <= .82 and j["i"] % 100 != 0 for j in js) and {j["i"] for j in js if "fouls" not in j["c"]} <= {1, 101, 3, 103}
    sin = J.del_partido(m, "E0", "A", "B", {"l": ["ApellidobA"], "v": ["ApellidobB (duda)"]})
    assert 1 not in {j["i"] for j in sin} and all(j.get("d") == 1 for j in sin if j["i"] == 101) and all(not j.get("d") for j in J.elegir(sin))
    r = pd.DataFrame([["2026-11-17", "E0", "A", "B", "x", i, "shots", 2, .6, "", np.nan] for i in (1, 7, 999)] + [["2026-12-25", "E0", "A", "B", "x", 1, "shots", 2, .6, "", np.nan]], columns=J.COLS)
    assert (p["Fecha"] == "2026-11-17").any()
    q = J.liquidar(r, p, pd.Timestamp("2026-12-26"))
    assert q["ok"].tolist()[:3] == [1, 0, -1] and np.isnan(q["ok"].iloc[3]) and J._balance(q)["n"] == 2
    assert J._falta("Erling Haaland", ["Haaland (duda)"]) == "d" and J._falta("Virgil van Dijk", ["Van Dijk"]) == "b" and J._falta("João Pedro", ["Neto"]) == ""


def test_victorias_cerca():
    """Se enseñan las victorias que casi llegan a la mínima: una por partido, con el último precio conocido, y ni las que ya compensan ni las que cuestan mucho."""
    from pronosticador import oferta
    fila = lambda n, k, p, q, f="2026-12-26": {"Fecha": pd.Timestamp(f), "Hora": "15:00", "Div": "E0", "Local": f"L{n}", "Visitante": f"V{n}", "clave": k, "cara": 1, "p2g": p, "cuota": q}
    f = pd.DataFrame([fila(1, "1X2:0", .66, 1.50), fila(1, "1X2:2", .20, 4.9), fila(2, "1X2:2", .50, 2.10), fila(3, "1X2:0", .50, 1.85), fila(4, "1X2:0", .60, 1.70), fila(5, "GT2.5", .60, 1.65), fila(6, "1X2:0", .60, 1.65, "2026-12-29"), fila(7, "1X2:0", .60, 1.65, "2026-12-30")])
    x = oferta.cerca(f, {("E0", "L4", "V4", "1X2:0"): (1.62, "2026-12-26 12:38")})
    assert [(y["partido"], y["k"], y["a"]) for y in x] == [("L1 - V1", "1X2:0", 1.5), ("L4 - V4", "1X2:0", 1.62), ("L6 - V6", "1X2:0", 1.65)] and x[1]["ah"] == "2026-12-26 12:38" and x[0]["apuesta"] == "Gana L1"
    assert len(oferta.cerca(pd.DataFrame([fila(n, "1X2:0", .66, 1.5) for n in range(20)]), {})) == 8 and oferta.cerca(f.drop(columns="p2g"), {}) == []


def test_alineacion_y_lista_del_dia(tmp_path):
    """Con la alineación anunciada solo salen los que juegan. Y la tarea sabe qué partidos quedan y cuántos había."""
    from pronosticador import __main__ as M, jugadores as J
    mem = type("M", (), {})()
    mem.onces, mem.jug = {("E0", "A"): [{1, 2}, {2, 3}]}, {1: {"nom": "Erling Haaland"}, 2: {"nom": "Rúben Dias"}, 3: {"nom": "Phil Foden"}}
    assert J._once_dado(mem, "E0", "A", ["Haaland", "Dias", "Un Desconocido"]) == [1, 2] and J._once_dado(mem, "E0", "B", ["Haaland"]) == []
    ruta, hoy = tmp_path / "hoy.json", "2026-12-26"
    r = pd.DataFrame([{"fecha": hoy, "local": "A", "visitante": "B", "clave": "1X2:0", "mia": 2, "acierto": np.nan, "anulado": 0}])
    p = lambda l, v, d, **e: {"l": l, "v": v, "div": d, "hora": "16:00", "e": e}
    info = {"generado": hoy + " 09:20", "dias": [{"fecha": hoy, "partidos": [p("A", "B", "E0"), p("C", "D", "E1", j=[{"e": 1}]), p("E", "F", "E3"), p("G", "H", "SP1")]}], "cerca": [{"fecha": hoy, "partido": "G - H", "k": "1X2:2"}]}
    M.para_la_tarea(ruta, info, r, hoy)
    x = json.loads(ruta.read_text())
    assert (x["grandes"], x["quedan"], x["paises"]) == (3, 4, {"Inglaterra": 3, "España": 1}) and [(y["partido"], y["precio"]) for y in x["partidos"]] == [("A - B", ["1X2:0"]), ("G - H", ["1X2:2"]), ("C - D", []), ("E - F", [])]
    info["dias"][0]["partidos"] = info["dias"][0]["partidos"][:1]
    M.para_la_tarea(ruta, info, r, hoy)
    x = json.loads(ruta.read_text())
    assert (x["grandes"], x["quedan"], x["total"]) == (3, 1, 4)


def test_once_de_hoy():
    """El once anunciado mueve la victoria pocos puntos, hacia el lado que toca, y la mínima va con ella."""
    from collections import defaultdict, deque
    from pronosticador import jugadores as J
    mem = type("M", (), {})()
    ape = [chr(97 + i) * 4 for i in range(23)]
    mem.jug = {i: {"nom": f"Nombre {ape[i]}"} for i in range(1, 23)}
    mem.minutos = {("E0", "A"): deque([{i: 1. for i in range(1, 12)}] * 6), ("E0", "B"): deque([{1: 1.}] * 3)}
    assert J.parecido(mem, "E0", "A", ape[1:12]) == 1 and J.parecido(mem, "E0", "A", ape[6:17]) == round(6 / 11, 3)
    assert J.parecido(mem, "E0", "A", ["Otro"] * 11) is None and J.parecido(mem, "E0", "B", [ape[1]] * 11) is None and J.parecido(mem, "E0", "A", [ape[1]]) is None
    assert J.puntos_del_once([1.2, 1.2], [J.ONCE_NORMAL] * 2) == [0, 0]
    a, b = J.puntos_del_once([1.0, 2.2], [J.ONCE_NORMAL, .4])
    assert a > 0 > b > -.25
    x = {"prob": .675, "cuota_min": 1.52}
    J.con_el_once(x, 1, [a, b], .02, lambda p: round(1 / p, 2))
    assert -.05 < x["on"] < 0 and x["prob"] < .675 and x["cuota_min"] > 1.51


def test_lectura_de_cada_partido():
    """El análisis de cada partido: lo mal escrito no entra, vale la cuota más reciente y solo cuentan las propuestas escritas antes de empezar."""
    from pronosticador import lectura
    dia = "2026-12-26"
    h = datos.limpiar(pd.DataFrame([{"Div": "E0", "Fecha": pd.Timestamp(dia), "Local": a, "Visitante": b, "GH": 2, "GA": 0, "H1H": 1, "H1A": 0, "TH": 8, "TA": 3, "CH": 5, "CA": 4} for a, b in (("A", "B"), ("C", "D"), ("E", "F"))]))
    p = lambda k, v, **o: {"k": k, "t": "x", "v": v, "si": ["s"], "no": [], **o}
    nn = {(dia, "A - B"): {"h": dia + " 12:00", "i": "16:00", "d": "E0", "c": {"1X2:0": [1.5, dia + " 15:00"]}, "p": [p("1X2:0", "clara", o=1.6, oh=dia + " 12:00"), p("DO:2+C7.5", "buena"), p("1X2:2", "fuera", o=5)]},
          (dia, "C - D"): {"h": dia + " 16:30", "i": "16:00", "d": "E0", "p": [p("1X2:0", "clara", o=2)]},                                  # escrito tarde
          (dia, "E - F"): {"h": dia + " 12:00", "i": "16:00", "d": "E0", "p": [p("NO:EXISTE", "buena"), {"v": "rara", "t": "x"}, "nada", p("1X2:2", "buena", o=3)]},
          ("2026-12-27", "G - H"): {"h": dia + " 12:00", "p": [p("", "buena")]}, ("2026-12-27", "I - J"): {"p": 3}}
    r = lectura.reunir(nn, h, [{"fecha": "2026-12-27", "partidos": [{"l": "G", "v": "H", "hora": "18:00", "div": "SP1"}]}])
    assert (r["n"], r["ok"], r["nq"], r["saldo"]) == (3, 2, 2, -.5)
    j = {(x["m"], x["k"]): x for x in r["dias"][0]["j"]}
    assert j["A - B", "1X2:0"]["o"] == 1.5 and j["A - B", "1X2:2"]["ok"] == 0 and "ok" not in j["E - F", "NO:EXISTE"] and len(j) == 6
    assert [x["v"] for x in r["dias"][0]["j"]] == ["clara"] * 2 + ["buena"] * 3 + ["fuera"] and r["dias"][1]["j"][0]["hora"] == "18:00"
    assert lectura.reunir({(dia, "A - B"): {"p": [p("G3.5!", "buena"), p("G1.5!", "buena")]}}, h, [])["ok"] == 1              # «menos de»
    assert lectura.reunir({}, h, []) == {"n": 0, "ok": 0, "nq": 0, "saldo": 0., "dias": []}
    d = lectura.dossier({"l": "A", "v": "B", "p": [.5, None], "q": [1.9, 3.4, 4], "e": {"g": [1.6, .9], "f": ["GGP", "PPE"], "an": {"t": [[1, 30, 12], [9, 12, 12]], "e": [["2026-01-02", "B", 0, 1]]}}},
                        [{"k": "1X2:0", "t": "Gana {L}"}, {"k": "BTTS", "t": "Ambos marcan: sí"}])
    assert d["prob"] == {"1X2:0": ["Gana A", 50]} and d["espera"] == {"goles": [1.6, .9]} and d["si gana A"]["a favor"] and d["entre ellos"] == ["2026-01-02 (campo de B): 0-1"]


def test_criba_de_todo_el_mercado(motor, liga):
    """Lo que más destaca de todos los partidos del día: probable, fuera de lo normal, cumplido por los dos y sin repetir tipo."""
    from pronosticador import lectura
    mod, mt, x, _ = motor
    corte = x["Fecha"].max()
    y = x[x["Fecha"] == corte]
    f = candidatas(y, mod.predecir(y), mt, liga[liga["Fecha"] < corte])
    c = lectura.criba(f, liga[liga["Fecha"] < corte], f"{corte:%Y-%m-%d}", n=20)
    assert 0 < len(c) <= 20 and all(58 <= u["prob"] <= 88 and u["prob"] > u["normal"] for u in c)
    assert max(pd.Series([u["partido"] for u in c]).value_counts()) <= 3 and all(int(v.split(" de ")[0]) / int(v.split(" de ")[1]) >= .6 for u in c for k, v in u.items() if k in u["partido"].split(" - "))
    assert lectura.criba(f, liga, "2030-01-01") == []
