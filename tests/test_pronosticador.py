import numpy as np
import pandas as pd
import pytest

from pronosticador import datos, ratings, registro
from pronosticador.__main__ import predecir
from pronosticador.cuotas import goles_implicitos, poisson, sin_margen
from pronosticador.mercados import Motor, _nb, matriz_goles
from pronosticador.modelo import Modelo, preparar
from pronosticador.ranking import candidatas, catalogo, cuota_minima, elegir, fichas, hora_espanola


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
                        g |= {"SH": g["TH"] + 8, "SA": g["TA"] + 6, "RH": 0, "RA": 0}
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
    for por in ("ventaja", "prob"):
        t = elegir(candidatas(x, l, mt, liga), 5, por=por)
        assert t["p"].between(.65, .80).all()
        assert t.groupby(["Fecha", "categoria"]).size().max() <= 5
        assert not t.duplicated(["Fecha", "categoria", "i"]).any()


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
    t = elegir(predecir(liga[liga["Fecha"] < corte], prox, {"modelo": mod, "motor": mt})[0])
    registro.apuntar(ruta, t, "ahora")
    n = len(registro.apuntar(ruta, t.assign(p=.99), "luego"))
    r = registro.leer(ruta)
    assert n == len(r) and r["prob"].max() < .9 and registro.resumen(r)["n"] == 0
    r = registro.liquidar(ruta, liga)
    assert r["acierto"].isin([0, 1]).all()
    uno = r[(r["clave"] == "1X2:0")].iloc[0]
    q = prox[(prox["Local"] == uno["local"]) & (prox["Div"] == uno["div"])].iloc[0]
    assert uno["acierto"] == float(q["GH"] > q["GA"])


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
    r = pd.DataFrame({"fecha": "2026-12-23", "local": "a", "visitante": "b", "apuesta": "x", "prob": .72,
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
