"""La lista corta de cada día: hasta 5 apuestas de las que casi siempre salen, para no tener que mirar el resto.

Se valoran todas las ligas y mercados en los que se conoce la cuota de Bet365. Entran las que salen entre el 75 y el 82 % de las veces,
según nosotros y según las demás casas, si Bet365 no paga más de un 3 % por debajo de lo que valen. Mandan las que más se apartan de lo
normal en su liga. La racha de los equipos ya está dentro del modelo: añadirla aparte no mejoró nada en 2022-2026 (se enseña, no decide).

Aciertan mucho, pero no dan dinero por sí solas: Bet365 se queda de media un 2 % en ellas.
"""
from __future__ import annotations

import pandas as pd

from .ranking import prudente

NIVEL, AL_DIA, POR_CATEGORIA = "dia", 5, 2
P, CUOTA, PEOR = (.75, .82), 1.20, -.03
# A ciegas, de julio de 2018 a diciembre de 2026. `cinco`: de los días con cinco, en qué parte se acertaron 0, 1, 2, 3, 4 y 5
PRUEBA = {"n": 8221, "desde": "2018-07-01", "dicho": .7856, "real": .7813, "cinco": [0, .007, .068, .224, .426, .275]}


def del_dia(f: pd.DataFrame, hasta: pd.Timestamp) -> pd.DataFrame:
    """Las de hoy y mañana (`hasta`): más lejos aún cambian mucho las cuotas y lo que se sabe de cada equipo."""
    q = prudente(f)
    g = f[(f["Fecha"] <= hasta) & f["p"].between(*P) & (q >= P[0]) & (f["cuota"] >= CUOTA) & (f["cuota"] * q - 1 >= PEOR)]
    g = g.assign(ventaja=g["p"] - g["normal"], nivel=NIVEL).sort_values(["Fecha", "ventaja", "p", "i"], ascending=[True, False, False, True], kind="stable")
    return reparto(g.drop_duplicates(["Fecha", "i"]), ["Fecha"], "categoria")


def reparto(g: pd.DataFrame, dia: list[str], categoria: str) -> pd.DataFrame:
    """Que no sean todas del mismo mercado."""
    g = g[g.groupby([*dia, categoria]).cumcount() < POR_CATEGORIA]
    return g[g.groupby(dia).cumcount() < AL_DIA]
