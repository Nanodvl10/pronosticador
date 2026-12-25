"""De medias esperadas a probabilidades de cada apuesta, y corrección final (calibración)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import gammaln, ndtr, ndtri
from sklearn.linear_model import LogisticRegression

from .modelo import reales

# Orden en el que se muestran
COMBI = "Victoria y tiros"
CATEGORIAS = ["Resultado", COMBI, "Doble oportunidad", "Goles", "Ambos marcan", "Goles por equipo", "Hándicap",
              "1ª parte", "Córners", "Córners por equipo", "Tarjetas", "Tarjetas por equipo",
              "Tiros a puerta", "Tiros a puerta por equipo"]
LINEAS_TOTAL = {"C": np.arange(6.5, 14), "K": np.arange(1.5, 8), "T": np.arange(5.5, 13)}
LINEAS_EQUIPO = {"C": np.arange(2.5, 8), "K": np.arange(.5, 4), "T": np.arange(1.5, 8)}
CAT_STAT = {"C": "Córners", "K": "Tarjetas", "T": "Tiros a puerta"}
TXT_STAT = {"C": "córners", "K": "tarjetas", "T": "tiros a puerta"}
NMAX = {"C": 40, "K": 25, "T": 45}
# Ganar y tirar mucho van juntos: multiplicar las dos probabilidades se queda corto (31 % en vez del 37 % que salió).
# JUNTAS mide cuánto; se ajustó con 20.000 casos de 2014 a 2022. De 2022 a 2026, sin haberlos visto, 4.372 combinaciones prometían un 53,7 % y salió un 54,0 %
JUNTAS, LINEAS_COMBI, FAVORITO = .39, np.arange(2.5, 8), .40


@dataclass(frozen=True)
class Mercado:
    """Apuesta de sí/no. `clave` agrupa las dos caras; `texto` y `contra` son cómo se leen."""
    clave: str
    categoria: str
    texto: str
    contra: str | None = None


def juntas(p, q, r=JUNTAS):
    """Probabilidad de que pasen las dos cosas cuando una empuja a la otra (cópula normal)."""
    a, b = ndtri(np.clip(p, 1e-4, 1 - 1e-4)), ndtri(np.clip(q, 1e-4, 1 - 1e-4))
    u, w = np.polynomial.legendre.leggauss(24)
    s = 0.
    for t, k in zip((u + 1) / 2 * r, w):
        s = s + k * np.exp(-(a * a - 2 * t * a * b + b * b) / (2 * (1 - t * t))) / np.sqrt(1 - t * t)
    return ndtr(a) * ndtr(b) + s * r / (4 * np.pi)


def _pois(lam, n=13):
    k = np.arange(n)
    lam = np.clip(np.asarray(lam, float), 1e-3, None)[:, None]
    return np.exp(k * np.log(lam) - lam - gammaln(k + 1))


def _nb(media, r, n):
    """Binomial negativa: como Poisson pero con la variabilidad extra que se ve en córners o tarjetas."""
    k = np.arange(n)
    m = np.clip(np.asarray(media, float), 1e-3, None)[:, None]
    if not np.isfinite(r):
        return _pois(media, n)
    return np.exp(gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + m)) + k * np.log(m / (r + m)))


def matriz_goles(lh, la, rho, n=13):
    """Probabilidad de cada marcador, con el ajuste de Dixon-Coles para 0-0, 1-0, 0-1 y 1-1."""
    m = _pois(lh, n)[:, :, None] * _pois(la, n)[:, None, :]
    lh, la = np.asarray(lh, float), np.asarray(la, float)
    m[:, 0, 0] *= np.clip(1 - lh * la * rho, .5, 1.5)
    m[:, 0, 1] *= np.clip(1 + lh * rho, .5, 1.5)
    m[:, 1, 0] *= np.clip(1 + la * rho, .5, 1.5)
    m[:, 1, 1] *= 1 - rho
    return m / m.sum((1, 2), keepdims=True)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def goles_finales(x: pd.DataFrame, l: pd.DataFrame):
    """Media geométrica entre modelo y mercado; sin cuotas, solo modelo."""
    out = []
    for q in "ha":
        m, k = l[f"LG{q}"].to_numpy(), x[f"mG{q}"].to_numpy()
        out.append(np.where(np.isnan(k), m, np.sqrt(m * np.where(np.isnan(k), 1, k))))
    return out


@dataclass
class Motor:
    """Dispersión y calibración, aprendidas solo de predicciones hechas a ciegas (fuera de muestra)."""
    rho: float = -.04
    rho1: float = -.04
    disp: dict = field(default_factory=dict)
    cal: dict = field(default_factory=dict)
    base: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- probabilidades en bruto
    def _brutas(self, x, l) -> tuple[dict, dict]:
        """(binarios {Mercado: p}, a tres {clave: matriz n×3})"""
        lh, la = goles_finales(x, l)
        M = matriz_goles(lh, la, self.rho)
        n = M.shape[1]
        i, j = np.indices((n, n))
        s = lambda c: M[:, c].sum(1)
        b, t = {}, {}
        t["1X2"] = np.column_stack([s(i > j), s(i == j), s(i < j)])
        for L in (.5, 1.5, 2.5, 3.5, 4.5):
            b[Mercado(f"G{L}", "Goles", f"Más de {L} goles", f"Menos de {L} goles")] = s(i + j > L)
        b[Mercado("BTTS", "Ambos marcan", "Ambos marcan: sí", "Ambos marcan: no")] = s((i > 0) & (j > 0))
        for q, eq, e in (("h", "{L}", i), ("a", "{V}", j)):
            for L in (.5, 1.5, 2.5):
                b[Mercado(f"G{q}{L}", "Goles por equipo", f"{eq} más de {L} goles", f"{eq} menos de {L} goles")] = s(e > L)
        for L in (1.5, 2.5):
            b[Mercado(f"AHh{L}", "Hándicap", f"{{L}} -{L}", f"{{V}} +{L}")] = s(i - j > L)
            b[Mercado(f"AHa{L}", "Hándicap", f"{{V}} -{L}", f"{{L}} +{L}")] = s(j - i > L)
        H = matriz_goles(l["LH1h"], l["LH1a"], self.rho1, 9)
        i, j = np.indices((9, 9))
        s1 = lambda c: H[:, c].sum(1)
        t["H1X2"] = np.column_stack([s1(i > j), s1(i == j), s1(i < j)])
        for L in (.5, 1.5):
            b[Mercado(f"H{L}", "1ª parte", f"Más de {L} goles en la 1ª parte", f"Menos de {L} goles en la 1ª parte")] = s1(i + j > L)
        for z in "CKT":
            a, c, N, w = l[f"L{z}h"].to_numpy(), l[f"L{z}a"].to_numpy(), NMAX[z], TXT_STAT[z]
            rt, re = self.disp.get(z, (np.inf, np.inf))
            acum = np.cumsum(_nb(a + c, rt, N), 1)
            for L in LINEAS_TOTAL[z]:
                b[Mercado(f"{z}{L}", CAT_STAT[z], f"Más de {L} {w}", f"Menos de {L} {w}")] = 1 - acum[:, int(L)]
            ph, pa = _nb(a, re, N), _nb(c, re, N)
            for q, eq, P in (("h", "{L}", ph), ("a", "{V}", pa)):
                ac = np.cumsum(P, 1)
                for L in LINEAS_EQUIPO[z]:
                    b[Mercado(f"{z}{q}{L}", CAT_STAT[z] + " por equipo", f"{eq} más de {L} {w}", f"{eq} menos de {L} {w}")] = 1 - ac[:, int(L)]
            if z == "C":
                ch, ca = np.cumsum(ph, 1), np.cumsum(pa, 1)
                g = (ph[:, 1:] * ca[:, :-1]).sum(1)
                e = (ph * pa).sum(1)
                t["C1X2"] = np.column_stack([g, e, 1 - g - e])
        return b, t

    # ---------------------------------------------------------------- ajuste
    def ajustar(self, x: pd.DataFrame, l: pd.DataFrame) -> "Motor":
        """x, l: partidos ya jugados con predicciones que NO vieron su resultado."""
        lh, la = goles_finales(x, l)
        gh, ga = reales(x, "G")
        self.rho = self._rho(lh, la, gh, ga)
        h1, a1 = reales(x, "H1")
        self.rho1 = self._rho(l["LH1h"].to_numpy(), l["LH1a"].to_numpy(), h1, a1)
        for z in "CKT":
            h, a = reales(x, z)
            mh, ma = l[f"L{z}h"].to_numpy(), l[f"L{z}a"].to_numpy()
            self.disp[z] = (self._r(h + a, mh + ma), self._r(np.r_[h, a], np.r_[mh, ma]))
        b, t = self._brutas(x, l)
        res, res3 = resultados(x)
        edad = (x["Fecha"].max() - x["Fecha"]).dt.days.to_numpy() / 365.25
        w = .5 ** (edad / 4)
        for m, p in b.items():
            y = res[m.clave]
            ok = ~np.isnan(y) & ~np.isnan(p)
            X = self._rasgos(m.clave, p, x)
            g = LogisticRegression(C=10., max_iter=500).fit(X[ok], y[ok].astype(int), sample_weight=w[ok])
            self.cal[m.clave] = (g.intercept_[0], g.coef_[0])
            self.base[m.clave] = float(np.average(y[ok], weights=w[ok]))
        for k, P in t.items():
            y = res3[k]
            ok = ~np.isnan(y) & ~np.isnan(P).any(1)
            for con in ((True, False) if k == "1X2" else (False,)):
                X, v = self._rasgos3(P, x, con)
                o = ok & v
                g = LogisticRegression(C=10., max_iter=1000).fit(X[o], y[o].astype(int), sample_weight=w[o])
                self.cal[(k, con)] = (g.intercept_, g.coef_)
            self.base[k] = np.array([np.average(y[ok] == c, weights=w[ok]) for c in range(3)])
        return self

    @staticmethod
    def _rho(lh, la, gh, ga):
        ok = ~(np.isnan(gh) | np.isnan(lh) | np.isnan(la))
        lh, la, gh, ga = lh[ok], la[ok], gh[ok], ga[ok]
        mejor = (np.inf, 0.)
        for r in np.arange(-.15, .1001, .01):
            t = np.ones(len(lh))
            for (i, j), v in {(0, 0): 1 - lh * la * r, (0, 1): 1 + lh * r, (1, 0): 1 + la * r, (1, 1): 1 - r + 0 * lh}.items():
                t = np.where((gh == i) & (ga == j), v, t)
            mejor = min(mejor, (-np.log(np.clip(t, .1, None)).sum(), float(r)))
        return mejor[1]

    @staticmethod
    def _r(y, m):
        ok = ~(np.isnan(y) | np.isnan(m))
        y, m = y[ok], m[ok]
        extra = ((y - m) ** 2 - m).sum() / (m ** 2).sum()
        return 1 / extra if extra > 1e-4 else np.inf

    @staticmethod
    def _rasgos(clave, p, x):
        lp = _logit(p)
        if clave == "G2.5":               # aquí sí hay cuota directa con la que contrastar
            q = _logit(x["mp25"].to_numpy(float))
            return np.column_stack([lp, np.where(np.isnan(q), lp, q)])
        return lp[:, None]

    @staticmethod
    def _rasgos3(P, x, con_mercado):
        c = lambda Z: np.column_stack([np.log(Z[:, 0] / Z[:, 1]), np.log(Z[:, 2] / Z[:, 1])])
        X, v = c(np.clip(P, 1e-4, 1)), np.ones(len(P), bool)
        if con_mercado:
            Q = x[["mp1", "mpX", "mp2"]].to_numpy(float)
            v = ~np.isnan(Q).any(1)
            X = np.column_stack([X, c(np.where(v[:, None], np.clip(Q, 1e-4, 1), 1 / 3))])
        return X, v

    # ---------------------------------------------------------------- predicción final
    def probabilidades(self, x: pd.DataFrame, l: pd.DataFrame) -> dict[Mercado, np.ndarray]:
        b, t = self._brutas(x, l)
        out = {}
        for m, p in b.items():
            a, c = self.cal[m.clave]
            out[m] = 1 / (1 + np.exp(-(a + self._rasgos(m.clave, p, x) @ c)))
        # "Más de 3,5" nunca puede ser más probable que "más de 2,5"
        fam: dict[str, list] = {}
        for m in out:
            if m.clave != "BTTS":
                fam.setdefault(m.clave.rstrip("0123456789.") if not m.clave.startswith("H") else "H", []).append(m)
        for ms in fam.values():
            ms.sort(key=lambda m: float("".join(c for c in m.clave if c in "0123456789.")))
            for u, v in zip(ms[:-1], ms[1:]):
                out[v] = np.minimum(out[v], out[u])
        tres = {}
        for k, P in t.items():
            def soft(con):
                X, v = self._rasgos3(P, x, con)
                a, c = self.cal[(k, con)]
                e = a + X @ c.T
                e = np.exp(e - e.max(1, keepdims=True))
                return e / e.sum(1, keepdims=True), v
            q, _ = soft(False)
            if k == "1X2":
                r, v = soft(True)
                q = np.where(v[:, None], r, q)
            tres[k] = q
        q = tres["1X2"]
        for c, txt in enumerate(("Gana {L}", "Empate", "Gana {V}")):
            out[Mercado(f"1X2:{c}", "Resultado", txt)] = q[:, c]
        for c, txt in enumerate(("{V} o empate", "Sin empate (gana uno de los dos)", "{L} o empate")):
            out[Mercado(f"DO:{c}", "Doble oportunidad", txt)] = 1 - q[:, c]
        for c, txt in enumerate(("{L} gana la 1ª parte", "Empate al descanso", "{V} gana la 1ª parte")):
            out[Mercado(f"H1X2:{c}", "1ª parte", txt)] = tres["H1X2"][:, c]
        for c, txt in ((0, "{L} saca más córners"), (2, "{V} saca más córners")):
            out[Mercado(f"C1X2:{c}", "Córners", txt)] = tres["C1X2"][:, c]
        tiros = {m.clave: p for m, p in out.items() if m.clave[:2] in ("Th", "Ta")}
        for c, lado, eq in ((0, "h", "{L}"), (2, "a", "{V}")):         # solo del equipo que puede ganar: del otro no interesa
            for L in LINEAS_COMBI:
                p = np.where(q[:, c] >= FAVORITO, juntas(q[:, c], tiros[f"T{lado}{L}"]), np.nan)
                out[Mercado(f"1X2:{c}+T{lado}{L}", COMBI, f"Gana {eq} y tira más de {L} a puerta")] = p
        return out


def resultados(x: pd.DataFrame) -> tuple[dict, dict]:
    """Qué pasó de verdad en cada mercado (1/0, NaN si no hay dato)."""
    def mas(v, L):
        return np.where(np.isnan(v), np.nan, (v > L).astype(float))

    def tres(h, a):
        return np.where(np.isnan(h + a), np.nan, np.where(h > a, 0., np.where(h == a, 1., 2.)))
    gh, ga = reales(x, "G")
    h1, a1 = reales(x, "H1")
    r = {f"G{L}": mas(gh + ga, L) for L in (.5, 1.5, 2.5, 3.5, 4.5)}
    r["BTTS"] = np.where(np.isnan(gh + ga), np.nan, ((gh > 0) & (ga > 0)).astype(float))
    for L in (.5, 1.5, 2.5):
        r[f"Gh{L}"], r[f"Ga{L}"] = mas(gh, L), mas(ga, L)
    for L in (1.5, 2.5):
        r[f"AHh{L}"], r[f"AHa{L}"] = mas(gh - ga, L), mas(ga - gh, L)
    for L in (.5, 1.5):
        r[f"H{L}"] = mas(h1 + a1, L)
    r3 = {"1X2": tres(gh, ga), "H1X2": tres(h1, a1)}
    for z in "CKT":
        h, a = reales(x, z)
        for L in LINEAS_TOTAL[z]:
            r[f"{z}{L}"] = mas(h + a, L)
        for L in LINEAS_EQUIPO[z]:
            r[f"{z}h{L}"], r[f"{z}a{L}"] = mas(h, L), mas(a, L)
        if z == "C":
            r3["C1X2"] = tres(h, a)
    return r, r3


def acierto(m: Mercado, res: dict, res3: dict) -> np.ndarray:
    """1/0/NaN de la cara principal de un mercado."""
    if "+" in m.clave:                # dos cosas a la vez
        return np.prod([acierto(Mercado(k, m.categoria, ""), res, res3) for k in m.clave.split("+")], axis=0)
    if ":" not in m.clave:
        return res[m.clave]
    k, c = m.clave.split(":")
    y = res3["1X2" if k == "DO" else k]
    v = (y != int(c)) if k == "DO" else (y == int(c))
    return np.where(np.isnan(y), np.nan, v.astype(float))
