"""Catálogo de ligas: código de football-data.co.uk -> (país, nombre, nivel)."""
LIGAS = {
    "SP1": ("ESP", "LaLiga", 0), "SP2": ("ESP", "LaLiga 2", 1),
    "E0": ("ENG", "Premier League", 0), "E1": ("ENG", "Championship", 1),
    "E2": ("ENG", "League One", 2), "E3": ("ENG", "League Two", 3),
    "EC": ("ENG", "National League", 4),
    "I1": ("ITA", "Serie A", 0), "I2": ("ITA", "Serie B", 1),
    "D1": ("GER", "Bundesliga", 0), "D2": ("GER", "2. Bundesliga", 1),
    "F1": ("FRA", "Ligue 1", 0), "F2": ("FRA", "Ligue 2", 1),
    "N1": ("NED", "Eredivisie", 0), "P1": ("POR", "Liga Portugal", 0),
    "B1": ("BEL", "Pro League", 0), "T1": ("TUR", "Süper Lig", 0),
    "G1": ("GRE", "Superliga griega", 0),
    "SC0": ("SCO", "Premiership escocesa", 0), "SC1": ("SCO", "Championship escocesa", 1),
    "SC2": ("SCO", "League One escocesa", 2), "SC3": ("SCO", "League Two escocesa", 3),
    # Ligas "extra": solo resultado y cuotas 1X2, sin córners ni tarjetas
    "NOR": ("NOR", "Eliteserien (Noruega)", 0), "SWE": ("SWE", "Allsvenskan (Suecia)", 0),
    "DNK": ("DEN", "Superliga (Dinamarca)", 0), "FIN": ("FIN", "Veikkausliiga (Finlandia)", 0),
    "AUT": ("AUT", "Bundesliga (Austria)", 0), "SWZ": ("SUI", "Super League (Suiza)", 0),
    "POL": ("POL", "Ekstraklasa (Polonia)", 0), "ROU": ("ROM", "Liga 1 (Rumanía)", 0),
    "IRL": ("IRL", "Premier Division (Irlanda)", 0), "RUS": ("RUS", "Premier League (Rusia)", 0),
    "ARG": ("ARG", "Liga Profesional (Argentina)", 0), "BRA": ("BRA", "Brasileirão", 0),
    "MEX": ("MEX", "Liga MX", 0), "USA": ("USA", "MLS", 0),
    "JPN": ("JAP", "J1 League (Japón)", 0), "CHN": ("CHN", "Super Liga (China)", 0),
}
# Copas y competiciones europeas: solo con lo que dicen las casas (`copas.py`)
COPAS = {
    "UCL": ("EUR", "Champions League", 0), "UEL": ("EUR", "Europa League", 0), "UEC": ("EUR", "Conference League", 0),
    "CDR": ("ESP", "Copa del Rey", 0), "FAC": ("ENG", "FA Cup", 0), "EFL": ("ENG", "Copa de la Liga inglesa", 0),
    "CIT": ("ITA", "Copa de Italia", 0), "SCI": ("ITA", "Supercopa de Italia", 0), "DFB": ("GER", "Copa de Alemania", 0), "CDF": ("FRA", "Copa de Francia", 0),
    "KNV": ("NED", "Copa de Países Bajos", 0), "TAC": ("POR", "Copa de Portugal", 0), "SFA": ("SCO", "Copa de Escocia", 0), "SLC": ("SCO", "Copa de la Liga escocesa", 0),
}
# En el orden en que se enseñan: las europeas, delante
TODAS = {**{k: v for k, v in COPAS.items() if v[0] == "EUR"}, **LIGAS, **{k: v for k, v in COPAS.items() if v[0] != "EUR"}}
# El histórico público usa otros códigos para algunas ligas extra
ALIAS = {"DEN": "DNK", "SUI": "SWZ", "ROM": "ROU", "JAP": "JPN"}
PRINCIPALES = [k for k in LIGAS if k[-1].isdigit() or k == "EC"]
EXTRA = [k for k in LIGAS if k not in PRINCIPALES]


def pais(div: str) -> str:
    return TODAS[div][0]


def nombre(div: str) -> str:
    return TODAS[div][1]


def nivel(div: str) -> int:
    return TODAS[div][2]
