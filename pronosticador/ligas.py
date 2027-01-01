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
# Ligas de las que no hay histórico: como en las copas, la probabilidad es la que dan las casas (`copas.py`)
OTRAS = {
    "N2": ("NED", "Eerste Divisie (2.ª)", 1), "P2": ("POR", "Liga Portugal 2", 1), "D3": ("GER", "3. Liga", 2), "I3": ("ITA", "Serie C, grupo A", 2),
    "B2": ("BEL", "Challenger Pro League (2.ª)", 1), "T2": ("TUR", "1. Lig (2.ª)", 1), "G2": ("GRE", "Super League 2 (2.ª)", 1),
    "CZE": ("CZE", "Liga checa", 0), "CRO": ("CRO", "HNL (Croacia)", 0), "SVK": ("SVK", "Niké Liga (Eslovaquia)", 0), "SVN": ("SVN", "Prva Liga (Eslovenia)", 0),
    "UKR": ("UKR", "Premier League (Ucrania)", 0), "CYP": ("CYP", "Primera División (Chipre)", 0), "WAL": ("WAL", "Cymru Premier (Gales)", 0),
    "MAR": ("MAR", "Botola Pro (Marruecos)", 0), "EGY": ("EGY", "Premier League (Egipto)", 0), "ALG": ("ALG", "Ligue 1 (Argelia)", 0),
    "UAE": ("UAE", "Pro League (Emiratos)", 0), "THA": ("THA", "Thai League 1", 0), "HKG": ("HKG", "Premier League (Hong Kong)", 0),
    "COL": ("COL", "Primera A (Colombia)", 0), "PER": ("PER", "Liga 1 (Perú)", 0), "BOL": ("BOL", "División Profesional (Bolivia)", 0), "CRC": ("CRC", "Primera División (Costa Rica)", 0),
    "AR2": ("ARG", "Primera Nacional (2.ª)", 1), "BR2": ("BRA", "Brasileirão Série B", 1),
}
PAISES = {"EUR": "Europa", "ESP": "España", "ENG": "Inglaterra", "ITA": "Italia", "GER": "Alemania", "FRA": "Francia", "NED": "Países Bajos", "POR": "Portugal", "BEL": "Bélgica",
          "TUR": "Turquía", "GRE": "Grecia", "SCO": "Escocia", "NOR": "Noruega", "SWE": "Suecia", "DEN": "Dinamarca", "FIN": "Finlandia", "AUT": "Austria", "SUI": "Suiza", "POL": "Polonia",
          "ROM": "Rumanía", "IRL": "Irlanda", "RUS": "Rusia", "ARG": "Argentina", "BRA": "Brasil", "MEX": "México", "USA": "Estados Unidos", "JAP": "Japón", "CHN": "China",
          "CZE": "Chequia", "CRO": "Croacia", "SVK": "Eslovaquia", "SVN": "Eslovenia", "UKR": "Ucrania", "CYP": "Chipre", "WAL": "Gales", "MAR": "Marruecos", "EGY": "Egipto", "ALG": "Argelia",
          "UAE": "Emiratos Árabes", "THA": "Tailandia", "HKG": "Hong Kong", "COL": "Colombia", "PER": "Perú", "BOL": "Bolivia", "CRC": "Costa Rica"}
# En el orden en que se enseñan: las europeas, delante
TODAS = {**{k: v for k, v in COPAS.items() if v[0] == "EUR"}, **LIGAS, **{k: v for k, v in COPAS.items() if v[0] != "EUR"}, **OTRAS}
# El histórico público usa otros códigos para algunas ligas extra
ALIAS = {"DEN": "DNK", "SUI": "SWZ", "ROM": "ROU", "JAP": "JPN"}
PRINCIPALES = [k for k in LIGAS if k[-1].isdigit() or k == "EC"]
EXTRA = [k for k in LIGAS if k not in PRINCIPALES]


def pais(div: str) -> str:
    return TODAS[div][0]


def pais_de(div: str) -> str:
    """El nombre del país, para enseñarlo. Vacío si no se conoce la liga."""
    return PAISES.get(TODAS[div][0], "") if div in TODAS else ""


def nombre(div: str) -> str:
    return TODAS[div][1]


def nivel(div: str) -> int:
    return TODAS[div][2]
