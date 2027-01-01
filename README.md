# Pronosticador

Cada día analiza los partidos de 64 ligas de 44 países y 14 copas, calcula la probabilidad de cada apuesta y saca un ranking por categorías en una web.

## Ponerlo en marcha

En tu PC (Python 3.11 o superior):

    pip install -r requirements.txt
    python -m pronosticador hoy

Abre `web/index.html`. La primera vez baja el histórico y entrena (10-20 minutos). Después se reentrena solo una vez al día, en unos pocos minutos.

Con Docker:

    docker build -t pronosticador .
    docker run --rm -v ./datos:/app/datos -v ./web:/app/web pronosticador

Automático y gratis en GitHub: sube la carpeta a un repositorio, activa **Settings > Pages > Source: GitHub Actions** y lanza "Ranking diario" desde la pestaña Actions. Está programado para ejecutarse cada mañana y mirar varias veces cada hora si hay algo nuevo, pero GitHub se salta muchas: las que no lanza a tiempo las suple una tarea programada aparte. En el iPhone, abre la web en Safari y elige Compartir > Añadir a pantalla de inicio. En un repositorio público la web también es pública.

## Qué analiza

| Ligas | Mercados |
|---|---|
| España, Inglaterra, Italia, Alemania, Francia, Holanda, Portugal, Bélgica, Turquía, Grecia, Escocia (22 divisiones) | Resultado, doble oportunidad, goles, ambos marcan, goles por equipo, hándicap, 1ª parte, tiros a puerta, remates, córners, tarjetas |
| Noruega, Suecia, Dinamarca, Finlandia, Austria, Suiza, Polonia, Rumanía, Irlanda, Rusia, Argentina, Brasil, México, EE. UU., Japón, China | Los que dependen de los goles: la fuente no publica córners, tarjetas ni 1ª parte |
| Chequia, Croacia, Eslovaquia, Eslovenia, Ucrania, Chipre, Gales, Marruecos, Egipto, Argelia, Emiratos, Tailandia, Hong Kong, Colombia, Perú, Bolivia, Costa Rica, y más divisiones de Países Bajos, Portugal, Alemania, Italia, Bélgica, Turquía, Grecia, Argentina y Brasil | Resultado y goles, con lo que dicen las casas: no hay histórico |
| Champions, Europa League, Conference, Copa del Rey y las copas de otros siete países | Resultado y goles, con lo que dicen las casas |

La National League inglesa no tiene córners ni tiros.

## Cómo funciona

1. `datos.py` baja y limpia. Una errata se convierte en hueco, nunca en un valor inventado.
2. `ratings.py` da a cada equipo un ataque y una defensa en siete estadísticas, y los corrige tras cada partido.
3. `modelo.py` combina eso con las cuotas y estima la media de cada equipo. Junta dos modelos: árboles (30 %) y regresión de Poisson (70 %).
4. `mercados.py` pasa la media a probabilidades (Dixon-Coles para goles, binomial negativa para el resto) y las calibra.
5. `ranking.py` elige según la cuota que se busca (1,20, 1,30, 1,50, 1,75 o 2,00). Cada nivel tiene una lista del día con todos los mercados, ordenada por cuánto se sale cada opción de lo normal en su liga, y las que compensan en Bet365. "Bombazos" son cuotas de 2 a 6 que pagan al menos un 5 % más de lo que toca.
6. `registro.py` apunta antes del partido los 10 primeros por día y nivel, más las combis, los que compensan y los bombazos, y los liquida después, en `datos/registro.csv`. Si un partido no se juega en 10 días, se anula.

### Cómo aprende

Cada mañana baja los resultados nuevos, corrige la fuerza de cada equipo, vuelve a entrenar y recalibra con los pronósticos a ciegas de esta temporada. La pestaña Historial compara lo prometido con lo acertado. Si una categoría falla más de lo que explica la mala suerte (60 pronósticos o más), queda "en observación".

`backtest.py` predice cada temporada solo con las anteriores. Para repetirlo con el [histórico público](https://github.com/xgabora/Club-Football-Match-Data-2000-2025):

    python -m pronosticador backtest --historico Matches.csv

## Lo que no sabe

Lesiones, alineaciones, motivación ni goleadores. El árbitro solo se conoce en Inglaterra, Escocia, España e Italia (Serie A). De córners, tarjetas y tiros no hay ninguna fuente abierta con la cuota de Bet365. Parte de eso llega a través de las cuotas en resultado y goles, pero no en córners ni tarjetas.

Tests: `python -m pytest`

## Qué se ha probado

Una idea se queda solo si acierta más en la prueba a ciegas de 2021-2023 y también en la de 2024-2026.

| Idea | Mercados | Mejora de log-loss | Decisión |
|---|---|---|---|
| Severidad del árbitro (Inglaterra y Escocia) | Tarjetas | 1,15 % (z = 11) | Dentro |
| Media de casas en vez de una sola | Resultado | 0,025 % (z = 2,8) | Dentro |
| Combinar dos modelos distintos | 1ª parte, córners, tarjetas y tiros | 0,08-0,21 % (z de 6 a 15) | Dentro |
| Remates totales, un mercado nuevo | Remates | Predecía 11,87 por equipo y hubo 11,87; se equivoca un 23 % menos que decir siempre la media de la liga | Dentro |
| Faltas, otro mercado nuevo | Faltas | 12,43 y hubo 12,41; un 14 % menos de error que la media | Fuera: Bet365 solo las tiene por jugador |
| Empate devuelve, mercado nuevo | 1X2 | 43.156 a ciegas: en las del 75 al 80 % prometía 77,4 % y salió 78,1 % sin contar empates (de cada 100: 59 ganadas, 24 devueltas y 17 perdidas) | Dentro |
| El mejor precio entre doble oportunidad y hándicap asiático +0,5, que son la misma apuesta | Precio | 1.848 comparaciones con cuotas de Bet365: el hándicap paga más en el 72 %, igual en el 17 % y menos en el 11 %; un 1,7 % más de media. Entre «empate, apuesta no válida» y hándicap 0, más en el 60 % (+0,9 %) | Dentro |
| Apostar al hándicap asiático cuando el 1X2 dice que está mal pagado | Precio | Según el precio final valían un +1,5 %, pero 7.282 apuestas desde 2019 cobraron un -2,1 % (±2,0), como cualquier otra | Fuera |
| Las de mucho acierto (75-95 %) que Bet365 pague de más | Precio | En 304 de doble oportunidad y 163 de empate devuelve, casi ninguna: pierden entre un 1 y un 4 % aun con el mejor precio | No las hay: se enseñan, no se eligen |
| Árbitro en España e Italia (`arbitros.py`) | Tarjetas | España 0,5 y 1,0 %; Italia 0,0 y 1,6 % (z = 1,9 / 4,0 / 0,1 / 6,7) | Dentro |
| Árbitro en Alemania y Francia | Tarjetas | Ninguna | Fuera |
| Goles esperados (xG), posesión, centros, tiros bloqueados y fueras de juego de 22.000 partidos | Todos | Ninguna | Fuera |
| Partido europeo entre semana, antes o después | Todos | Ninguna | Fuera |
| Bajas y alineaciones de 25.000 partidos (las cinco grandes ligas), aun sabiendo el once exacto | Todos | Entre 0,0 y 0,3 %; acertar quién gana pasa del 67,3 al 67,5 % | Fuera, por ahora |
| Enfrentamientos directos | Todos | Ninguna que se note | Fuera |
| Cuotas de una veintena de casas en más mercados ([open-matchday](https://github.com/oladeeayo/open-matchday), `casas.py`) | Precio, no pronóstico | Ver abajo | Dentro, para juzgar el precio |
| Corregir por liga con lo reciente | Todos | Empeora casi todos | Fuera |
| Línea del hándicap asiático | Todos | Ninguna | Fuera |
| Árboles más grandes | 1ª parte, córners, tarjetas y tiros | Ninguna | Fuera |

### Combis de un partido (`combis.py`)

Varias apuestas del mismo partido en una («Crear apuesta»), de cualquier mercado. No se pueden multiplicar sin más, porque unas cosas empujan a otras (ganar y tirar a puerta) y otras se estorban (ganar y sacar córners).

- **Resultado y goles** salen del marcador: la tabla de marcadores del partido se retoca hasta que suma nuestras probabilidades finales en todos esos mercados.
- **Lo demás** va de dos en dos con `parejas.json`: cuánto empuja cada tipo de apuesta a cada otro, si es del mismo equipo, del rival o de los dos. Son 162 números medidos con 2016-2021.
- **Comprobado con 2022-2026, sin haberlo visto.** Combinaciones al azar de cualquier mercado:

| Partes | Casos | Prometía | Salió | Multiplicando sin más |
|---|---|---|---|---|
| 2 | 1.421.474 | 55,2 % | 55,2 % | 54,5 % |
| 3 | 770.583 | 42,4 % | 42,5 % | 40,9 % |
| 4 | 292.313 | 33,4 % | 33,3 % | 31,2 % |
| 5 | 133.096 | 26,3 % | 25,9 % | 23,7 % |

- **Cuál se elige.** Para cada partido se prueban todas y se queda la que tiene todas sus partes más probables de lo normal en su liga: manda la que menos se sale, así ninguna va de relleno. Hay cuatro cuotas buscadas: 1,60 (dos partes, para que la mínima quede entre 1,50 y 1,70), 2 (dos partes), 3 (dos o tres) y 5 (tres o cuatro). Se descartan las partes que Bet365 paga más de un 7 % por debajo de lo que valen, cuando se conoce su cuota.
- **Prudencia.** Al quedarse con las que mejor pintan, salían un 2 % menos de lo prometido en las ligas principales, así que a toda combinación se le quita ese 2 %.
- **Prueba a ciegas** de la mejor de cada partido (19.680): de 1,50 a 1,70 prometían un 61,9 % y salió un 63,0 %; a cuota 2, un 52,0 % y salió un 52,7 %; a cuota 3, 34,3 y 34,4 %; a cuota 5, 21,9 y 22,0 %. Las elegidas (`mia`=3) son 3 al día de 1,50 a 1,70 y 2 a cuota 2, de tipos y partidos distintos: 2.988 de las primeras prometían un 62,2 % y salió un 63,3 %; 2.089 a cuota 2, 53,4 y 54,0 %. Si ese día hay pocos partidos se repite tipo, y si aun así faltan, partido.
- **Otras ligas europeas.** Fuera de las 13 con datos de tiros, córners y tarjetas solo se combinan resultado y goles. A ciegas (2022-26): 7.906 de 1,50 a 1,70 prometían un 62,5 % y salió un 63,3 % (±1,1); 11.713 a cuota 2, 52,5 y 53,0 % (±0,9). Las ligas de fuera de Europa no entran en las elegidas.
- **Lo que no se sabe.** Nadie publica lo que paga Bet365 en estas apuestas, así que solo se da la cuota mínima y no cuentan para el saldo. En una comparación de casas británicas de enero de 2024 (SBC News), el margen medio iba del 20 al 35 % según la casa, con Bet365 entre las más bajas, y crece con cada parte que se añade. La mínima no cuenta el pago anticipado, que aquí también se aplica a la parte de la victoria.
- **En el móvil.** La ficha de cada partido y el boleto hacen las mismas cuentas en JavaScript para las que monte uno mismo (2.288 combinaciones comparadas con Python: iguales). «Mis apuestas» guarda en el propio móvil la cuota que pagó Bet365, resuelve cada una con `jugados` (los resultados de los últimos 14 días que lleva la página) y dice cuánto se queda la casa de media en tus combis.

### Las cuotas de open-matchday (`casas.py`)

[open-matchday](https://github.com/oladeeayo/open-matchday) publica cada día las cuotas de Bet365 y otras 19 casas. Es gratis para uso personal citando el origen. Se comprobó con sus copias diarias del 19 de noviembre al 24 de diciembre de 2026:

- La hora coincide en los 816 partidos comparados, y la cuota de Bet365 es la misma o difiere menos de un 5 % en el 90 % (mirada uno o dos días antes, frente a la de football-data).
- **Fuera del pago anticipado, Bet365 no paga de más.** Por cada euro, en 815 partidos: doble oportunidad -5,7 %, más o menos goles -6,0 %, ambos marcan -7,4 %, 1ª parte -8 %. Cuando solo nuestro modelo veía valor (162 apuestas), pagaron un -17 % (±13). Por eso «compensa» exige que lo digan también las demás casas.
- **Sirve para encontrar ventaja en los días que football-data no trae.** Quitando un punto a cada equipo por prudencia, las que pasaban del 4 % valían un +7,5 % (±4) según el precio final; con football-data, un +8,4 % (±3). Son solo 20 apuestas, y el punto se eligió con esos mismos partidos.
- Trae los minutos de los goles, así que se sabe si un equipo fue 2 arriba en la 2ª parte. Le faltan goles en 4 de cada 10 partidos de las ligas grandes: en esos solo cuenta el descanso.

Lo mantiene una persona y puede desaparecer. Si falla, la app sigue sin ello.

### Ligas sin histórico (`OTRAS`, en `copas.py`)

Son 26 ligas que trae open-matchday y football-data no. Como en las copas, no opina el modelo: la probabilidad es la de 5 casas o más, sin su margen. Salen cuando la fuente tiene sus cuotas, que no es todos los días, y en algunas no se sabe lo que paga Bet365. No entran en las elegidas por cuota ni en las combis del día.

- **Prueba** (649 partidos de ligas sin contar las inglesas, del 20 de noviembre al 31 de diciembre de 2026, con la última cuota antes de cada uno; incluye alguna liga más de las que se usan). Ganar: entre el 60 y el 70 % decía 64,6 y salió 66,3 (98 casos); entre el 70 y el 80 %, 73,9 y 77,8 (54). Más de 2,5 goles, del 60 al 70 %: 64,4 y 65,4 (208). «Ambos marcan» promete de más: del 50 al 60 % decía 54,6 y salió 51,1 (450).
- Arabia Saudí y Australia no están porque la fuente no trae sus cuotas.

### Copas y competiciones europeas (`copas.py`)

Los martes, miércoles y jueves muchas veces no hay liga. Con las cuotas de open-matchday entran Champions, Europa League, Conference, Copa del Rey y las copas de Inglaterra, Italia, Alemania, Francia, Países Bajos, Portugal y Escocia.

- **Quién pronostica.** Las casas, no el modelo: los dos equipos no comparten liga y no hay con qué compararlos. Se usa lo que valen según 5 casas o más, sin su margen, y la misma calibración. Solo hay resultado y goles.
- **Prueba.** Es corta, porque de antes de noviembre no hay cuotas: 171 partidos del 1 al 20 de diciembre de 2026, con la última cuota antes de cada uno. Ganar: decía un 38,6 % y salió un 38,5 %. Combinaciones de 1,50 a 1,70: 63,2 y 61,3 % (106, ±9). A cuota 2: 52,9 y 46,5 % (142, ±8).
- **A 90 minutos.** El marcador de la fuente incluye la prórroga. Se rehace con el minuto de cada gol; si no se puede saber, la apuesta se anula. No tienen prórroga la fase de liga europea ni, hasta las últimas rondas, las copas de Italia, Francia y la de la Liga inglesa.
- **Pago anticipado.** La página de la oferta incluye las tres europeas y la Copa del Rey (`COPAS_OFERTA`).
- **Nombres.** Solo se toma por equipo nuestro el que se llama exactamente igual que en su liga; el resto sale con el nombre de la competición.

### Qué habría pasado en Bet365 (2021 a diciembre de 2026, resultado y 2,5 goles)

| Cuota | Apostando a todo | Solo las que compensan |
|---|---|---|
| 1,15-1,25 | -2,0 % (±2,9) | -1,9 % (±5,2) |
| 1,25-1,45 | -1,2 % (±1,5) | +0,1 % (±3,6) |
| 1,45-1,80 | -3,5 % (±0,9) | +4,0 % (±5,6) |
| 1,80-2,30 | -5,7 % (±0,8) | -2,4 % (±6,3) |

### Lista «Ventaja»: lo que Bet365 regala

- **Pago anticipado.** Bet365 paga la apuesta al ganador cuando tu equipo se pone 2 goles arriba, aunque luego no gane, y no baja la cuota por ello. `oferta.py` calcula cuánto vale en cada partido.
- **Combinadas aumentadas.** Añade un 2,5 % a la ganancia de una doble al resultado final (5 % a una triple...). No se suma si una de las dos se cobró por el pago anticipado.

Lo que vale cada equipo lo dicen dos referencias, la media de casas y el mercado de intercambio (Pinnacle antes de 2024), y se usa la menos optimista.
Solo cuentan las 7 ligas con la oferta y con datos. **Sueltas:** cuota hasta 4 y al menos un 1 % a favor. **Dobles:** dos victorias del mismo día, cuota hasta 2,60 cada una, que al menos no pierdan.

| Periodo | Sueltas | Dobles |
|---|---|---|
| 2012-2019 | 6.876: +3,8 % (±3,1) | 2.880: +6,4 % (±6,4) |
| 2019-2024 | 3.608: -0,2 % (±4,4) | 1.240: +2,8 % (±9,4) |
| 2024-2026 | 1.385: +3,6 % (±7,0) | 570: +9,8 % (±13,7) |
| Todo, según lo que pagaron | 11.869: +2,5 % (±2,4) | 4.690: **+5,9 % (±5,0)** |
| Todo, según el precio final del mercado | +3,3 % (±0,2) | **+6,0 % (±0,3)** |
| Las mismas sin oferta ni aumento | -3,5 % | -3,8 % |

- **Medir contra el precio final** (Pinnacle o intercambio al cierre) quita casi todo el azar. Por periodos, las dobles valían un +6,5 %, un +5,5 % y un +5,0 %. Supone que ese precio es justo y que el pago anticipado está bien calculado.
- **Hay que apostar pronto.** Las mismas apuestas con la cuota de cierre de Bet365 valen un +0,1 % sueltas y un +1,9 % en dobles. Por eso el workflow mira cada hora si hay cuotas nuevas y la página dice de cuándo son.
- **Las fuertes** (ventaja calculada del 5 % o más) valen un +8,3 %. Ponerles el doble sube el conjunto del 6,0 al 6,7 %.
- El pago anticipado se calcula, y se corrige un 10 % al alza (`CORRECCION`): ir 2 arriba al descanso y no ganar pasó 1.406 veces en 111.000 partidos y el cálculo daba 1.230.
- **Comprobado con goles reales.** Con el minuto de cada gol de 27.062 partidos de estas ligas (11footy), ir 2 arriba y no ganar pasó 964 veces; con la corrección se contaba con 941. Pagadas con esos goles, 2.556 dobles dejaron un +6,9 % (±6,8) y 7.599 sueltas un +2,3 % (±3,1).
- La regla se eligió entre varias, y eso siempre infla un poco el resultado. La mitad de los meses acaban en pérdidas.
- La oferta está publicada hasta `HASTA` (`oferta.py`). Hay que cambiar la fecha cuando la renueven.
- En el historial, un pago anticipado solo consta si ya iba 2 arriba al descanso; si fue en la 2ª parte cuenta como fallo.

Probado y descartado: un modelo que anticipa el precio final a partir de todas las cuotas (0,1-0,3 puntos más, y nada desde 2024), triples y más (rinden parecido por apuesta usada y las rachas son mucho más largas), exigir que el modelo esté de acuerdo (no mejora),
cuotas de Bet365, Bwin o William Hill por encima del mercado sin contar la oferta (una al mes) y apuestas cubiertas entre casas (0,1 al mes).

### Elegidas: las que haría cada día

Van en grupos, cada uno con su cuenta. Se marcan en el registro (`mia`) al salir las cuotas. «Del día» enseña arriba la lista de lo que hay que apostar (hasta tres victorias sueltas), con una casilla para escribir lo que paga Bet365 en ese momento, cuánto poner (el 0,5 % del bote) y un botón para apuntarla. Debajo, una combinación corta (de 1,50 a 1,70) por partido: 16 a la vista, primero las ligas grandes, y el resto plegado. Su cuota en Bet365 no se conoce, así que cada una lleva su mínima (con un 2 % a favor) y su casilla. La mínima de cualquier victoria deja un 2 % a favor (`oferta.MARGEN`).

| Grupo | Regla | Prueba |
|---|---|---|
| Victorias del día (`oferta.PROBABLE`, `mia`=2) | Hasta 3, cuota de 1,45 a 2,40, con la probabilidad del precio corregida por los remates y un 2 % o más a favor. | A la cuota publicada (2015-26): 2.720, se cobra el 52,7 %, +3,7 % (±3,8), +2,1 % según el precio final, 9 de 12 temporadas. A la cuota final de Bet365 en España (2019-26): 1.337, se cobra el 53,7 %, +3,7 % (±5,3), +1,4 % según el precio final, 4 de 8 temporadas |
| De cuota alta (`oferta.DIA`, `mia`=1) | Hasta 2 dobles (desde un 5 %) y 3 sueltas de más de 2,40 (desde un 4 %) | Antes de contar los remates y a la cuota publicada: 3.451, se cobra el 30 %, +6,8 % (±0,3), peor racha 18 fallos |

**La cuota de España.** football-data y open-matchday traen la cuota inglesa de Bet365 (573 partidos de noviembre y diciembre de 2026: mismo margen en las dos, liga por liga). La de España, que publica telefootball.net y coincide con la que ve el usuario, es igual en la Premier; en la Championship paga alrededor de un 2,2 % menos al favorito (`oferta.AQUI`). Las mismas 1.577 apuestas cobradas a esa cuota bajan de un +1,3 a un +0,8 % según el precio final; eligiéndolas ya con ella quedan 1.337 y un +1,4 %.

**Sin ventaja no hay apuesta.** Entre agosto y mayo, en el 42 % de los días con partidos de la oferta alguna victoria pagaba un 2 % o más a la cuota final de Bet365 en España (2019-26); a la cuota publicada, en el 48 % (2015-26). Los demás días se rellenaba con las que más cerca se quedaban: 2.141, un -1,0 % según el precio final aunque cobraron un +5,6 % (±4,1); a la cuota publicada, 2.986, -0,7 % y -0,2 % (±3,5). No dan ventaja y se han quitado.

**Si la cuota sube después de elegirla**, el mercado se fía menos: baja el porcentaje y sube la mínima en la misma proporción (`registro._sube`). Si baja de la mínima, sale de la lista. Cuando las cuotas son de las últimas 12 horas, su sitio lo ocupa otra que sí pague un 2 % o más.

**Cuánto poner.** Un cuarto de Kelly con las ventajas calculadas pediría de un 1 a un 3 % del bote; con la comprobada (+1,3 % a cuota 1,97), un 0,3 %. La página pone un 0,5 % fijo.

**Sueltas y no juntas.** Con las victorias del día a la cuota final de Bet365 (2019-26), 1 unidad a cada una:

| Qué se apuesta | Puesto al mes | Ganado al mes | Según el precio final | Temporadas ganando |
|---|---|---|---|---|
| Solo sueltas | 17,8 | +0,28 | +0,23 | 5 de 8 |
| Sueltas y la mejor pareja de ellas (cuota 2 a 3,35) | 19,9 | +0,22 | +0,32 | 5 de 8 |
| Sueltas y una doble con las que sobran | 22,9 | +0,03 | +0,33 | 4 de 8 |

La doble falla 6 o 7 de cada 10 y no cambia lo que queda al mes, así que ya no se propone. Los remates tampoco mejoran los pronósticos de goles, ambos marcan ni goles por equipo (32.923 partidos a ciegas, como mucho un 0,04 %): ahí el modelo ya los lleva dentro.

**Jugadores** (`jugadores.py`). Remates, tiros a puerta, goles, asistencias y faltas de los titulares probables de 13 ligas, con los datos de cada partido de open-matchday. Ritmo por 90 minutos encogido hacia el de su puesto, corregido por el rival, el equipo, el campo, los minutos y lo que hacen él y su equipo de cara a gol. Entrenado hasta el 15 de noviembre y probado con 15.550 titulares hasta el 23 de diciembre:

| Decía | Salió | Casos |
|---|---|---|
| 50-60 % (55,1) | 55,1 % | 15.949 |
| 60-70 % (64,8) | 66,6 % | 14.027 |
| 70-80 % (74,4) | 75,4 % | 8.382 |

Las dos de cada partido que van a la portada: 1.246, decía 62,3 % y salió 66,1 % (±2,6). Mirar solo la racha es peor (tirar a puerta: error 0,585 frente a 0,525): quien lo hizo en 9 o 10 de sus 10 últimos lo repite el 76 % de las veces. Con las grandes estrellas se queda corto: al 1 % que más remata le daba un 79 % de hacer 2 o más y salió el 87 % (156 casos), porque solo conoce esta temporada. Valen solo si el jugador es titular. Se apuntan y se liquidan en `datos/jugadores.csv`.

**Lo que paga de verdad «Crear apuesta»** (Bet365 España, 26-12-2026, visto por el usuario). Las cuatro por debajo de la mínima; a la larga se pierden unos 9 € de cada 100. Por eso las combinadas van plegadas en la portada.

| Combinada | Pagaba | Mínima | Vale |
|---|---|---|---|
| City o empate + City más de 3,5 tiros a puerta | 1,50 | 1,66 | -8 % |
| West Ham o empate + West Ham más de 3,5 tiros a puerta | 1,44 | 1,55 | -5 % |
| Everton o empate + menos de 3,5 goles | 1,55 | 1,74 | -9 % |
| Brentford o empate + Brentford más de 11,5 remates | 1,44 | 1,72 | -15 % |

Haaland, 2 o más remates: 1,083.

**Victorias a vigilar** (`oferta.cerca`). Hasta 8 al día de las ligas de la oferta, a cuota de 1,30 a 2,50, que hoy no llegan a la mínima pero pierden como mucho un 5 %. No son apuestas elegidas ni cuentan en el balance: se enseñan con su mínima por si la cuota sube.

**Durante el día.** Las estadísticas se publican una vez al día, así que los porcentajes apenas cambian. Lo que cambia son las cuotas, las bajas y las alineaciones: una tarea programada las busca a las 9:10 y, si hay 8 partidos o más en las ligas grandes, también a las 12:10, 15:10, 18:10 y 20:10. Lee `datos/hoy.json` (qué partidos quedan y cuántos había) y escribe `datos/noticias.json`, que lanza la actualización. Con la alineación anunciada (`t`), los jugadores que no son titulares dejan de salir.

**El análisis partido a partido** (`lectura.py`). Desde el 29-12-2026 es lo primero que se ve en Elegidas. La tarea programada analiza cada partido (cómo llegan, bajas, once, cómo se va a jugar, qué se juegan) y escribe en `noticias.json`, campo `p`, qué apuesta encaja, con lo que tiene a favor y en contra y un veredicto: `clara`, `buena`, `dudosa` o `fuera`. Para no partir de cero, `hoy.json` lleva en `destacan` lo que más se sale de lo normal de todos los partidos y mercados del día (`lectura.criba`) y en `datos` lo que la app sabe de cada partido. Es una lectura, no un cálculo, y no se ha podido probar a ciegas: por eso lleva su propia cuenta (solo `clara` y `buena`, y solo si se escribió antes de empezar). Elegir por lo que paga Bet365 sigue en la pestaña «Por cuota», con la suya.

**El once de hoy** (`jugadores.parecido`, `puntos_del_once`). Con la alineación anunciada se mira cuánto se parece a la de los 10 últimos partidos y se corrige la probabilidad de las victorias elegidas y a vigilar. Medido en 14.591 partidos de las cinco grandes ligas (2018-2026, siempre con lo anterior): mejora pequeña pero clara (z = 3,1). En la mitad de los partidos cambia menos de 1 punto; en los onces más raros, unos 3.

| Cambio | Antes | Después | Salió |
|---|---|---|---|
| -2,9 | 40,3 % | 37,4 % | 36,5 % |
| -1,6 | 39,7 % | 38,1 % | 36,5 % |
| +1,8 | 45,9 % | 47,8 % | 47,5 % |
| +3,3 | 49,7 % | 53,0 % | 50,7 % |

**Fallos de Bet365.** Buscar cuotas suyas por encima de lo que piensan las demás casas no da dinero en resultado y 2,5 goles: pagó un 3 % o más de la cuenta en 360 de 748.923 cuotas (2012-26), que valían un +0,5 % (±1,6) según el precio final y cobraron un -5,3 % (±15). En el hándicap asiático hay indicios con cuotas de más de un día antes (+4,4 % ±5,6, solo 15 partidos): falta muestra.

También se probó una lista de las que más aciertan (75-82 %): 8.221 prometían un 78,6 % y salió un 78,1 %, pero Bet365 se queda un 2 % en ellas, así que a la larga pierden. La racha de los últimos 10 partidos no añade nada al modelo, que ya la lleva dentro.

El precio con el que se juzga una victoria es el más bajo de los dos que se conocen (football-data y open-matchday, que son de días distintos).

 Ir siempre al favorito de 1,30 a 1,50 valía un -1,2 % (±0,2) contando la oferta y un -3,1 % sin ella. En Segunda y Championship el pago anticipado está calculado, porque no hay goles minuto a minuto.

### Los factores: qué gana al precio y qué no (`factores.py`)

17 cosas de cada equipo antes de cada partido, en 350.388 apuestas a ganador de 22 divisiones (marzo de 2012 a diciembre de 2026). La pregunta no es si ayudan a acertar, sino si añaden algo **con la cuota de las casas ya puesta**. Lo que cambia la probabilidad al subir una desviación típica, y su z:

| Factor (local menos visitante, 10 últimos) | Efecto | z | 2012-18 | 2019-26 |
|---|---|---|---|---|
| Remates a favor menos en contra | +0,89 % | +7,6 | +3,6 | +6,9 |
| Tiros a puerta a favor menos en contra | +0,71 % | +6,1 | +3,1 | +5,4 |
| Suerte: goles que no explican los tiros | -0,64 % | -5,8 | -3,9 | -4,2 |
| Partidos sin ganar | +0,33 % | +4,2 | +4,3 | +1,6 |
| Goles a favor | -0,32 % | -4,0 | -3,8 | -1,9 |
| Forma (10 y 5 partidos) | -0,31 y -0,29 % | -3,8 y -3,7 | -4,0 | -1,5 |
| Tabla y diferencia de goles de la temporada | -0,28 y -0,21 % | -3,1 y -2,3 | -3,6 | -0,8 |
| Campo, goles en contra, enfrentamientos, descanso, calidad de los rivales, partidos sin perder | de -0,14 a +0,10 % | menos de 2 | | |

La forma y la tabla salen con el signo al revés: la gente las paga de más. Contra el **precio final** los remates siguen valiendo (z = 4,1), los tiros a puerta también (3,2) y la suerte más (-4,5). Se usan solo esos tres, con pesos entrenados siempre con el pasado: el 1X2 mejora un 0,034 % (z = 3,6), más que la media de casas. El modelo propio de la app no mejoraba al precio en el 1X2 (z = -0,4). Con ventanas más largas o ajustando por rival no sale mejor.

**En dinero** (ligas de la oferta, cuota 1,45-2,40, con el pago anticipado y a la cuota final de Bet365, 2019-26): el quinto con los remates más en contra pierde un 5,5 % (±3,6) y el que más a favor gana un 3,1 % (±3,5). La regla de hasta 3 al día con un 2 % de valor o más: 1.577 apuestas, 18 al mes, +1,6 % (±4,9), y +1,3 % según el precio final del mercado. Es una ventaja pequeña y todavía dentro del margen de error.

### El análisis de cada partido (`analisis.py`)

Cada elegida lleva lo que tiene a favor y en contra: tabla, cómo van en casa y fuera, rachas, enfrentamientos, descanso, cuántas veces cumplieron la marca en los últimos 10 partidos y las bajas. En la ficha está entero.

- **Bajas: `datos/noticias.json`.** Las escribe cada mañana una tarea de Claude, que lee las previas de los partidos de las elegidas. Formato: `{"2026-12-26": {"Fulham - Brighton": {"h": hora en que se leyó, "l": [bajas del local], "v": [bajas del visitante], "n": resumen, "c": {"1X2:2": [cuota de Bet365 vista, hora]}, "q": {"1X2:2": 1, 0 o -1}, "u": [enlaces]}}}`. Con `q` en -1 la apuesta sale de la lista y deja de contar; solo vale si se escribe antes de que empiece el partido.
- **Además de las bajas**, la tarea apunta el árbitro (`a`), que sí entra en el pronóstico de tarjetas, y lo que ayuda o perjudica a cada apuesta (`f`): rotaciones, entrenador nuevo, lo que se juegan y el tiempo. Las copas de entre semana salen solas del calendario (`copas.agenda`).
- **A la probabilidad solo van los remates y la suerte.** 28.799 victorias a cuota 1,45-2,40 de las ligas de la oferta (2012-26): con la forma, el campo, la tabla y los enfrentamientos a favor se gana el 53,7 % y con ellos en contra el 47,0 %, pero a cuota de Bet365 se pierde un 4,7 % y un 1,6 %. El precio ya lo lleva dentro, y de más. Entre combinaciones igual de probables sí van delante las que tienen más a favor.

### Las cuotas buenas bajan (`registro.mirar`)

Con las cuotas guardadas a diario del 19 de noviembre al 24 de diciembre de 2026: de 34 victorias que se habrían elegido (1 % o más a favor), 19 bajaron un 5 % o más y solo 8 seguían pagando la mínima unas 5 horas antes del partido. A la cuota que quedaba valían un -1,7 %. Por eso:

- La página enseña la **cuota mínima**, no la guardada, y pide la que se ve en Bet365 para decir si compensa. Se queda en el móvil.
- Una elegida **solo cuenta** en el medidor si se sabe, en las 24 horas de antes, que seguía pagando la mínima, y cuenta a ese precio (`vista`, `vista_h`). Las que bajan salen de la lista y entra otra.

### ¿Es fiable la ventaja? El medidor del historial

Al liquidar cada apuesta con ventaja se guarda `cierre`: la probabilidad de cobrarla según el último precio del mercado de intercambio (o Pinnacle, o la media). Cuota por `cierre` menos 1 es lo que valía de verdad.
Con 60 sueltas el margen es de unos ±2 puntos frente a los ±33 del saldo, así que en un mes dice lo que el saldo tardaría años. La página lo da por confirmado solo si, con 30 o más, el peor caso sigue por encima de cero.

### De dónde sale el árbitro

En Inglaterra y Escocia lo trae football-data. En España, `arbitros.py` lee las designaciones que la RFEF publica el día anterior; en Italia, las de la Lega Serie A. Se guardan en `datos/arbitros.csv` y el workflow mira cada hora si la RFEF ha publicado alguna.
Las temporadas anteriores vienen de [11footy](https://github.com/fm-devlab/11footy-dataset) (CC BY-NC 4.0). La web de la Bundesliga prohíbe leerla con programas, así que no se usa.

### Partidos sin cuotas todavía

football-data.co.uk solo publica partidos con cuotas, los martes y los viernes. Hasta entonces, `calendario.py` saca los de los próximos 6 días de openfootball y los predice un segundo modelo entrenado sin cuotas.
En 2025-26, sin haberla visto, acertó un 79,8 / 73,2 / 62,8 / 45,4 % a cuota 1,20 / 1,30 / 1,50 / 2,00 (con cuotas: 81,3 / 72,2 / 62,0 / 47,4 %). Son provisionales y no entran en el historial.

El hándicap asiático de Bet365 también se probó: elegir las que compensan no mejora nada.
