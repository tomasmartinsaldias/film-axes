# Variantes de la consulta del canal de trama

Celdas: hits@10 / MRR (primeros 50), promedio sobre consultas. Placebo = misma medida usando la variante de otra consulta (piso). **Las 13 consultas ya se usaron para ajustar pesos: no son ciegas** (la columna `blind` solo marca contaminacion por pruebas manuales). Con n=13 las diferencias chicas no significan nada.

## (i) Canal de trama solo (coseno contra `ix.P`)

| grupo | n | A_hyde | B_literal | C_literal+hyde | D_literal+motivos | E_multihyde |
|---|---|---|---|---|---|---|
| todas (search + filter_check) | 13 | 1.38 / 0.27 | 0.69 / 0.22 | 1.08 / 0.21 | 0.85 / 0.15 | 1.15 / 0.18 |
| ciegas | 10 | 1.70 / 0.34 | 0.80 / 0.25 | 1.30 / 0.23 | 1.00 / 0.18 | 1.40 / 0.19 |
| no ciegas | 3 | 0.33 / 0.05 | 0.33 / 0.11 | 0.33 / 0.17 | 0.33 / 0.08 | 0.33 / 0.11 |
| tipo literal | 3 | 1.33 / 0.12 | 0.33 / 0.13 | 1.00 / 0.28 | 0.33 / 0.11 | 0.67 / 0.19 |
| tipo tematica | 6 | 0.33 / 0.08 | 0.17 / 0.17 | 0.00 / 0.03 | 0.17 / 0.06 | 0.17 / 0.03 |
| tipo filter_theme | 4 | 3.00 / 0.67 | 1.75 / 0.36 | 2.75 / 0.44 | 2.25 / 0.34 | 3.00 / 0.37 |
| placebo (todas) | | 0.74 / 0.12 | 0.71 / 0.09 | 0.69 / 0.11 | 0.67 / 0.10 | 0.79 / 0.10 |

Por consulta:

| consulta | tipo | A_hyde | B_literal | C_literal+hyde | D_literal+motivos | E_multihyde |
|---|---|---|---|---|---|---|
| q01_dobles_ilusion_obsesion | thematic | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 |
| q02_duelo_silencioso | thematic | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 |
| q03_paranoia_institucional | thematic | 0 / 0.03 | 0 / 0.00 | 0 / 0.02 | 0 / 0.00 | 0 / 0.00 |
| q04_ia_y_amor | thematic | 1 / 0.14 | 0 / 0.03 | 0 / 0.07 | 0 / 0.00 | 0 / 0.04 |
| q05_realidad_simulada | thematic | 1 / 0.33 | 1 / 1.00 | 0 / 0.09 | 1 / 0.33 | 1 / 0.17 |
| q06_atraco_tren | literal | 1 / 0.14 | 1 / 0.33 | 1 / 0.50 | 1 / 0.25 | 1 / 0.33 |
| q07_hombre_ama_ia | literal | 3 / 0.17 | 0 / 0.07 | 2 / 0.33 | 0 / 0.07 | 0 / 0.04 |
| q08_bucle_temporal | literal | 0 / 0.05 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 1 / 0.20 |
| q09_nic_cage_identidad | filter_theme | 1 / 0.17 | 0 / 0.09 | 0 / 0.06 | 0 / 0.03 | 1 / 0.33 |
| q10_star_wars_rebelion | filter_theme | 4 / 0.50 | 4 / 1.00 | 4 / 1.00 | 4 / 1.00 | 4 / 0.33 |
| q11_marvel_cosmica_humor | filter_theme | 3 / 1.00 | 0 / 0.08 | 2 / 0.50 | 1 / 0.12 | 1 / 0.50 |
| q12_lynch_onirico | filter_theme | 4 / 1.00 | 3 / 0.25 | 5 / 0.20 | 4 / 0.20 | 6 / 0.33 |
| q13_como_enemy | thematic | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 |

## (ii) Busqueda combinada (call del yaml, solo cambia la trama)

| grupo | n | A_hyde | B_literal | C_literal+hyde | D_literal+motivos | E_multihyde | sin_trama |
|---|---|---|---|---|---|---|---|
| todas (search + filter_check) | 13 | 2.77 / 0.67 | 2.69 / 0.55 | 2.85 / 0.78 | 3.08 / 0.73 | 2.62 / 0.72 | 3.08 / 0.74 |
| ciegas | 10 | 2.90 / 0.72 | 2.70 / 0.51 | 2.90 / 0.79 | 3.00 / 0.73 | 2.80 / 0.72 | 3.40 / 0.75 |
| no ciegas | 3 | 2.33 / 0.47 | 2.67 / 0.71 | 2.67 / 0.72 | 3.33 / 0.72 | 2.00 / 0.70 | 2.00 / 0.72 |
| tipo literal | 3 | 1.00 / 0.43 | 1.00 / 0.37 | 1.67 / 0.69 | 1.33 / 0.44 | 1.67 / 0.67 | 0.67 / 0.33 |
| tipo tematica | 6 | 2.83 / 0.64 | 2.50 / 0.54 | 2.67 / 0.78 | 3.00 / 0.78 | 2.17 / 0.68 | 3.33 / 0.78 |
| tipo filter_theme | 4 | 4.00 / 0.88 | 4.25 / 0.71 | 4.00 / 0.83 | 4.50 / 0.88 | 4.00 / 0.80 | 4.50 / 1.00 |
| placebo (todas) | | 2.08 / 0.43 | 2.38 / 0.44 | 2.08 / 0.43 | 2.17 / 0.46 | 2.06 / 0.45 | - |

Por consulta:

| consulta | tipo | A_hyde | B_literal | C_literal+hyde | D_literal+motivos | E_multihyde | sin_trama |
|---|---|---|---|---|---|---|---|
| q01_dobles_ilusion_obsesion | thematic | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 5 / 1.00 | 2 / 1.00 | 2 / 1.00 |
| q02_duelo_silencioso | thematic | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 |
| q03_paranoia_institucional | thematic | 4 / 0.50 | 3 / 0.50 | 3 / 1.00 | 3 / 1.00 | 3 / 0.50 | 4 / 1.00 |
| q04_ia_y_amor | thematic | 3 / 1.00 | 3 / 0.50 | 3 / 1.00 | 3 / 1.00 | 2 / 1.00 | 2 / 0.50 |
| q05_realidad_simulada | thematic | 2 / 0.20 | 1 / 0.12 | 2 / 0.50 | 2 / 0.50 | 2 / 0.50 | 7 / 1.00 |
| q06_atraco_tren | literal | 2 / 0.25 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 2 / 1.00 |
| q07_hombre_ama_ia | literal | 1 / 1.00 | 0 / 0.05 | 2 / 1.00 | 1 / 0.25 | 1 / 0.50 | 0 / 0.00 |
| q08_bucle_temporal | literal | 0 / 0.04 | 0 / 0.05 | 0 / 0.08 | 0 / 0.08 | 1 / 0.50 | 0 / 0.00 |
| q09_nic_cage_identidad | filter_theme | 2 / 0.50 | 3 / 1.00 | 2 / 0.33 | 4 / 1.00 | 2 / 0.20 | 4 / 1.00 |
| q10_star_wars_rebelion | filter_theme | 4 / 1.00 | 4 / 1.00 | 4 / 1.00 | 4 / 1.00 | 4 / 1.00 | 4 / 1.00 |
| q11_marvel_cosmica_humor | filter_theme | 3 / 1.00 | 3 / 0.50 | 3 / 1.00 | 3 / 0.50 | 3 / 1.00 | 3 / 1.00 |
| q12_lynch_onirico | filter_theme | 7 / 1.00 | 7 / 0.33 | 7 / 1.00 | 7 / 1.00 | 7 / 1.00 | 7 / 1.00 |
| q13_como_enemy | thematic | 2 / 0.17 | 2 / 0.14 | 2 / 0.17 | 2 / 0.17 | 1 / 0.10 | 2 / 0.17 |

## Ejemplos de textos generados

**q01_dobles_ilusion_obsesion**

- literal: movies about doubles, chasing the illusory, fiction and reality
- hyde: A struggling actor begins to notice a mysterious doppelgänger lurking at the edges of his productions, slowly usurping his career and personal life. As he desperately chases after this phantom, the boundaries between the stage plays he performs in and his actual existence begin to blur. Ultimately, he must confront whether his pursuer is a physical threat or a manifestation of his own fractured psyche.
- motivos: doppelgängers, identity loss, illusion versus reality, obsession, existential dread, hallucination, metatheatre, fragmentation of self
- lectura 1: An actor becomes obsessed with an exact physical copy of himself who has stolen his life, leading to a surreal descent into identity theft and madness.
- lectura 2: A filmmaker loses his grip on sanity while trying to capture a metaphysical concept on film, blurring the line between his art and his waking life.
- lectura 3: A lonely detective investigates a series of bizarre crimes that mirror his own forgotten past, chasing a suspect who may only exist in his imagination.

**q02_duelo_silencioso**

- literal: a movie about a quiet, contained duel, without drama
- hyde: Set in a remote countryside estate, two aging chess masters spend an entire weekend in complete silence, communicating only through their strategic moves and subtle glances. Their decades-long rivalry simmers beneath a veneer of polite hospitality, resulting in a tense battle of wits that never explodes into verbal conflict. The film captures the heavy weight of unspoken words and the profound intensity of quiet psychological warfare.
- motivos: quiet rivalry, emotional containment, subtle tension, unspoken conflict, internalized struggle, minimalist narrative, psychological chess
- lectura 1: Two neighbors engage in a passive-aggressive war of attrition over property lines, never raising their voices but constantly undermining each other.
- lectura 2: A master artisan and an apprentice work side by side in a workshop, competing for perfection through flawless craftsmanship rather than words.
- lectura 3: Two estranged siblings share a silent car journey across the country, resolving their past grievances purely through shared gestures and mutual glances.

**q03_paranoia_institucional**

- literal: institutional paranoia, conspiracies and surveillance
- hyde: An ordinary office worker stumbles upon a covert government algorithm designed to monitor and manipulate public behavior through everyday infrastructure. As he attempts to expose the operation, he realizes that his colleagues and superiors are deeply complicit in the cover-up. Every step he takes is tracked, leading to a psychological breaking point where he no longer knows whom to trust.
- motivos: surveillance, paranoia, conspiracy, corruption, isolation, powerlessness, mistrust, oppression
- lectura 1: A political thriller focusing on a whistleblower who discovers mass wiretapping within a national intelligence agency.
- lectura 2: A psychological drama about an employee who slowly becomes convinced that his entire workplace is a psychological experiment.
- lectura 3: A dystopian sci-fi narrative where citizens are watched constantly by an omnipresent state apparatus that controls their reality.

## Conclusion

- **Sesgo de HyDE:** en q01 la sinopsis inventa un actor, "stage plays" y "metatheatre" que el usuario no dijo; en q02 inventa
  ajedrecistas en una casa de campo. Es el mismo mecanismo que empujaba hacia The Prestige. El literal no agrega nada, pero
  hereda las ambiguedades de la traduccion (q02: "duelo" salio "duel" en vez de grief).
- **Canal solo (i):** HyDE rinde mas (1.38 hits) que el literal (0.69, igual al placebo ~0.7); C y E quedan en el medio. La
  ventaja de HyDE se concentra en las consultas con filtro (filter_theme) y en q07, donde la sinopsis imita la trama buscada.
  En las consultas tematicas todas las variantes estan en 0-0.3: el canal de trama casi no ayuda en ellas, con cualquier consulta.
- **Combinada (ii):** todas entre 2.6 y 3.1 hits, y "sin trama" (3.08) empata con la mejor: el canal de trama (peso 0.5)
  no mejora la fusion con ninguna variante. Esas diferencias no son distinguibles del ruido.
- **Advertencias:** estas 13 consultas ya se usaron para ajustar pesos, asi que **no son ciegas** (la marca `blind` solo
  indica contaminacion por pruebas manuales); con n=13 las diferencias chicas no significan nada; el texto de cada variante sale
  de una sola generacion (temperatura 0.3), sin repeticiones; en (ii) el canal lexico tambien recibe los textos de la variante.
- **Recomendacion:** por empate en lo combinado, la variante mas simple es **B (literal)**: sin generar sinopsis, sin sesgo y sin
  costo extra. Si se quiere conservar algo del beneficio de HyDE en el canal solo (consultas de trama concreta con filtro), la
  opcion mas barata es C (literal + hyde), no HyDE puro. Antes de decidir mas, hace falta un set de consultas ciegas y mas grande.
