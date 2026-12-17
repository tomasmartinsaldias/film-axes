# Variantes de la consulta del canal de trama

Celdas: hits@10 / MRR (primeros 50), promedio sobre consultas. **Las 13 consultas ya se usaron para ajustar pesos: no son ciegas** (por eso no se separan en ciegas / no ciegas). Con n=13 las diferencias chicas no significan nada.

## Que recibe cada canal

En la busqueda combinada el canal lexico (TF-IDF) recibe **el mismo texto para todas las variantes** (la traduccion literal), asi que solo cambia el vector del canal de trama (MiniLM). En (i) solo existe el vector.

| variante | vector del canal de trama | texto del canal lexico (combinada) |
|---|---|---|
| A_hyde | sinopsis hipotetica | literal |
| B_literal | literal | literal |
| C_literal+hyde | media(literal, hyde) | literal |
| D_literal+motivos | media(literal, motivos unidos por coma) | literal |
| E_multihyde | media(3 lecturas, literal) | literal |
| yaml | `plot_text` actual del yaml (solo 1 de las 13 consultas lo tiene) | literal |
| sin_trama_con_lexico | canal apagado | literal |
| sin_trama_ni_lexico | canal apagado | sin `plot_text` |

**Placebo** (difiere del de `eval_thematic`, que usa tags al azar): la misma medida con el vector de la misma variante de otra consulta (en (i) las otras 12; en (ii) hasta 12 al azar con semilla fija), y el lexico y los demas canales de la consulta propia. Es el piso: cuanto rinde un vector de trama que no es de esa consulta.

## (i) Canal de trama solo (coseno contra `ix.P`)

| grupo | n | A_hyde | B_literal | C_literal+hyde | D_literal+motivos | E_multihyde | yaml |
|---|---|---|---|---|---|---|---|
| todas | 13 | 1.38 / 0.27 | 0.69 / 0.22 | 1.08 / 0.21 | 0.85 / 0.15 | 1.15 / 0.18 | 0.40 / 0.14 |
| tipo literal | 3 | 1.33 / 0.12 | 0.33 / 0.13 | 1.00 / 0.28 | 0.33 / 0.11 | 0.67 / 0.19 | 0.33 / 0.19 |
| tipo tematica | 6 | 0.33 / 0.08 | 0.17 / 0.17 | 0.00 / 0.03 | 0.17 / 0.06 | 0.17 / 0.03 | 0.50 / 0.06 |
| tipo filter_theme | 4 | 3.00 / 0.67 | 1.75 / 0.36 | 2.75 / 0.44 | 2.25 / 0.34 | 3.00 / 0.37 | - |
| placebo (todas) | | 0.74 / 0.12 | 0.71 / 0.09 | 0.69 / 0.11 | 0.67 / 0.10 | 0.79 / 0.10 | 0.00 / 0.00 |

Por consulta:

| consulta | tipo | A_hyde | B_literal | C_literal+hyde | D_literal+motivos | E_multihyde | yaml |
|---|---|---|---|---|---|---|---|
| q01_dobles_ilusion_obsesion | thematic | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 |
| q02_duelo_silencioso | thematic | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | - |
| q03_paranoia_institucional | thematic | 0 / 0.03 | 0 / 0.00 | 0 / 0.02 | 0 / 0.00 | 0 / 0.00 | - |
| q04_ia_y_amor | thematic | 1 / 0.14 | 0 / 0.03 | 0 / 0.07 | 0 / 0.00 | 0 / 0.04 | - |
| q05_realidad_simulada | thematic | 1 / 0.33 | 1 / 1.00 | 0 / 0.09 | 1 / 0.33 | 1 / 0.17 | 1 / 0.12 |
| q06_atraco_tren | literal | 1 / 0.14 | 1 / 0.33 | 1 / 0.50 | 1 / 0.25 | 1 / 0.33 | 1 / 0.50 |
| q07_hombre_ama_ia | literal | 3 / 0.17 | 0 / 0.07 | 2 / 0.33 | 0 / 0.07 | 0 / 0.04 | 0 / 0.08 |
| q08_bucle_temporal | literal | 0 / 0.05 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 1 / 0.20 | 0 / 0.00 |
| q09_nic_cage_identidad | filter_theme | 1 / 0.17 | 0 / 0.09 | 0 / 0.06 | 0 / 0.03 | 1 / 0.33 | - |
| q10_star_wars_rebelion | filter_theme | 4 / 0.50 | 4 / 1.00 | 4 / 1.00 | 4 / 1.00 | 4 / 0.33 | - |
| q11_marvel_cosmica_humor | filter_theme | 3 / 1.00 | 0 / 0.08 | 2 / 0.50 | 1 / 0.12 | 1 / 0.50 | - |
| q12_lynch_onirico | filter_theme | 4 / 1.00 | 3 / 0.25 | 5 / 0.20 | 4 / 0.20 | 6 / 0.33 | - |
| q13_como_enemy | thematic | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | - |

## (ii) Busqueda combinada (call del yaml; lexico fijo; solo cambia el vector de trama)

| grupo | n | A_hyde | B_literal | C_literal+hyde | D_literal+motivos | E_multihyde | yaml | sin_trama_con_lexico | sin_trama_ni_lexico |
|---|---|---|---|---|---|---|---|---|---|
| todas | 13 | 2.69 / 0.52 | 2.69 / 0.55 | 2.62 / 0.54 | 2.69 / 0.53 | 2.77 / 0.66 | 1.60 / 0.45 | 2.62 / 0.60 | 3.08 / 0.74 |
| tipo literal | 3 | 1.33 / 0.38 | 1.00 / 0.37 | 1.00 / 0.37 | 1.00 / 0.36 | 1.33 / 0.68 | 1.00 / 0.36 | 1.00 / 0.35 | 0.67 / 0.33 |
| tipo tematica | 6 | 2.33 / 0.37 | 2.50 / 0.54 | 2.33 / 0.43 | 2.50 / 0.50 | 2.33 / 0.53 | 2.50 / 0.60 | 2.33 / 0.57 | 3.33 / 0.78 |
| tipo filter_theme | 4 | 4.25 / 0.83 | 4.25 / 0.71 | 4.25 / 0.83 | 4.25 / 0.71 | 4.50 / 0.83 | - | 4.25 / 0.83 | 4.50 / 1.00 |
| placebo (todas) | | 2.53 / 0.58 | 2.51 / 0.58 | 2.53 / 0.57 | 2.54 / 0.59 | 2.52 / 0.57 | 1.45 / 0.36 | - | - |

Por consulta:

| consulta | tipo | A_hyde | B_literal | C_literal+hyde | D_literal+motivos | E_multihyde | yaml | sin_trama_con_lexico | sin_trama_ni_lexico |
|---|---|---|---|---|---|---|---|---|---|
| q01_dobles_ilusion_obsesion | thematic | 3 / 0.33 | 3 / 1.00 | 2 / 0.50 | 2 / 0.50 | 2 / 0.50 | 3 / 1.00 | 3 / 1.00 | 2 / 1.00 |
| q02_duelo_silencioso | thematic | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | - | 3 / 1.00 | 3 / 1.00 |
| q03_paranoia_institucional | thematic | 3 / 0.33 | 3 / 0.50 | 3 / 0.50 | 3 / 1.00 | 3 / 1.00 | - | 2 / 1.00 | 4 / 1.00 |
| q04_ia_y_amor | thematic | 2 / 0.25 | 3 / 0.50 | 2 / 0.25 | 3 / 0.17 | 2 / 0.33 | - | 2 / 0.14 | 2 / 0.50 |
| q05_realidad_simulada | thematic | 2 / 0.20 | 1 / 0.12 | 2 / 0.20 | 2 / 0.20 | 2 / 0.20 | 2 / 0.20 | 2 / 0.14 | 7 / 1.00 |
| q06_atraco_tren | literal | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 2 / 1.00 |
| q07_hombre_ama_ia | literal | 1 / 0.12 | 0 / 0.05 | 0 / 0.09 | 0 / 0.06 | 0 / 0.03 | 0 / 0.04 | 0 / 0.02 | 0 / 0.00 |
| q08_bucle_temporal | literal | 0 / 0.03 | 0 / 0.05 | 0 / 0.03 | 0 / 0.03 | 1 / 1.00 | 0 / 0.02 | 0 / 0.03 | 0 / 0.00 |
| q09_nic_cage_identidad | filter_theme | 4 / 1.00 | 3 / 1.00 | 3 / 1.00 | 3 / 1.00 | 4 / 1.00 | - | 4 / 1.00 | 4 / 1.00 |
| q10_star_wars_rebelion | filter_theme | 4 / 1.00 | 4 / 1.00 | 4 / 1.00 | 4 / 1.00 | 4 / 1.00 | - | 4 / 1.00 | 4 / 1.00 |
| q11_marvel_cosmica_humor | filter_theme | 3 / 1.00 | 3 / 0.50 | 3 / 1.00 | 3 / 0.50 | 3 / 1.00 | - | 2 / 1.00 | 3 / 1.00 |
| q12_lynch_onirico | filter_theme | 6 / 0.33 | 7 / 0.33 | 7 / 0.33 | 7 / 0.33 | 7 / 0.33 | - | 7 / 0.33 | 7 / 1.00 |
| q13_como_enemy | thematic | 1 / 0.11 | 2 / 0.14 | 2 / 0.14 | 2 / 0.14 | 2 / 0.14 | - | 2 / 0.14 | 2 / 0.17 |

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

Notas de lectura: la fila `yaml` solo existe en las consultas cuyo yaml trae `plot_text` (promedios sobre menos de 13: no son
comparables con las otras columnas). Las tablas de arriba salen de una sola generacion de Gemini por consulta (temperatura 0.3).

- **Sesgo de HyDE:** en q01 la sinopsis inventa un actor, "stage plays" y "metatheatre" que el usuario no dijo; en q02 inventa
  dos ajedrecistas en una casa de campo. El literal no agrega nada, pero hereda las ambiguedades de la traduccion (q02: "duelo"
  salio "duel" y no grief).
- **Canal solo (i):** HyDE rinde mas (1.38 hits) que el literal (0.69, al nivel del placebo, 0.67-0.79); C, D y E quedan entre
  0.85 y 1.15. La ventaja de HyDE viene de las consultas con filtro (3.00 contra 1.75) y de q07. En las consultas tematicas todas
  las variantes quedan entre 0.00 y 0.33 hits: ahi el canal de trama casi no sirve, con cualquier consulta.
- **Combinada (ii), con el lexico fijo:** las variantes A-E quedan en 2.62-2.77 hits, indistinguibles entre si y apenas por
  encima de "sin trama, con lexico" (2.62). El vector de trama no aporta de forma medible a la fusion. Lo que si baja es el
  resultado cuando el canal lexico recibe el texto literal: "sin trama ni lexico" da 3.08 / 0.74 contra 2.62 / 0.60, es decir que
  la caida de la tabla anterior venia del lexico y no del vector. Con n=13 y consultas ya usadas para ajustar pesos, esto es una
  pista para revisar el lexico, no una conclusion.
- **Recomendacion:** la combinada empata entre A-E, asi que la variante mas simple es **B (literal)**: no genera sinopsis ni sesgo.
  Si se quiere conservar algo de lo que HyDE aporta en el canal solo, C (literal+hyde) es el costo minimo. Antes de decidir mas
  hace falta un set de consultas ciegas y mas grande, y revisar el canal lexico.
