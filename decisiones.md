# Decisiones — film-axes

Registro de qué se decidió, por qué y dónde quedó aplicado. Sirve para auditar y para entender el proyecto sin releer todos los PRs.

**Cómo se usa**
- Se anota en el mismo PR que aplica la decisión (AGENTS.md §6).
- Una fila por decisión, al final de su sección. La fecha es la del día en que se decidió.
- No se borra ni se reescribe: si una decisión cambia, se agrega la nueva y la vieja se marca como *reemplazada por D-NN*.
- Acá va el resumen. El detalle vive en el documento o PR que se cita.

Las decisiones hasta D-33 se reconstruyeron el 12/12 a partir de los PRs #1–#25 y de `contracts.md` §8. El diseño original está en los docs `1.` a `8.` y no se repite acá.

## Proyecto y forma de trabajo

| Id | Fecha | Decisión | Por qué | Dónde |
| --- | --- | --- | --- | --- |
| D-01 | 12/12 | El proyecto se llama `film-axes` en código, carpetas y docs | Coincide con el repo | contracts §8 |
| D-02 | 12/12 | No se audita un PR que solo cambia `.md`, ni uno chico (<~50 líneas) de config; sí si toca `contracts.md`, `contracts/`, `ml/engine/` o `backend/` | Ahí una auditoría encontró huecos reales | #3, #7 |
| D-03 | 12/12 | Los cambios chicos y sin cambio de comportamiento en carpetas de otro rol se hacen directo y se mencionan en el PR | No frenarse por trámites | #7, AGENTS §4 |
| D-04 | 12/12 | El sprint va del sábado 12/12 al jueves 17/12, con un orden de recorte | El equipo arrancó un día más tarde | #8, doc 8 |
| D-05 | 12/12 | El frontend se diseña con Impeccable; `DESIGN.md` no fija una estética y el tema de la demo es solo una sugerencia | Evitar estética genérica y permitir white-label | #5, AGENTS §5 |
| D-06 | 12/12 | Scoring y MMR viven solo en `ml/engine/`, con firma fija de `rank_candidates` | Una sola fuente de verdad para la API y la evaluación | contracts §8 |
| D-07 | 12/12 | Los mocks van en `data/mocks/`, con los nombres y esquemas de `data/artifacts/` | Cambiar `DATA_DIR` alcanza para pasar a datos reales | contracts §8 |
| D-36 | 12/12 | Toda decisión se anota en `decisiones.md`, y si cambia cómo funciona algo se actualiza en el mismo PR el doc `1.` a `8.` que lo explica | Auditar el porqué sin que los docs queden atrasados: las decisiones solas no alcanzan para explicar la app | AGENTS §6 |

## Producto y motor

| Id | Fecha | Decisión | Por qué | Dónde |
| --- | --- | --- | --- | --- |
| D-08 | 12/12 | El copiloto es un agente acotado de una sola llamada; el LLM nunca produce un `tconst` | El resto es determinista y verificable | #2, contracts §8 |
| D-09 | 12/12 | Pedir varios géneros exige todos (`genres_include` es Y); existe `genres_exclude` | "Acción y romance" pide ambos | #2 |
| D-10 | 12/12 | Filtro por tema con MiniLM sobre `doc_minilm.npy` y botón "Sorprendeme" | Descubrimiento por trama y por azar controlado | #4 |
| D-11 | 12/12 | De Letterboxd se ignoran las listas y los tags; la watchlist no entra en el vector del usuario y solo se ordena aparte | La watchlist es aspiracional y no hay cómo validar su aporte | #4, contracts §8 |
| D-12 | 12/12 | Cold start con respuestas `a`, `b`, *las dos*, *ninguna* y *saltar*; de 6 a 10 duelos; pregunta "¿Con cuál te quedás?" | Un empate también informa; preguntar qué vería invertiría la señal | #6, doc 4 §4.2 |
| D-13 | 12/12 | "Sorprendeme" tiene modo afín y fuera de zona, y explica en qué ejes rompe con el perfil | Descubrir sin que parezca un error | #17 |
| D-14 | 12/12 | La falta de corazón en Letterboxd cuenta, relativa a la proporción de cada persona | Cada uno usa los corazones distinto | #17 |
| D-15 | 12/12 | Segunda señal: qué elige ver cada persona comparado con el público, con peso elegido sobre el hold-out; las reseñas pesan según la escala propia | Elegir también dice algo del gusto | #18 |
| D-16 | 12/12 | Las películas de la watchlist que no están en el catálogo se devuelven como "sin puntuar" | Antes desaparecían | #22 |

## Datos y catálogo

| Id | Fecha | Decisión | Por qué | Dónde |
| --- | --- | --- | --- | --- |
| D-17 | 12/12 | Calificaciones de MovieLens 32M (hasta 10/2023) y genome de 25M | Más años de calificaciones; 32M no trae genome | #19 |
| D-18 | 12/12 | Entran películas y telefilmes por cuatro puertas: 5.000 votos; 2.500 con nota 7,0 o más; 100 si quien dirige tiene 3 o más de 5.000; o `catalog_extra.csv` | Que el cine poco visto no quede afuera | #20, contracts §4.1 |
| D-19 | 12/12 | El catálogo se decide con reglas sobre datos, sin usar los tops como puerta ni sumar películas a mano (quedan las 5 ya cargadas) | Una lista manual ajusta a gustos puntuales y no generaliza | #20 |

## Modelo, Gold Standard y evaluación

| Id | Fecha | Decisión | Por qué | Dónde |
| --- | --- | --- | --- | --- |
| D-20 | 12/12 | N = 250 y encoder `paraphrase-multilingual-MiniLM-L12-v2`, con calibración afín por eje | Se mantiene el diseño original | contracts §8 |
| D-21 | 12/12 | Validación cruzada anidada para el Ridge | Elegir y reportar con las mismas particiones infla ρ | #14 |
| D-22 | 12/12 | `0.0` es equilibrio entre polos, no el promedio del catálogo | La escala tiene que significar lo mismo en todos lados | #16 |
| D-23 | 12/12 | Se anota por puntaje directo (3 pasadas) y por mejor-peor, y se elige por eje contra comparaciones humanas | Elegir el método con datos propios | #15 |
| D-24 | 12/12 | El Ridge se compara contra anclas solas con 210 comparaciones de a dos respondidas por personas; se mide además el LLM contra personas y la curva de aprendizaje *(el acuerdo entre personas, reemplazado por D-40)* | Las etiquetas del LLM son sintéticas y hay que contrastarlas | #9, #13 |
| D-25 | 12/12 | Muestra de control de 30 películas con menos de 5.000 votos, puntuadas a mano y fuera del entrenamiento | Medir el error donde el Gold Standard no llega | #23 |
| D-26 | 12/12 | Las 250 se arman por cupos cruzados de época y votos, más cruces de ejes | Cubrir el espacio y separar ejes que van juntos | #21, #23, #24 |
| D-27 | 12/12 | Al menos 4 documentales con `artifice` alto y 4 con bajo; piso por género y control género × eje después de anotar | Un género no puede quedar entero de un lado solo por el sorteo | #25 |
| D-28 | 12/12 | De los tops entran entre 55 y 60 | Son películas que se puntúan y auditan mejor | rúbrica |
| D-29 | 12/12 | Sin estrenos de 2025 en adelante | Gemini 3.5 y 3.8 Flash declararon no haber visto ninguna de las 16 probadas | rúbrica |
| D-30 | 12/12 | Las que el LLM no sabe quién dirige se reemplazan por otra de la misma celda y tipo, sin volver a sortear | La fama no predice qué conoce el modelo | rúbrica |
| D-31 | 12/12 | El LLM ve solo título, año y dirección, sin sinopsis, etiquetas ni géneros | Pueden sesgar, y el Ridge aprende de ese texto: inflaría la evaluación | rúbrica |
| D-32 | 12/12 | El LLM marca los ejes que no puede ubicar y esas filas van a la auditoría manual | Saber de qué película se trata no alcanza para puntuarla | rúbrica |
| D-33 | 12/12 | Las referencias de la rúbrica no entran en las 250 ni en los pares | El LLM las ve ya puntuadas | rúbrica |
| D-34 | 12/12 | Los pares distinguen "parecidas / no puedo decidir" de "no vi" (A, B o ninguna) | La segunda permite detectar películas que conviene cambiar | rúbrica, `ml/offline/label_pairs.py` |
| D-35 | 12/12 | Los pares salen de películas que vio quien responde (export de Letterboxd), y no se contesta de oídas | Con la lista por votos faltaba haber visto una o las dos en 34 de 43 respuestas | rúbrica, `ml/offline/build_pairs.py` |
| D-37 | 12/12 | En las 250, como máximo 5 películas por país y época, sin contar Estados Unidos ni Reino Unido | El cupo de no inglesas, sorteado por votos, había puesto 16 indias entre las 24 de 2020-2024 | rúbrica, `ml/offline/check_gemini_knowledge.py` |
| D-38 | 12/12 | Al menos 60 de las 250 con nota de 6,0 a 6,9 | Eran el 17% de la muestra contra el 37% de las elegibles, y las clásicas eran casi todas consagradas | rúbrica, `ml/offline/check_gemini_knowledge.py` |
| D-39 | 12/12 | El año y la nota no son features del Ridge; se revisa el error por década y por nota después de entrenar | Un eje no debe depender de cuándo se estrenó la película ni de cuánto gusta | doc 3 §3.2 |
| D-40 | 12/12 | Los pares los responde una sola persona; no se mide acuerdo entre personas (reemplaza esa parte de D-24) | No hay una segunda persona disponible que haya visto las películas | rúbrica, doc 7 §7.1 |

## Probado o propuesto y descartado

| Idea | Por qué no |
| --- | --- |
| Usar los tops como puerta del catálogo | Sobreajusta al gusto de esas listas (D-19) |
| Elegir a mano, caso por caso, la variedad dentro de cada género | Solo cubre lo que se nos ocurra; se usa un control automático (D-27) |
| Pasarle al LLM sinopsis y palabras clave para las películas que conoce poco | Sesgo y evaluación inflada (D-31) |
| Marcar "conocida" sumando la lista de fans | Probado: no cambiaba ninguna película de la muestra |
| Marcar "conocida" por estar en la mitad más votada de su década | Preguntarle al LLM qué conoce lo mide mejor (D-30) |

## Pendiente de decidir

- Qué modelo de Gemini anota: 3.5 y 3.8 Flash casi no difieren (Spearman 0,92 a 0,95 por eje en 25 películas).
- Puerta de catálogo por cinematografía nacional (necesita TMDB).
- Quién escribe la justificación del copiloto (`narrative`). D-08 dice una sola llamada, pero doc 5 §5.2 y doc 6 describen que el LLM la redacta. Opción a favor: plantilla como base y el LLM le da el toque en una segunda llamada; si falla, queda la plantilla.
