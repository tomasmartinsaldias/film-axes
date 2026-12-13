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
| D-14 | 12/12 | La falta de corazón en Letterboxd cuenta, relativa a la proporción de cada persona *(cómo se mide, reemplazado por D-69)* | Cada uno usa los corazones distinto | #17 |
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
| D-41 | 12/12 | Los 7 ejes se tratan como hipótesis y se prueban: ablación (híbrido sin ejes; solo ejes contra SVD de 7 factores y contra géneros), reconstrucción desde el Tag Genome, y criterios fijados antes (redundante si \|r\| ≥ 0,70; no validado si los pares no superan el azar, p < 0,05) | El plan comparaba solo el híbrido entero, que puede ganar sin que los ejes aporten | doc 7 §7.1 y §7.2, doc 1 §1.2, contracts `benchmarks.json` |
| D-42 | 12/12 | En `artifice`, ninguna técnica suma ni resta por sí sola: cuenta si la puesta se exhibe o busca que se la olvide | *Boiling Point* (un solo plano, registro cotidiano) daba de −0,75 a +0,75 según el modelo | rúbrica, *Ejes que se confunden* |
| D-43 | 12/12 | `myth` no sube por escala, fantasía ni héroe contra villanos; `opacity` no sube por un enigma de trama que se resuelve. Los pares de `artifice` se vuelven a responder con D-42 | Ejes que los modelos resolvían distinto; las reglas se fijan antes de anotar | rúbrica, *Ejes que se confunden* |
| D-44 | 12/12 | La rúbrica define qué no puntuar en cada uno de los 7 ejes (puntuar la función, no el género, el recurso ni el escenario), suma reglas para obras que cambian de registro y para el 0.0 (reemplaza las reglas sueltas de D-42 y D-43) | Criterios generales para casos borde, sin nombrar películas; se fijan antes de anotar | rúbrica |
| D-45 | 13/12 | En `artifice`, el virtuosismo que se nota como oficio con gramática realista queda cerca de 0.0; −1 es solo la puesta que no se hace notar (corrige esa parte de D-44) | Mandarlo a −1 igualaba una película de acción muy trabajada con un drama de cámara transparente | rúbrica |
| D-46 | 13/12 | `myth` se decide por cómo opera la causalidad del relato; una película sin dimensión mítica ni análisis del sistema queda entre −0.25 y 0.0 (reemplaza el criterio de `myth` de D-44) | La regla no decía dónde van las comedias y dramas cotidianos, que son muchos | rúbrica |
| D-47 | 13/12 | `traction` se decide por la causalidad, no por el ritmo, la atmósfera ni el género (reemplaza el criterio de `traction` de D-44) | El ritmo lento o el montaje ágil confundían la tracción | rúbrica |
| D-48 | 13/12 | `opacity` mide lo que queda abierto, no la complejidad de la trama; un relato directo sin tesis subrayada queda entre −0.5 y −0.25 (reemplaza el criterio de `opacity` de D-44) | La regla no decía qué puntúa −1 ni dónde va un relato simple | rúbrica |
| D-49 | 13/12 | `catharsis` mide el vínculo con los personajes, no la intensidad del drama ni el susto; el entretenimiento sin carga queda entre 0.0 y +0.25 (reemplaza el criterio de `catharsis` de D-44) | Faltaba separar la emoción por los personajes de la tensión, y dónde va un relato liviano | rúbrica |
| D-50 | 13/12 | `ludic` mide la actitud de la obra, no los chistes: el tema oscuro no lo baja, −0.5 es la seriedad sin solemnidad y −1 la gravedad total (reemplaza el criterio de `ludic` de D-44) | Un modelo tiende a seguir la etiqueta de comedia; no estaba definido dónde va un relato ni gracioso ni solemne | rúbrica |
| D-51 | 13/12 | `epic` mide el despliegue visible (espacio, tiempo, densidad social), no la importancia del tema, la acción confinada ni el mundo fantástico; la pregunta de los pares deja de decir "acción" (reemplaza el criterio de `epic` de D-44) | Un thriller de acción en un edificio o un drama sobre una guerra en una sala se confundían con gran escala | rúbrica, `label_pairs.py` |
| D-52 | 13/12 | En `epic`, espacio, tiempo y densidad social se combinan: una sola amplia da +0.25 a +0.5 y el +1 pide al menos dos en grado enorme (completa D-51) | Exigir las tres contradecía referencias en +1 que transcurren en pocos días | rúbrica |
| D-53 | 13/12 | El polo +1 de `epic` en doc 2 describe despliegue en pantalla (sin ciencia ficción ni guerra); se saca *Marty Supreme* (2025) de la tabla de referencias | El doc 2 va en el prompt y contradecía la rúbrica; el modelo no conoce estrenos de 2025 | doc 2 §2.2, rúbrica |
| D-54 | 13/12 | Anotación con `gemini-3.5-flash-lite` en lotes de 25 y 7 ejes por pedido. Probado y descartado: un eje por pedido y lotes de 10 | Es el que tiene cuota gratis suficiente; las variantes no cambiaban los puntajes más que repetir el pedido, ni bajaban la correlación entre ejes | `annotate_gold.py`, rúbrica |
| D-55 | 13/12 | Temperatura 1,0 (antes 0,7, sin comparar); se repite la anotación de los pares | Google recomienda el valor por defecto en Gemini 3; ningún paper citado justificaba 0,7 | rúbrica, `annotate_gold.py` |
| D-56 | 13/12 | Gold Standard: puntaje directo en `artifice`, `traction`, `opacity` y `epic`; mejor-peor en `myth`, `catharsis` y `ludic` *(reemplazada por D-57; `combine_gold.py` no llegó al repo)* | Regla de la rúbrica sobre 175 pares (directo 90,0 %, mejor-peor 89,7 %); las diferencias por eje son chicas y la precisión combinada (92,3 %) es optimista | `combine_gold.py`, `gold_standard_250.csv` |
| D-57 | 13/12 | Gold Standard con puntaje directo en los 7 ejes (reemplaza D-56; se aparta de la regla de elección de la rúbrica) | La ventaja de mejor-peor en los pares era de 1 a 3 aciertos; sobre 100 películas (48 dudosas y 52 al azar, columna `picked` de `sample_chat_hydrogen.csv`), `gemini-4-hydrogen` (segunda opinión, por chat) correlaciona más con el directo en `myth` (0,84 contra 0,69), `catharsis` (0,92 contra 0,81) y `ludic` (0,92 contra 0,84). Hydrogen puntuó en directo, así que parte del parecido puede venir del formato | `gold_standard_250.csv` |
| D-58 | 13/12 | Las etiquetas son las de `gemini-3.5-flash-lite` (3 pasadas, por API). `gemini-4-hydrogen` queda como segunda opinión: no reemplaza ni se promedia *(reemplazada por D-59)* | En los 175 pares acierta 89,7 % contra 90,0 % de `lite`, y por chat no se controla la configuración ni se puede repetir; la regla fijada pedía igualar o superar | `gold_llm/pairs_chat_hydrogen.csv`, `sample_chat_hydrogen.csv` |
| D-59 | 13/12 | Las etiquetas del Gold Standard y de los pares son de `gemini-4-hydrogen` (chat, una pasada); `lite` queda como segunda opinión (reemplaza D-58) | Modelo más nuevo que empata en los pares (89,7 % contra 90,0 %) y acierta más en `myth`, `catharsis` y `ludic`. Costo aceptado: no se puede repetir igual ni hay pasadas para marcar dudas | `gold_standard_250.csv`, `gold_llm/`, rúbrica, doc 7 §7.1 |
| D-60 | 13/12 | El Gold Standard se cierra con auditoría parcial (5 valores corregidos) y sin cambiar películas por el control de género × eje | Plazo: el Ridge es el 14/12, y la mayoría de las 250 no las vio quien audita | rúbrica, *Estado del Gold Standard* |
| D-61 | 13/12 | Los 210 pares se responden de nuevo con las reglas afinadas (amplía D-43, que preveía solo `artifice`); cambian 20 respuestas | Las reglas cambiaron el criterio en varios ejes; se hizo antes de anotar | `gold_pairs_210.csv`, rúbrica |
| D-62 | 13/12 | La revisión de películas vistas se corta en 9 de 42; lo guardado reemplaza al LLM en el Gold Standard | Se decidió no seguir; queda declarado cuánto se revisó y el acuerdo medido | `gold_audit.csv`, rúbrica |
| D-63 | 13/12 | La revisión se completa: 30 de 42 películas vistas, con el puntaje a la vista salvo las 6 primeras (reemplaza D-62) | Revisar lo que puso el modelo era llevadero; puntuar en blanco, no. El acuerdo se informa separado (55 % en blanco, 98 % a la vista) | `gold_audit.csv`, rúbrica |
| D-64 | 13/12 | Salidas fijadas antes de ver resultados: si los ejes no mejoran la recomendación, ordena la señal colaborativa y los ejes quedan para explicar y explorar; si el Ridge no se puede entrenar o no supera a las anclas, el LLM puntúa las películas más vistas y las anclas el resto | Fijar la condición después de ver los números sería ajustarla al resultado; el detalle se diseña solo si hace falta | doc 8 §8.4, rúbrica |
| D-65 | 13/12 | Los 7 ejes se declaran incompletos a propósito y se corre un diagnóstico de qué queda afuera, con tags del Genome sobre usuarios de MovieLens; no cambia los ejes de esta entrega | Es una pregunta esperable y los datos para medirlo van a estar; reanotar y cambiar contratos no entra en el plazo | doc 2 §2.1, doc 7 §7.1 |
| D-66 | 13/12 | Cada duelo enfrenta dos películas de nota parecida (hasta 0,5 de diferencia en IMDb) | La elección se atribuye a los ejes: con calidad desigual, los rasgos de la mejor quedarían como gusto | doc 4 §4.2, contracts `cold_start_bank` |
| D-67 | 13/12 | Pedido a Ian: el resultado de los duelos muestra una franja de confianza por eje y ofrece *Seguir afinando* hasta 20 duelos. *Seguir afinando* entra en esta entrega (Día 5); la franja va después y se recorta si falta tiempo | Muestra qué se sabe y qué no sin alargar el test para todos; pedir un intervalo angosto a cada persona llevaría demasiados duelos | doc 4 §4.2, doc 8 |
| D-68 | 13/12 | Valores iniciales del import: κ = 2,5, vida media de 21 meses y β = 0,25 (provisional hasta el *hold-out*). Con varios títulos iguales gana el principal y después el más votado. Las reseñas todavía no entran en el vector. Usa mayormente corazones quien tiene menos de 20 con estrellas y más corazones sin nota que notas *(esta última regla, reemplazada por D-69)* | El doc daba rangos o no lo decía; las reseñas necesitan el codificador real | contracts §4.1, `ml/engine/letterboxd_parser.py` |
| D-69 | 13/12 | Una sola fórmula para estrellas y corazones: nota relativa + 0,5 × (corazón − proporción de corazones en esa época, sobre las 50 películas cargadas más cerca **del mismo tipo, con o sin nota**). El contraste débil cede peso a la elección de forma gradual, según el lado (a favor o en contra) con menos películas efectivas. Reemplaza los regímenes y umbrales de D-14 y la regla de «mayormente corazones» de D-68 | El corte en 20 notas era arbitrario, y en los exports reales la proporción de corazones cambia mucho con el tiempo (de 1 % a 30 %, de 38 % a 82 %) | doc 4 §4.1, contracts `HistoryItem` |
| D-70 | 13/12 | Límite declarado: solo 12.245 de 36.047 películas tienen Tag Genome (34 %), y en la mitad menos votada del catálogo, de donde sale *Fuera de tu Radar*, el 7 %. La segunda capa se juzga con el Genome imputado, no con el real; cuánto acierta el imputador en películas poco votadas no está probado | El Gold Standard (desde 5.000 votos) y el imputador salen de películas conocidas, así que medir con Genome real sobrestima lo que se logra en las que se quiere descubrir | doc 3 §3.2 |
| D-71 | 13/12 | *Fuera de tu Radar* se define respecto de cada persona: películas menos votadas que la mediana de lo que vio, con preferencia por décadas y géneros que casi no vio. Antes era la mitad menos votada del catálogo, igual para todos. Todavía no está en el motor | El radar de cada uno es distinto, y para quien ve cine popular no hace falta bajar a películas con muy poca información | doc 4 §4.4, doc 6 |
| D-72 | 13/12 | Solo se recomiendan películas con 5.000 votos o más (19.768 de 36.047), sin las puertas de director ni de puntaje. El catálogo completo se sigue usando para el historial, el vector y la watchlist. Ampliación posible: volver a admitir la puerta de director desde 1.000 votos (unas 6.900 más) si una muestra con `doc_text` sale bien. Todavía no está en el motor | El Gold Standard empieza en 5.000 votos; por debajo no está medido y casi no hay Tag Genome (5 % en las que entran por director). Una recomendación con ejes mal puestos se explica con algo falso, que es peor que no mostrarla | doc 4 §4.4, doc 7, contracts §4.4 |
| D-73 | 13/12 | El Ridge de cada eje usa anclas (14 + 7), 60 tags del Genome (reales o imputados) y metadata. El imputador usa texto y grafo de equipo juntos. Criterio fijado antes: deciden las películas sin Genome propio y, a menos de 0,02 del mejor, gana lo más simple. ρ medio sobre las 250: 0,66 sin Genome propio (0,62 imputando solo con texto) y 0,68 con el real; sigue bajo 0,72 y `artifice` bajo 0,65. Fuera: vector completo del texto y grafo como señal aparte (empatan), comunidades y embedding del grafo (no suman) | Es lo más simple entre lo que mejor rindió. Al haber comparado muchas variantes sobre las mismas 250, esos ρ son optimistas | doc 3 §3.2, `ml/offline/compare_*.py` |
| D-74 | 13/12 | Segunda tanda de 250 películas, sin directores de la primera, con los mismos cupos y el mismo mensaje al mismo modelo. Primero se mide ahí el candidato elegido, sin reentrenar ni cambiar nada, y recién después se suma al entrenamiento | La elección se hizo comparando muchas variantes sobre las primeras 250, así que ese ρ es optimista. Quedaron 61 no inglesas, contra un piso de 65 en la primera | `ml/offline/build_gold_extra.py`, `gold_extra_250.csv` |
| D-75 | 13/12 | Los tags de premios, rankings y valoración ("oscar", "imdb top 250", "masterpiece") se quedan en `doc_text` pero se filtran al codificarlo para los ejes, al entrenar y al calcular el catálogo. Premios como señal aparte queda como trabajo futuro. El filtro todavía no está escrito | Un eje no debe depender de cuánto gusta una película (D-39). Filtrarlo de nuestro lado no le pide cambios a la ingesta y no pierde el dato. Cuánto pesa hoy en los ejes no se midió | `ml/` |
| D-76 | 13/12 | Wikipedia se baja para todas las de 5.000 votos o más (faltan unas 15.100), empezando por las 5.700 sin Genome. Antes eran unas 5.000. No se buscan más secciones | Son las que se recomiendan (D-72), y así todas quedan con el mismo tipo de texto; si no, los ejes salen de texto largo en unas y corto en otras. Hay 4.646 descargadas; README y doc 8 decían "top 5.000 por votos", distinto de doc 3 | doc 3 §3.1, doc 8, README |
| D-77 | 13/12 | El Ridge definitivo usa el `doc_text` del pipeline (con el filtro de D-75), las anclas en párrafo, el imputador entrenado con todo el Genome (11.900 películas) y la metadata. Probado en la segunda tanda, sin reentrenar: ρ medio 0,71 con el Genome real donde existe (149 de 250) y 0,69 imputando todo; con nuestro texto y anclas en frases, 0,73 y 0,70. El ρ no bajó respecto de las primeras 250. El texto del pipeline se midió todavía con los tags de premios. **No llega a los pisos de Gate 3** (0,65 por eje y 0,72 de media): la media queda en 0,71, y sin Genome propio `traction` da 0,60 y `artifice` 0,63 | Sobre las primeras 250 las variantes de texto y de anclas empataban (diferencia menor a 0,02), así que queda el texto que existe para todo el catálogo y las anclas como estaban. El imputador completo sí ganaba (0,68 contra 0,65 sin Genome propio). Los ρ son contra etiquetas del LLM | doc 3 §3.2, `ml/offline/compare_holdout.py` |
| D-78 | 13/12 | `catalog_7axes` se entrena con las 500 puntuadas (`train_axes_ridge.py`), con el filtro de D-75. Pasa los pisos de Gate 3: ρ medio 0,73, mínimo 0,665 (`artifice`), correlación máxima entre ejes 0,48. Sin Genome propio la media es 0,70 y `artifice` 0,61. Es provisorio hasta la Wikipedia de D-76 | La segunda tanda ya cumplió como prueba (D-74). Con las 500 ese ρ sale de validación cruzada: no queda una tanda sin usar. En 7 películas de referencia de la rúbrica, fuera del entrenamiento, coinciden a 0,25 o menos 29 de 49 valores. En los 175 pares respondidos a mano (películas fuera de las 500) acierta 85,1 %, contra 73,1 % de las anclas solas (p = 0,002) y 89,7 % de Gemini (la diferencia no es significativa, p = 0,12) | `ml/offline/train_axes_ridge.py`, `audit_geometry.py`, `reports/axes_bias.csv` |

## Probado o propuesto y descartado

| Idea | Por qué no |
| --- | --- |
| Usar los tops como puerta del catálogo | Sobreajusta al gusto de esas listas (D-19) |
| Elegir a mano, caso por caso, la variedad dentro de cada género | Solo cubre lo que se nos ocurra; se usa un control automático (D-27) |
| Pasarle al LLM sinopsis y palabras clave para las películas que conoce poco | Sesgo y evaluación inflada (D-31) |
| Marcar "conocida" sumando la lista de fans | Probado: no cambiaba ninguna película de la muestra |
| Marcar "conocida" por estar en la mitad más votada de su década | Preguntarle al LLM qué conoce lo mide mejor (D-30) |

## Pendiente de decidir

- Si un duelo entre películas vistas debe pesar más que uno decidido por el póster (menos σ si vio las dos, más si no vio ninguna; las respuestas ya informan qué marcó como vista). Los valores solo salen de respuestas reales: en el piloto, mirar si quienes habían visto las películas quedan con un vector más parecido al de su Letterboxd.
- Qué modelo de Gemini anota: 3.5 y 3.8 Flash casi no difieren (Spearman 0,92 a 0,95 por eje en 25 películas).
- Puerta de catálogo por cinematografía nacional (necesita TMDB).
- Quién escribe la justificación del copiloto (`narrative`). D-08 dice una sola llamada, pero doc 5 §5.2 y doc 6 describen que el LLM la redacta. Opción a favor: plantilla como base y el LLM le da el toque en una segunda llamada; si falla, queda la plantilla.

- Usar el puntaje del LLM directo en las películas más vistas (desde 25.000 votos son unas 7.400) y el Ridge en el resto, después de tener el motor andando. Es la salida de D-64, aunque el Ridge ya supera a las anclas: en los pares, Gemini acierta 89,7 % y el modelo 85,1 %. Falta ver la cuota y cómo conviven las dos escalas.
- Sumar al piloto, con los mismos perfiles, las recomendaciones de un LLM que recibe el zip, como comparación contra las nuestras. Hoy no está medido.
