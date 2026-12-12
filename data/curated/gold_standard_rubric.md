# Rúbrica del Gold Standard (N = 250)

Cómo se puntúan las películas de `gold_standard_250.csv` (doc 3 §3.2 Capa 3). Definiciones de los ejes: doc 2 §2.2.

## Escala

De `-1.0` a `+1.0` en pasos de `0.25`.

| Valor | Significado |
| --- | --- |
| `±1.0` | El rasgo define la obra; es un ejemplo de manual |
| `±0.75` | Claramente en ese polo |
| `±0.5` | El polo predomina, con contrapesos visibles |
| `±0.25` | Inclinación leve |
| `0.0` | Equilibrio, o ambos polos en tensión. No significa "no sé" ni "promedio del catálogo" |

## Referencias por eje

Son la vara de medir: solo valen películas que quien audita haya visto y ponga en ese valor sin dudar. **Estos puntajes son un borrador hasta que se auditen.**

### Extremos (`±1.0`)

| Eje | `+1` | `-1` | Pregunta que decide |
| --- | --- | --- | --- |
| `artifice` | Vertigo, Suspiria (1977) | The Florida Project, Before Sunrise | ¿Se nota la puesta en escena? |
| `myth` | The Exorcist, Pan's Labyrinth | House of Games, Nightcrawler | ¿Se juega algo trascendente, o intereses y sistemas? |
| `traction` | Double Indemnity, Memento | Perfect Days, Frances Ha | ¿Mueve la causalidad o el clima? |
| `opacity` | Red Rooms, Last Year at Marienbad | Inception, Barbie | ¿La película explica su sentido? |
| `catharsis` | Cinema Paradiso, Paddington 2 | The Killer (2023), Videodrome | ¿Pide sentir con alguien o examinarlo? |
| `ludic` | Shaun of the Dead, Snatch | The Pianist, Fearless (1993) | ¿Hay humor o ironía en el tono? |
| `epic` | Babylon, Star Wars | Locke, Rear Window | ¿Cuánto mundo y despliegue hay en pantalla? |

### Intermedias

| Eje | `+0.5` | `0.0` | `-0.5` |
| --- | --- | --- | --- |
| `artifice` | Blow Out | In a Lonely Place | Juror #2 |
| `myth` | The Truman Show | Children of Men | Killers of the Flower Moon |
| `traction` | Prisoners | Decision To Leave | Past Lives |
| `opacity` | La Chimera | Blade Runner | The Social Network |
| `catharsis` | Fabelmans | Silence | There Will Be Blood |
| `ludic` | Birdman | The Purple Rose of Cairo | Anatomy of a Fall |
| `epic` | The Brutalist | Jaws | The Apartment |

### Películas puntuadas en los 7 ejes

Muestran cómo separar los ejes dentro de una misma obra.

| Película | `artifice` | `myth` | `traction` | `opacity` | `catharsis` | `ludic` | `epic` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Aftersun (2022) | 0.25 | 0.0 | -0.75 | 0.75 | 0.75 | -0.5 | -0.75 |
| Everything Everywhere All at Once (2022) | 1.0 | 0.5 | 0.5 | -0.75 | 0.75 | 1.0 | 0.5 |
| Mad Max: Fury Road (2015) | 0.75 | 0.5 | 0.75 | -0.25 | 0.25 | -0.5 | 1.0 |
| Oppenheimer (2023) | 0.5 | 0.25 | 0.5 | -0.75 | -0.5 | -0.75 | 0.75 |
| Whiplash (2014) | 0.25 | 0.25 | 0.75 | -0.5 | 0.25 | -0.5 | -0.5 |
| La La Land (2016) | 0.75 | 0.25 | 0.25 | -0.25 | 0.75 | 0.25 | -0.25 |
| Marty Supreme (2025) | 0.25 | -0.5 | 0.5 | -0.25 | -0.25 | 0.5 | 0.25 |
| The Social Network (2010) | -0.5 | -1.0 | 0.5 | -0.5 | -0.25 | -0.25 | -0.25 |

## Ejes que se confunden

- **`myth` / `ludic` / `catharsis`:** `myth` es la cosmovisión, `ludic` el tono y `catharsis` el vínculo afectivo. Una comedia puede ser mítica y fría.
- **`artifice` / `epic`:** una superproducción puede tener una puesta transparente, y una obra de cámara puede ser muy artificiosa.
- **`traction` / `opacity`:** `traction` es qué hace avanzar el relato; `opacity`, cuánto se explica. Un thriller puede tener mucha tracción y final ambiguo.

## Reglas

1. Se puntúa la película, no cuánto gusta, ni su calidad, fama o género.
2. Cada eje se decide por separado. Una película extrema en casi todos es motivo para revisarla.
3. Se puntúa la obra completa, no su escena más recordada.
4. En documentales y animación, los ejes significan lo mismo.
5. Si no se conoce la película lo suficiente, se reemplaza por otra del mismo estrato.

## Muestra

La muestra se arma por cupos, no por lo que haya visto quien audita.

| Criterio | Cupo |
| --- | --- |
| Época y votos | tabla de abajo |
| Calidad | al menos 35 con `averageRating < 6.0`, todas con 20.000 votos o más |
| Nota media | al menos 60 con `averageRating` de 6.0 a 6.9: son el grueso del catálogo y el sorteo casi no las traía |
| Idioma | al menos 60 no habladas en inglés |
| País | como máximo 5 por país en cada época, sin contar Estados Unidos ni Reino Unido; de cada país y época quedan primero las que cubren un tipo o cruce y después las más votadas |
| Tops | entre 55 y 60 tomadas de los top 250 de IMDb y de Letterboxd por puntaje (la lista por cantidad de fans no cuenta) |
| Polos | al menos 15 películas con `\|valor\| >= 0.75` en cada uno de los 14 |
| Híbridos | al menos 10 de cada uno: comedia absurda, thriller de relojería, cine contemplativo, melodrama clásico, documental, blockbuster expositivo. De los documentales, al menos 4 con `artifice >= 0.5` (p. ej. *Moonage Daydream*) y al menos 4 con `artifice <= -0.5` |
| Cruces | al menos 8 de cada uno (tabla de abajo) |
| Directores | máximo 3 películas por director (la validación agrupa por director) |
| Elegibilidad | `titleType = movie`, `numVotes >= 5000`, estrenada hasta 2024, y que no esté entre las referencias de esta rúbrica |

Cupos cruzados por época y votos de IMDb (aproximados, ±5 por celda):

| Época | 5.000 a 19.999 | 20.000 a 99.999 | 100.000 o más | Total |
| --- | --- | --- | --- | --- |
| Antes de 1980 | 10 | 25 | 30 | 65 |
| 1980 a 2019 | 20 | 45 | 40 | 105 |
| 2020 a 2024 | 10 | 30 | 40 | 80 |
| **Total** | **40** | **100** | **110** | **250** |

Se priorizan películas que el LLM y quien audita puedan conocer bien. La franja de 5.000 a 19.999 no se elimina porque es más de la mitad del catálogo que puntúa el Ridge.

Los cruces separan ejes que suelen ir juntos:

| Cruce | `stratum` | Qué separa |
| --- | --- | --- |
| Obra de cámara muy estilizada | `stylized_chamber` | `artifice` alto con `epic` bajo |
| Gran escala filmada con naturalismo | `naturalist_epic` | `epic` alto con `artifice` bajo |
| Comedia con peso mítico o espiritual | `mythic_comedy` | `myth` de `ludic` |
| Thriller de final abierto | `open_thriller` | `traction` de `opacity` |

Cada película lleva un solo tipo, así que híbridos y cruces suman unas 92 de las 250.

La columna `stratum` lleva `<época>:<tipo>`, con época `classic`, `modern` o `recent`, y tipo `absurd_comedy`, `clockwork_thriller`, `contemplative`, `classic_melodrama`, `documentary`, `expository_blockbuster`, `stylized_chamber`, `naturalist_epic`, `mythic_comedy`, `open_thriller` u `other`.

Para que ningún género falte, el código que arma la muestra pone un piso por género (documental, animación, terror, comedia, musical, western, etc.).

### Qué conoce el LLM

- Dentro de cada celda, el sorteo favorece a las **conocidas**: están en el top 250 de IMDb o de Letterboxd por puntaje, o tienen 50.000 votos o más, o quien las dirige suma 200.000 votos en otras películas.
- La fama no alcanza para saber qué conoce el modelo, así que se le pregunta quién dirige cada película. Las que no sabe se reemplazan por otra de la misma época, franja de votos y tipo que sí conozca, sin volver a sortear el resto. Queda registrado en `gold_replacements.csv`.
- No entran estrenos de 2025 en adelante: en una prueba con `gemini-3.5-flash` y `gemini-3.8-flash` (12/12, 16 películas de 2025 y 2026), los dos declararon no haber visto ninguna y marcaron dudosos los 7 ejes.

## Muestra de control (menos de 5.000 votos)

Las 250 solo tienen películas con 5.000 votos o más, pero casi la mitad del catálogo está por debajo. Esta muestra mide cuánto se equivoca el modelo ahí.

- 30 películas del catálogo con `numVotes < 5000`, tomadas al azar. Si quien puntúa no conoce una lo suficiente, se reemplaza por la siguiente del sorteo.
- Se puntúan a mano en los 7 ejes, con esta rúbrica y **sin ver los valores del LLM ni de los modelos**.
- Van aparte, en `data/curated/gold_control_30.csv`, con las mismas columnas que `gold_standard_250.csv`. **No entran al entrenamiento** ni a la elección entre modelos.
- Se reporta, por eje, el error absoluto medio y el ρ de Spearman del modelo final. Con 30 películas es indicativo, y como se reemplazan las desconocidas, probablemente favorezca al modelo.

## Proceso

1. Auditar las referencias de arriba antes de anotar: cambiarlas después obliga a revisar todo.
2. Armar la lista de 250 y verificar cada `tconst` contra los TSV de IMDb.
3. Anotación asistida por LLM con esta rúbrica, por los dos métodos de [Métodos de anotación](#métodos-de-anotación); `notes` justifica los valores `±0.75` o más.
4. Auditoría manual (Tomás), sobre los valores que se van a usar para entrenar: las filas dudosas y una muestra al azar de al menos 50. Las que no haya visto se reparten con Franco e Ian.
5. Registro: guardar junto al CSV el modelo, el prompt, la fecha y las etiquetas originales del LLM, antes de las correcciones de la auditoría.
6. Control final: cupos cumplidos y correlación entre ejes `|r| < 0.70`. Si la correlación no pasa, se cambia la muestra (sumar películas que separen esos dos ejes), nunca los puntajes. También se arma la tabla de género × eje: en cada género de IMDb con 10 películas o más, cada eje necesita al menos 2 en `+0.25` o más y 2 en `-0.25` o menos. Donde no se cumpla se buscan contraejemplos y se cambian películas; si no existen, se deja y se anota por qué.

## Métodos de anotación

Se anota de dos formas y se elige con datos propios. Las dos usan el mismo modelo.

**Qué ve el LLM:** la rúbrica y, de cada película, título, año y dirección. No se le pasan sinopsis, palabras clave, géneros ni el `stratum`: pueden sesgar el puntaje, y el Ridge aprende de ese mismo texto, así que la evaluación quedaría inflada.

**Duda declarada:** además del puntaje, el LLM marca los ejes que no puede ubicar con seguridad. Esas filas cuentan como dudosas y van a la auditoría manual.

**Puntaje directo**

- El LLM puntúa cada película en la escala de arriba, en lotes de 25.
- Tres pasadas separadas, con temperatura mayor que 0. El valor es el promedio, así que puede no caer en un múltiplo de `0.25`.
- Las filas en las que dos pasadas difieran en 0.5 o más en algún eje se marcan como dudosas.
- Después de los dos primeros lotes se mira el histograma de cada eje. Si casi todo cae en dos o tres valores, se ajusta el prompt y se vuelve a empezar.

**Mejor-peor** (*best-worst scaling*)

- El LLM ve 4 películas y elige, por eje, cuál tiene más y cuál menos del polo `+1`.
- Unos `2N` grupos (~500 para las 250), armados al azar de modo que cada película aparezca la misma cantidad de veces (8) y cambiando el orden dentro del grupo. Se piden varios grupos y los 7 ejes por llamada.
- El puntaje es `(veces "más" − veces "menos") / apariciones`, que queda en `[-1, 1]`.
- Es relativo a la muestra, así que su cero no es el de la escala. Si se elige para un eje, sobre las 250 se lleva ese eje a la media y el desvío del puntaje directo, y se recorta a `[-1, 1]`.

**Elección**

- Las ~150 películas de los pares se anotan por los dos métodos (mejor-peor con ~300 grupos propios). Gana, por eje, el que más coincida con las respuestas humanas; ante un empate queda el puntaje directo.
- La elección se hace antes de entrenar. Como usa las comparaciones humanas, la precisión que se reporte después sobre esos mismos pares queda algo optimista y hay que aclararlo.

## Validación contra personas

Los puntajes del LLM son sintéticos, así que se contrastan con personas.

- **Consistencia del LLM:** las tres pasadas del puntaje directo. Miden si repite, no si acierta.
- **Comparaciones de a dos:** las personas no puntúan; eligen cuál de dos películas tiene más de un rasgo, o responden "parecidas / no sé". Con eso se comparan **anclas solas** (parecido con las anclas, llevado a la escala de la rúbrica; modelo base) y **Gold Standard + Ridge**.

### Preguntas

Todas apuntan al polo `+1`.

| Eje | Pregunta |
| --- | --- |
| `artifice` | ¿En cuál se nota más el estilo del director, la cámara o el montaje (en vez de parecer filmada como la vida real)? |
| `myth` | ¿Cuál se siente más como una fábula sobre el destino, la culpa o lo simbólico (en vez de mostrar sin ilusiones cómo funcionan el dinero, el poder y la sociedad)? |
| `traction` | ¿En cuál importa más "qué va a pasar después" o resolver un problema o enigma (en vez de dejarse llevar por el clima y las escenas)? |
| `opacity` | ¿Cuál deja más cosas abiertas a interpretación o sin explicar (en vez de dejar bien claros su mensaje y sus reglas)? |
| `catharsis` | ¿Cuál busca emocionarte más directamente con los personajes (en vez de observarlos con distancia fría o analítica)? |
| `ludic` | ¿Cuál tiene más humor, ironía o absurdo (en vez de ser completamente seria de principio a fin)? |
| `epic` | ¿Cuál tiene una escala más grande y espectacular (mundos, acción, épica) en vez de enfocarse en pocas personas en espacios chicos? |

### Pares

- 30 por eje (210 en total), tomados de ~150 películas **que vio quien responde**, según su export de Letterboxd (`python -m ml.offline.build_pairs <zip>`), estrenadas hasta 2024. Con una lista armada solo por votos, en 34 de las primeras 43 respuestas faltaba haber visto una o las dos.
- Se responde solo si se vieron las dos; lo que se sabe de oídas no cuenta.
- Como salen de lo que vio una persona, quedan inclinadas a sus gustos. Solo evalúan, no entrenan.
- Unos 10 por eje claros y unos 20 más parejos o de géneros distintos.
- Se eligen **antes de ver los puntajes de cualquiera de los modelos** (incluido el LLM), para no favorecer a ninguno.
- Ninguna de las ~150 entra en las 250 de entrenamiento ni figura en las referencias de esta rúbrica.
- Los responde **una sola persona**, así que la validación mide acuerdo con su criterio, no con "las personas": no hay acuerdo entre personas ni techo de referencia, y un eje mal definido no se distingue de un modelo que falla. Hay que aclararlo al reportar.

### Respuestas

Se responden con `python -m ml.offline.label_pairs`, que no muestra puntajes ni si el par era claro o parejo. En el CSV: `a` o `b`; `=` si son parecidas o no se puede decidir; `na`, `nb` o `n` si no se vio la película A, la B o ninguna. Solo `a` y `b` entran en la métrica.

### Métrica y decisión

- **Métrica:** proporción de pares en los que el modelo ordena igual que la persona, por eje y global, sin contar los "parecidas / no sé". Al azar da 50 %.
- **Global:** el Ridge se adopta solo si supera a las anclas en un test de McNemar (o binomial) sobre los pares donde los dos modelos ordenan distinto (`p < 0.05`). Si la diferencia no es significativa, se usan las anclas solas.
- **Por eje:** si en un eje las anclas empatan o ganan, se conservan las anclas en ese eje, llevadas a la escala de la rúbrica con una recta por eje, `clip(a·x + b, -1, 1)`, que iguala media y desvío con el Gold Standard: `a = desvío(y) / desvío(x)`, `b = media(y) − a · media(x)`. Así `a > 0` y no cambia el orden. Si en un eje las anclas no correlacionan con las etiquetas (`ρ ≤ 0`), ese eje no se calibra y se da por fallido. Los pares se comparan antes de recortar. La regularización `α` no se reajusta con estos pares. Con 30 pares por eje esto es indicativo, sin significancia estadística.
- **Al reportar:** si se elige por eje con estos mismos pares, la precisión de la combinación queda optimista y hay que aclararlo.

### LLM contra personas

Mide cuánto valen las etiquetas. No cambia la decisión entre anclas y Ridge.

- Las ~150 películas de los pares se anotan con el mismo modelo, prompts y rúbrica que las 250, sin correcciones manuales. Se guardan aparte y no entran al entrenamiento.
- Se le aplica la misma métrica contra las mismas respuestas, por eje y global. Si le da el mismo puntaje a las dos películas de un par, cuenta como medio acierto.
- Sirve de referencia de hasta dónde puede llegar el Ridge. Un eje donde el LLM acierta poco tiene etiquetas flojas, aunque el Ridge las imite bien.

## Curva de aprendizaje

Responde si N = 250 alcanza.

- Con las mismas particiones externas `GroupKFold` (doc 3 §3.2), se entrena con 50, 100, 150 y todas las películas disponibles en cada partición (~200), tomando los subconjuntos al azar y repitiendo con varias semillas.
- Se reporta el ρ fuera de muestra (media y dispersión) para cada tamaño, por eje y global.
- Si la curva ya se aplanó, 250 alcanzan; si sigue subiendo con fuerza, conviene anotar otra tanda. No requiere anotaciones extra.

## Al auditar

- Mirar un eje por vez.
- En una parte de las filas, puntuar antes de ver el valor del LLM, para no quedar anclado.
- Si las correcciones van siempre al mismo eje y para el mismo lado, ajustar la rúbrica y volver a anotar en vez de arreglar fila por fila.
