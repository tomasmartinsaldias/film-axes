# Estadísticas del análisis de Letterboxd

Explicación técnica del retrato del espectador: qué problema resuelve, qué se calcula, con qué método y con qué límites.

Describe el código de `origin/main` en `cd52097` (18/12/2026). Las referencias `D-NNN` apuntan a [`decisiones.md`](decisiones.md). Si un link a código o una decisión reciente no aparece, actualizá tu copia local de `main`.

---

## 1. Problema y objetivo

**Objetivo:** a partir del export de Letterboxd de una persona, describir cómo ve cine: qué le gusta, qué elige ver, cómo cambió, en qué se aparta del consenso y de qué escribe. Cada afirmación tiene que venir con las películas que la sostienen.

No es un recomendador ni asigna un vector de gustos. Es un **paquete de hechos con evidencia** (`ViewerEvidence`) que después se redacta.

**Por qué no alcanza con promedios y conteos:**

| Problema | Ejemplo | Cómo se resuelve |
| --- | --- | --- |
| Cada persona usa la escala de estrellas a su manera | Un 3,5 puede ser alto para una y bajo para otra | Rangos y percentiles dentro de las notas propias |
| Ver algo no es que te guste | Ver mucho terror no dice que lo puntúes bien | "Qué elige" y "qué le gusta" se miden por separado |
| Las muestras son chicas | Entre decenas y cientos de películas | Mínimos por hecho, bootstrap, permutaciones |
| Se prueban muchas cosas a la vez | 25 componentes, cientos de personas del equipo | Corrección de Benjamini-Hochberg |
| Hay variables que confunden | Parece gusto y es consenso, época o una franquicia | Controles, bootstrap por franquicia, líneas de base igualadas |
| El gusto cambia | Lo de hace cuatro años no describe el hoy | Corte de etapas y "etapa actual" |

**Principio general:** cada persona se compara **contra sí misma** o contra el catálogo, nunca contra otros usuarios. Si no hay datos suficientes, el hecho no se emite o sale como `*.insufficient`.

```
export .zip -> parser -> historial + watchlist
                              |
                              v
                 corte de etapas (E2) -> inicio de la etapa actual
                              |
                              v
            hechos E0..E11, cada uno con sus películas
                              |
                              v
        retrato por plantilla + arquetipo redactado por un LLM
```

---

## 2. Datos de entrada

### 2.1 El export

[`letterboxd_parser.py`](ml/engine/letterboxd_parser.py) lee `watched.csv`, `ratings.csv`, `diary.csv`, `reviews.csv`, `watchlist.csv` y `likes/films.csv`.

- **Cruce con el catálogo:** título normalizado y año exacto; si falla, año ± 1. Ante empate gana el título principal y después el más votado. Lo que no cruza queda fuera y se cuenta.
- **Nota:** 0,5 a 5 estrellas. Vale la actual (`ratings.csv`).
- **Corazón:** presencia en `likes/films.csv`.
- **Rewatch:** el tilde del diario, o 2 o más entradas de la misma película.
- **Fecha:** solo la **fecha del diario** (`Watched Date`) ubica una película en el tiempo. La fecha de carga suele ser una carga masiva: entre 20 % y 75 % de cada export, hasta unas 150 películas en un día (D-233).
- Se guarda **una sola fecha** por película (la última), así que una vuelta a ver borra la anterior.

### 2.2 Atributos de las películas

- Año, duración, idioma original, votos y promedio de IMDb.
- Colección de TMDB (franquicia).
- Equipo: director, guion, fotografía, montaje y música.
- **Tag Genome de MovieLens:** puntaje de relevancia de cada etiqueta por película. Solo se usan filas **reales**; las imputadas quedan afuera.

### 2.3 Componentes del genoma

Las etiquetas están muy correlacionadas, así que se reducen con un **PCA de 25 componentes**, ajustado una sola vez sobre las películas del catálogo con genoma real (no por usuario).

```
Zc = Z - media            (películas x etiquetas)
V  = 25 autovectores principales de cov(Zc)
S  = Zc · V               (puntaje de cada película en cada componente)
```

El signo de cada componente se fija para que la etiqueta de mayor carga sea positiva. Cada componente tiene dos polos, que se nombran con sus etiquetas de mayor y menor carga. Los usan el gusto (§8.1), la elección (§8.3) y la watchlist (§13).

---

## 3. Herramientas estadísticas comunes

- **Percentil por rango medio.** Posición de un valor entre los propios, de 0 a 1; los empates comparten posición.
- **Correlación de Spearman.** Correlación entre rangos. Mide si dos cosas suben juntas sin suponer que la relación es lineal.
- **Bootstrap.** Se remuestrea con reposición (500 a 1.000 veces) y se toman los percentiles 2,5 y 97,5 como intervalo de 95 %. Si el intervalo de una diferencia no incluye 0, se la considera significativa.
- **Bootstrap por franquicia.** La unidad que se remuestrea es la franquicia entera, para que ocho películas de una saga no cuenten como ocho datos independientes.
- **Permutación.** Se mezclan al azar las etiquetas (notas o fechas) muchas veces y se mira cuán seguido el azar da un efecto igual o mayor: `p = (1 + aciertos del azar) / (1 + permutaciones)`.
- **Benjamini-Hochberg (BH).** Al probar muchas hipótesis, controla la proporción esperada de falsos descubrimientos. El valor corregido es `q`.
- **Placebo.** Se corre el mismo procedimiento sobre datos mezclados para ver cuánto "encuentra" cuando no hay nada.
- **Encogimiento.** Un efecto basado en pocos datos se acerca a 0: `suma / (n + 3)`.

---

## 4. Calibración

La palabra cubre dos cosas distintas.

### 4.1 Calibración de la persona (E1): cómo usa la escala

Para la etapa actual y la anterior se calcula:

- cantidad de películas y de notas;
- media, mediana y desvío;
- histograma de medias estrellas;
- proporción sin nota y proporción con corazón.

Si hay 20 notas o más en **cada** etapa, se calcula la diferencia de medias con intervalo bootstrap (`E1.calibration.shift`).

En el resto del sistema la calibración se **neutraliza** usando posiciones relativas:

```
clave = (rango de la nota, corazón)      el corazón solo desempata notas iguales
y     = percentil de esa clave DENTRO de su etapa   (actual / anterior / sin fecha)
```

Calcularlo dentro de cada etapa evita que un cambio en la forma de puntuar se lea como cambio de gusto. Una película con corazón y sin nota toma la mediana de las notas con corazón del grupo (o el percentil 75 si no hay).

### 4.2 Calibración del método: cómo se fijaron los umbrales

- Varias reglas se **prerregistraron** antes de correrlas sobre datos reales (D-237, D-244, D-250, D-257).
- Se probaron con **datos sintéticos** (potencia y falsos positivos) y con **placebos** sobre los exports.
- Algunos umbrales se cambiaron **después de ver los datos** y son exploratorios: 20 películas y 0,15 en el acuerdo por etapa (D-249), los niveles *probable* y *hint* del equipo (D-253) y *probable* de la watchlist (D-259).

---

## 5. Corte de etapas (E2)

[`cut.py`](ml/engine/viewer_evidence/cut.py). D-234.

**Pregunta:** ¿hay un momento en que la persona cambió?

### 5.1 La serie

Las películas con fecha de diario se ordenan por fecha. El índice de la serie es **la película número i**, no el mes, porque el ritmo de carga varía mucho.

| Grupo | Indicador | Definición |
| --- | --- | --- |
| Gusto | `rating` | nota |
| Gusto | `release_year` | año de estreno |
| Gusto | `vote_percentile` | percentil de log(votos) entre sus películas |
| Hábito | `review_length` | `log(1 + caracteres de la reseña)` |
| Hábito | `rewatch` | 0 o 1 |
| Hábito | `rated` | si tiene nota, 0 o 1 |

Cada indicador se estandariza (z) y se usa solo si está presente en al menos 50 % y no es constante.

### 5.2 Detección: PELT

PELT (Killick et al., 2012) encuentra la segmentación óptima que minimiza:

```
suma sobre tramos de [ error cuadrático respecto de la media del tramo ] + penalidad por tramo

penalidad = 2 · (nº de indicadores) · log(n)
tramo mínimo = 40 películas        (se necesitan 80 o más en total)
```

Gusto y hábito se segmentan **por separado**: juntos, los cambios de hábito (empezar a reseñar) armaban los cortes y diluían los de gusto.

### 5.3 Aceptación

Un corte candidato se acepta si cumple las dos condiciones:

1. **Acuerdo:** al menos 2 indicadores del grupo, segmentados cada uno por su cuenta, marcan un cambio a ±20 películas. La nota solo vota si hay notas en la mitad o más de cada lado.
2. **Placebo por bloques:** p < 0,05 con 200 permutaciones de **bloques de 10 películas**. El estadístico es la mejor ganancia posible en cualquier punto de corte del tramo, así que haber elegido el punto queda contemplado. Se permuta por bloques porque el diario tiene rachas (maratones, festivales): con ruido autocorrelacionado, permutar película por película rechazaba 29 de 40 series sin corte; por bloques, 2 de 40.

### 5.4 Resultado

- La **etapa actual** empieza en el último corte de **gusto** aceptado.
- Los cortes de hábito se informan como hechos ("dejó de puntuar") y no mueven la etapa.
- Sin corte de gusto, la etapa actual son los **últimos 18 meses**.
- El hecho muestra las 5 películas de antes y las 5 de después del corte.

En la prueba con 20 series sin corte no hubo ninguna aceptación falsa.

---

## 6. Extremos (E3)

Sobre la etapa actual, con 10 notas o más:

- **Favoritas:** nota **mayor** que la mediana de la etapa; hasta 8.
- **Rechazos:** nota **menor** que la mediana; hasta 5.

Orden: nota; ante empate, primero las que tienen corazón, después las reseñadas y después las más recientes.

Es descriptivo, sin prueba estadística.

---

## 7. Deriva: qué cambió entre etapas

### 7.1 Atributos de lo visto (E4.drift)

Compara la etapa actual (10 o más) con la anterior (20 o más):

| Atributo | Estadístico |
| --- | --- |
| Década (`<1960`, `1960-79`, `1980-99`, `2000-09`, `2010-19`, `>=2020`) | proporción por tramo |
| Idioma inglés | proporción |
| Franquicia | proporción |
| Popularidad (percentil de votos) | mediana |
| Duración | mediana |

Para cada uno: `diferencia = actual - anterior`, con intervalo bootstrap de 95 % (cada etapa remuestreada por separado). Se informa como cambio solo si el intervalo excluye 0. **No hay corrección por las varias comparaciones** de este bloque.

### 7.2 Otras señales de deriva

- **Nota promedio:** `E1.calibration.shift` (§4.1).
- **Acuerdo con IMDb por etapa:** §10.3.

### 7.3 Vista por épocas (D-262)

La pestaña Retrato arma además una línea de tiempo por año y, si hay corte, un retrato de "antes" y otro "desde el corte" con las mismas funciones, cada uno solo con las películas de su ventana para que no haya fugas. Con la máquina del tiempo (`as_of`) se recorta el historial a una fecha, incluido el corte.

---

## 8. Qué le gusta

Se separan tres preguntas:

| Pregunta | Hecho | Compara |
| --- | --- | --- |
| Entre lo que ve, ¿qué puntúa más? | E5.taste | sus notas altas contra bajas |
| ¿Con qué personas del equipo puntúa distinto? | E11 | sus películas contra su propio promedio |
| ¿Qué elige ver? | E4.choice y E5.choice | sus películas contra el catálogo |

### 8.1 Gusto (E5.taste)

[`taste.py`](ml/engine/viewer_evidence/taste.py). D-236, D-238.

**Variable objetivo:** `y`, el percentil de (nota, corazón) de §4.1.

**Alcance:** las películas con nota o corazón y genoma real de la etapa actual. Si son menos de 60, todo el historial, rankeado por grupo. Con menos de 60 en total no hay hecho.

**Paso 1: filtro por componente.**
- Spearman entre `y` y cada uno de los 25 componentes.
- p por permutación de `y`, **una distribución nula por componente**, 2.000 permutaciones.
- BH a q ≤ 0,10.

**Paso 2: confirmación con controles.**
- Regresión Ridge de `y` sobre los componentes que sobrevivieron y los controles: percentil del promedio IMDb, década y duración.
- El parámetro de regularización se elige por validación dejando una afuera (fórmula cerrada).
- Intervalo por bootstrap **por franquicia** (500 réplicas).

**Se reporta una faceta** solo si el coeficiente tiene el mismo signo que la correlación y su intervalo excluye 0.

- `r > 0`: puntúa más alto el polo positivo del componente.
- `r < 0`: puntúa más bajo ese polo.

Los ejemplos salen del cuartil alto de `y` (o del bajo) con mayor puntaje en el componente.

**Placebo:** 20 mezclas de `y`; se informa cuántas producen alguna faceta.

**Por qué Spearman:** antes se comparaba el cuartil superior contra el resto. Con notas repetidas y muchos corazones ese "cuartil" juntaba hasta 48 % de las películas. En simulación, Spearman ganó entre 11 y 18,5 puntos de potencia con falsos positivos ≤ 12 %.

**Alternativa descartada:** componentes sobre keywords de TMDB. Cubrían más películas, pero se reproducían peor entre mitades del historial en 7 de 7 exports (D-239).

### 8.2 Personas del equipo (E11)

[`crew.py`](ml/engine/viewer_evidence/crew.py). D-250 a D-254.

Usa el mismo `y` y no exige genoma.

**1. Puerta: ¿el equipo predice sus notas?**
- Se arma un grafo entre sus películas según el equipo compartido (director 1,0; guion 0,7; fotografía 0,5; montaje 0,4; música 0,3).
- Cada nota se predice con el promedio ponderado de sus vecinas, en validación cruzada de 5 particiones agrupadas por franquicia, 3 repeticiones.
- Se mide el Spearman entre esa predicción y lo que los controles (IMDb, década, duración) **no** explican.
- Tiene que dar p < 0,05 contra 100 permutaciones. Si no, no se reporta a nadie.

**2. Candidatos:** 3 o más películas, de 2 o más franquicias o películas sueltas.

**3. Efecto encogido:**
```
efecto = suma(y - 0,5) / (n + 3)
```

**4. Significancia:** 2.000 permutaciones y BH.

**5. Consistencia:** al menos 2/3 de sus películas del mismo lado de la mediana.

**Niveles:**

| Nivel | Condición | Redacción |
| --- | --- | --- |
| firm | q ≤ 0,10 y \|efecto\| ≥ 0,15 | afirmación |
| probable | q ≤ 0,35 y \|efecto\| ≥ 0,15 | "parece que", se pregunta |
| hint | p ≤ 0,10 (sin corregir) y \|efecto\| ≥ 0,10; máximo 8 | "parece que", se pregunta |

Si el 50 % o más de las películas de una persona son de una franquicia, se nombra la franquicia: la señal puede ser de la saga y no de la persona.

La puerta la pasaron 3 de 8 exports.

### 8.3 Elección: qué elige ver

**E4.choice (atributos simples).** Los atributos de §7.1 de la etapa actual contra el catálogo con 1.000 votos o más y el mismo rango de años (percentiles 5 a 95 de lo visto), con bootstrap sobre las películas de la persona.

**E5.choice (temas).** [`choice.py`](ml/engine/viewer_evidence/choice.py). D-240, D-241.

No mira notas. El riesgo es que "ve cosas populares y recientes" aparezca como preferencia temática, así que la línea de base se **repondera**:

1. El catálogo se divide en celdas de decil de popularidad × período (8 períodos).
2. Cada celda pesa lo que pesa en las películas de la persona. Las propias se excluyen de la base.
3. Por componente:
```
d = (media de la persona - media ponderada de la base) / desvío ponderado de la base
```
4. Intervalo por bootstrap por franquicia (1.000), p normal a partir del error estándar bootstrap, BH q ≤ 0,10.
5. Se reporta si |d| ≥ 0,3, el intervalo excluye 0 y q pasa; hasta 4 componentes. Mínimo 60 películas.

Con espectadores al azar de 43 películas, la regla sin BH daba al menos un falso el 50 % de las veces. Con BH y 60 películas, el 6 %.

---

## 9. Sorpresas (E6)

**Pregunta:** ¿qué películas puntuó muy distinto de lo que su propio patrón predecía?

Usa el Ridge del paso 2 de §8.1. Cada película se predice **sin haber usado su nota** (residuo dejando una afuera):

```
residuo = y - predicción sin esa película
z       = residuo / desvío de los residuos
```

- Se reportan las de |z| ≥ 1,5, hasta 5 "más de lo esperado" y 5 "menos".
- Solo existe si hubo al menos una faceta de gusto: sin modelo no hay expectativa.
- En el retrato se omite si más de la mitad de esas películas ya figuran en extremos o consenso.

**Límite:** los componentes del modelo se eligieron con todas las películas, incluida la que se predice, así que "dejar una afuera" es algo optimista.

---

## 10. Desviación del consenso (E7)

Sobre películas puntuadas con **5.000 votos o más** en IMDb.

### 10.1 Cuánto se aparta en cada película

No se restan estrellas contra el promedio de IMDb, porque son escalas distintas. Se hace un **mapeo por cuantiles**:

1. Percentil de la película según IMDb, entre las que la persona vio.
2. `esperada` = la nota de la persona en ese mismo percentil de su distribución.
3. `brecha = nota propia - esperada`.

Ejemplo: si por IMDb una película está en el percentil 80 de lo que vio, y su percentil 80 de notas es 4,0, se espera un 4,0. Si puso 2,5, la brecha es -1,5.

Se reportan hasta 5 con brecha ≥ +1 estrella y 5 con brecha ≤ -1. Requiere 8 películas.

### 10.2 Acuerdo general

Spearman entre sus notas y el promedio IMDb, con intervalo bootstrap. Es informativo.

### 10.3 Acuerdo por etapa (D-249)

El mismo Spearman para la etapa actual, la anterior y las sin fecha (20 películas o más cada una). El cambio se declara significativo si el intervalo de la diferencia excluye 0 **y** |cambio| ≥ 0,15.

---

## 11. Obsesiones (E8)

Conteos sobre todo el historial, sin prueba estadística:

- **Relecturas:** películas marcadas como rewatch.
- **Maratones:** 3 o más películas del mismo director o franquicia en una ventana de 30 días. Las ventanas no se encadenan; hasta 10.

El retrato habla **solo de las de la etapa actual** (D-256). Una maratón que comparte 50 % o más de sus películas con otra ya listada se descarta.

---

## 12. Palabras de las reseñas (E9)

[`review_words.py`](ml/engine/review_words.py). Sin LLM ni embeddings.

**Pregunta:** ¿qué palabras usa más que la gente cuando una película le gusta mucho?

### 12.1 Qué textos entran

- **Películas amadas:** nota ≥ máximo entre 4,5 y su percentil 80, o con corazón.
- Reseñas de los últimos 36 meses si hay 15 o más; si no, todas.
- Se exigen 15 reseñas amadas de 100 caracteres o más. Ese filtro habilita el hecho y elige las citas, pero el conteo usa todas (D-260).
- El idioma (español o inglés) es el mayoritario.

### 12.2 Limpieza

- Minúsculas, sin tildes (se conserva la ñ), sin HTML ni links, palabras de 4 letras o más, sin *stopwords*.
- Plurales y sufijos se agrupan (`fold`); se muestra la forma que más usa.
- Se descartan las palabras que están en la sinopsis, keywords o título **de esa película**, para que no gane la trama.
- Se descartan nombres propios (elenco, directores, títulos) que aparecen mayormente en mayúscula a mitad de oración.

### 12.3 Puntaje: log-odds con prior de Dirichlet

Cada película cuenta **una vez** por palabra (D-247), y la palabra tiene que aparecer en 3 películas o más.

El fondo de comparación son reseñas de críticos y de otros exports, excluyendo las propias.

```
prior_w = (objetivo_w + fondo_w) / 2
delta_w = logit_suavizado(objetivo_w) - logit_suavizado(fondo_w)
z_w     = delta_w / raíz( 1/(objetivo_w + prior_w) + 1/(fondo_w + prior_w) )
```

(Monroe et al., 2008.) El prior evita que una palabra rara gane por puro azar.

**Segundo contraste:** con 10 o más reseñas no amadas propias, la palabra además tiene que ser más frecuente en las amadas que en esas.

Salen hasta 12 palabras (mínimo 8) y hasta 3 citas con al menos 2 de ellas.

**Límite:** `z` se usa para ordenar, sin umbral de significancia. Los mínimos se eligieron mirando exports reales; es una decisión de producto, no un resultado validado.

---

## 13. Watchlist (E10)

[`watchlist.py`](ml/engine/viewer_evidence/watchlist.py) y `_e10` en [`base.py`](ml/engine/viewer_evidence/base.py).

**Límite de origen:** el export solo tiene lo que **sigue** en la watchlist; lo que se sacó no está.

### 13.1 Altas recientes (descriptivo)

Con 30 o más altas en los últimos 12 meses: proporción por década y año mediano, recientes contra anteriores.

### 13.2 "Madrigueras" (descriptivo)

Cuenta las altas hechas entre 0 y 3 días después de ver una película que comparte franquicia, director o guionista. **No se compara contra el azar.**

### 13.3 Tipo de película que agrega (D-257, D-259)

**Pregunta:** ¿ahora agrega otro tipo de película que antes?

1. Cada alta se ubica en los 25 componentes del genoma.
2. Se quita el efecto de la época y la popularidad: regresión de cada componente sobre la década y `log(votos)` más su cuadrado; se trabaja con los residuos.
3. `d = (media recientes - media anteriores) / desvío de los residuos`.
4. Permutación **por día de alta** (2.000): las altas de un mismo día se mueven juntas, porque se cargan en tandas.
5. BH sobre los 25 componentes.

| Nivel | Condición |
| --- | --- |
| firm | q ≤ 0,10 y \|d\| ≥ 0,15 |
| probable | 0,10 < q ≤ 0,20 y \|d\| ≥ 0,15 |

- **Placebo:** 200 corridas con las fechas mezcladas. Si más del 10 % encuentra algo, el hecho se marca como evidencia débil.
- **Control de etiqueta:** si menos de 3 de las 5 películas de ejemplo tienen alguna de las etiquetas principales del componente, se nombra solo con las películas.

---

## 14. De los hechos al retrato

[`viewer_portrait.py`](ml/engine/viewer_portrait.py). D-255, D-258.

- El retrato es **determinista**: una plantilla convierte hechos en ítems (facetas, rechazos, elecciones, puntos ciegos, deriva y vocabulario) con sus películas.
- Lo firme va antes que lo tentativo; lo tentativo se redacta como pregunta.
- Nunca dice "no te gusta" ni compara con otras personas.
- Un LLM hace **solo dos cosas**: definir un arquetipo libre a partir de la evidencia firme y nombrar los componentes E5. Si cita un id, una película o un título ajeno a lo que recibió, se descarta y queda la plantilla.

---

## 15. Validación y límites

**Lo que está respaldado:**

- El control de falsos positivos del corte, el gusto, la elección, el equipo y la watchlist se midió con placebos o datos sintéticos.
- Las comparaciones entre métodos se hicieron con reglas fijadas antes.

**Lo que no:**

- **No está medido si el retrato es correcto** según la propia persona. La prueba a ciegas figura como pendiente en las notas del proyecto.
- Hay solo 8 exports reales: los resultados no se generalizan.
- La corrección por comparaciones múltiples es **por bloque**, no sobre el retrato entero. E4 no tiene corrección.
- Los niveles *probable* y *hint* y algunos umbrales son posteriores a ver los datos.
- El genoma real no cubre todo el catálogo, así que las películas nuevas o poco vistas pesan menos en gusto, elección y watchlist.
- "Significativo" no significa "grande" ni "causal": son asociaciones dentro del historial de una persona.

---

## 16. Resumen de mínimos y umbrales

| Análisis | Mínimo de datos | Criterio |
| --- | --- | --- |
| E1 cambio de nota | 20 notas por etapa | IC 95 % excluye 0 |
| E2 corte | 80 películas fechadas | 2 indicadores ±20 y p < 0,05 |
| E3 extremos | 10 notas | sobre o bajo la mediana |
| E4 deriva | 10 actuales, 20 anteriores | IC 95 % excluye 0 |
| E5 gusto | 60 con genoma | q ≤ 0,10 y IC del Ridge excluye 0 |
| E5 elección | 60 con genoma | \|d\| ≥ 0,3, q ≤ 0,10, IC excluye 0 |
| E6 sorpresas | al menos una faceta | \|z\| ≥ 1,5 |
| E7 consenso | 8 (20 por etapa) | brecha ≥ 1 estrella |
| E8 maratones | 3 películas en 30 días | conteo |
| E9 palabras | 15 reseñas amadas largas | 3 películas por palabra, log-odds > 0 |
| E10 tipo | 30 altas recientes | \|d\| ≥ 0,15, q ≤ 0,10 / 0,20 |
| E11 equipo | 60 películas; 3 por persona | puerta p < 0,05 y niveles de §8.2 |

(E0 es el resumen de conteos: historial, notas, reseñas y regla de etapa.)
