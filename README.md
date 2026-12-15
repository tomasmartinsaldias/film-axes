# film-axes

**Motor de recomendación de películas B2B: ordena con señal colaborativa (SVD), familiaridad con el equipo y calibración por popularidad, y ubica al catálogo y a cada espectador en 7 ejes estéticos y narrativos para arrancar en frío, mostrar el perfil y explicar.**

> **Deadline: jueves 17/12/2026.** Sprint de 6 días: Día 1 = sábado 12/12.
> Antes de escribir código, leé [`AGENTS.md`](AGENTS.md) (cómo trabajamos) y tu parte de [`contracts.md`](contracts.md) (qué te toca entregar y en qué formato).

| Rol | Persona | Foco |
| --- | --- | --- |
| Rol 1 — Datos & Pipeline Offline | Franco | IMDb, MovieLens, TMDB y Wikipedia → catálogo base, KNN y splits de evaluación |
| Rol 2 — Modelado, 7 Ejes & Evaluación | Tomás | Calibración de ejes, motor (`ml/engine/`), arquetipos y benchmarks |
| Rol 3 — Backend, Copiloto LLM & Frontend | Ian | Contratos Pydantic, FastAPI, copiloto, Next.js, piloto y pitch |

---

## 1. Negocio en 1 minuto

*Detalle: [doc 1](<1. Resumen Ejecutivo y Negocio.md>).*

**El problema.** Las plataformas de streaming medianas y los VOD de cableoperadores pagan licencias por miles de títulos que nadie ve. Los recomendadores actuales tienen dos fallas:
- **Sesgo de popularidad:** empujan siempre el mismo canon y entierran la *long tail* (cine de nicho, clásicos, obras polarizantes).
- **Géneros planos:** *Star Wars*, *Stalker* y *Ex Machina* son "Ciencia Ficción", pero les gustan a espectadores muy distintos.

Resultado: el usuario recorre grillas sin encontrar nada, abandona la sesión y, a la larga, cancela (*churn*).

**La propuesta.** Una API **SaaS white-label** que proyecta el catálogo licenciado del cliente y a sus usuarios en **7 ejes interpretables** (en la línea de los tests *8values* / *12 Axes*):
- **Onboarding en ~30 s** para cualquier usuario nuevo: 6 a 10 duelos adaptativos "¿con cuál te quedás?" (*Cold Start*).
- **Import opcional de Letterboxd** para cinéfilos: ratings + reseñas → perfil preciso desde el primer segundo (*Warm Start*).
- **Explicaciones reales:** "te la recomendamos un 42% por Artificio y un 31% por Opacidad, porque te gustaron *X*, *Y* y *Z*".

**Clientes y KPIs.** Plataformas regionales y de nicho (Qubit, Filmin, festivales) y operadores VOD (Flow, Claro Video). Los KPIs son menos *churn* temprano, más uso del catálogo (*long-tail discovery*), más *watch-time* y más conversión *watchlist → play*. Se cobra por MAU y por volumen de llamadas.

**¿Por qué un agente propio y no uno externo?** Las plataformas grandes ya están cerrando su catálogo a agentes de terceros y armando el suyo: Mercado Libre bloqueó a los agentes de OpenAI, Anthropic y Perplexity y prueba su propio asistente de compras ([Xataka, 2026](https://www.xataka.com.mx/empresas-y-economia/mercado-libre-bloquea-a-agentes-inteligencia-artificial-que-realizan-compras-usuarios); [Letra P](https://www.letrap.com.ar/letrae/economia-digital/mercado-libre-bloquea-los-agentes-inteligencia-artificial-que-amenazan-la-crema-su-negocio-n5428746)), porque un agente externo no le deja perfilar al usuario ni mostrarle su oferta. Una plataforma de streaming mediana tiene el mismo incentivo pero no el equipo para construirlo. Le vendemos ese agente, sobre su catálogo y sus usuarios. Lo que no se copia está debajo del LLM: el scoring determinista, los 7 ejes y las explicaciones.

**¿Por qué no un LLM directo?** Es caro por consulta, lento, inventa títulos que no existen o que no están licenciados, y no es auditable. Acá la recomendación es **matemática determinista en milisegundos** y el LLM solo traduce pedidos en lenguaje natural a parámetros, sin poder proponer títulos por su cuenta.

---

## 2. Los 7 ejes

*Detalle y ejemplos por polo: [doc 2](<2. Modelo Teórico, Espacio Latente y Arquetipos.md>) §2.2. Claves y orden oficial en código: [`contracts.md`](contracts.md) §2.1 (en código el índice va de 0 a 6).*

Cada película (`m_j`) y cada usuario (`u`) es un vector de 7 números en `[-1, +1]`. Los polos son **igualmente válidos**: miden sensibilidad, no calidad. Un `0` es equilibrio o tensión entre los dos polos.

| # | Clave | `+1` | `−1` | Ejemplos `+1` / `−1` |
| --- | --- | --- | --- | --- |
| 1 | `artifice` | Artificio estético | Naturalismo observacional | *Vertigo* / *The Florida Project* |
| 2 | `myth` | Gravedad mítica / trascendencia | Materialismo / escepticismo | *The Seventh Seal* / *No Country for Old Men* |
| 3 | `traction` | Ingeniería narrativa | Deriva / atmósfera | *The Prestige* / *Paterson* |
| 4 | `opacity` | Sugerencia / opacidad | Claridad / dialéctica explícita | *Burning* / *12 Angry Men* |
| 5 | `catharsis` | Catarsis / pulso emocional | Contención / lucidez analítica | *The Elephant Man* / *Zodiac* |
| 6 | `ludic` | Lúdico / irónico | Solemnidad / gravedad | *In Bruges* / *Sicario* |
| 7 | `epic` | Escala épica / espectáculo | Escala íntima / de cámara | *Lawrence of Arabia* / *Before Sunset* |

Se exige que ningún par de ejes correlacione más de `|r| = 0.70` en el catálogo (para que no sean redundantes). Además, clusterizando usuarios reales de MovieLens en este espacio salen **8–12 arquetipos** de espectador, que se muestran en la tarjeta de perfil.

---

## 3. Datos que usamos y para qué

*Detalle: [doc 3](<3. Estrategia de Datos y Pipeline Offline.md>).*

| Fuente | Qué tomamos | Para qué |
| --- | --- | --- |
| **IMDb datasets** (TSV públicos) | Películas con `numVotes ≥ 5.000`, más las de directores conocidos, las bien puntuadas y una lista a mano (~36k; **solo se recomiendan las de 5.000 votos o más**, ~19.800), año, duración, géneros, directores, guionistas, rating y votos | Catálogo maestro. El `tconst` de IMDb es el ID de todo el sistema. El rating da el "piso técnico" del score |
| **MovieLens 32M** | `links.csv` (IMDb ↔ MovieLens ↔ TMDB), ~32M ratings de usuarios hasta 2023 | Señal colaborativa (KNN ítem-ítem), arquetipos de usuarios, prior Σ₀ del Cold Start y **evaluación offline** (2.000 usuarios hold-out) |
| **MovieLens Tag Genome** (de 25M) | 1.128 tags con relevancia continua (*surreal*, *bleak*, *satire*, *handheld camera*…), solo hasta 2019 | Features para calibrar los ejes (~60 tags). Las que no tienen (dos de cada tres en el catálogo) se imputan desde el texto y el grafo de equipo |
| **TMDB API** | Sinopsis, keywords, idioma, presupuesto, pósters, proveedores de streaming | Texto para los embeddings, filtros de inventario y *grounding* del copiloto |
| **Wikipedia** | Secciones *Plot*, *Themes* y *Reception*, más *Style* y *Cinematography* cuando el artículo las tiene (todas las de `numVotes ≥ 5.000`, primero las que no tienen Genome) | Capturar la puesta en escena y el estilo, clave para el eje de Artificio |
| **Gold Standard** (nuestro) | Dos tandas de 250 películas puntuadas en los 7 ejes por un LLM con rúbrica estricta; la primera, revisada a mano en parte | Entrenar la calibración de los ejes y probarla en películas que no influyeron en elegirla |
| **Export de Letterboxd** (del usuario) | `ratings`, `diary`, `reviews`, `watchlist` | Perfil *Warm Start*. Se procesa en RAM y se descarta: solo queda el vector de 7 números |
| **Sanity Profile Check (4 críticos)** | Notas y reseñas | Validación cualitativa: ¿el sistema separa sensibilidades opuestas? |

---

## 4. Cómo funciona (overview técnico)

*Diagrama completo: [doc 6](<6. Arquitectura y Funcionalidades de Producto.md>) §6.1.*

### 4.1 Offline: proyectar el catálogo en los 7 ejes (Roles 1 y 2)

Para cada película se arma un **Documento Descriptivo Unificado**: título, director, géneros, keywords, tags y resumen de trama/estilo. A partir de ahí, 3 capas:

1. **Embeddings + anclas:** se codifica el documento con `bge-large`. Se compara contra **14 textos ancla** (uno por polo) y se obtienen 7 diferencias polares.
2. **Features estructurales:** ~60 tags del Genome (imputados, cuando faltan, desde el texto y las películas que comparten dirección, guion, fotografía, montaje o música) y metadata (género, duración, presupuesto).
3. **Ridge regression** entrenado sobre el Gold Standard, con `GroupKFold` por director. Esto mapea las features a `m_j ∈ [-1,1]^7` y se aplica a las ~36k películas en segundos.

Objetivo de calidad: correlación de Spearman ρ ≥ 0.65 por eje y ≥ 0.72 de media, fuera de muestra. Salida: `catalog_7axes.parquet`, más `item_knn_top50.npz`, `archetypes_gmm.json`, etc.

### 4.2 Online: construir el vector del usuario `u` (Rol 2, *[doc 4](<4. Motor de Recomendación Híbrido.md>)*)

- **Warm Start (import de Letterboxd):** lo que define tu gusto es **dónde te desviás del consenso**. Para cada película se calcula el residuo `Δ_i` (tu nota vs. IMDb, ambos en Z-score). Se pondera por recencia y se promedian los `m_i`. Las reseñas se proyectan con MiniLM multilingüe (ONNX en CPU, calibrado a la escala del catálogo) y se fusionan con lo numérico.
- **Cold Start:** 6 a 10 duelos entre películas muy conocidas que difieren sobre todo en un eje. Cada respuesta (A, B o empate: *las dos* / *ninguna*) actualiza una normal `N(μ, Σ)` como en TrueSkill, y el próximo duelo es el más informativo.

### 4.3 Online: recomendar (*[doc 4](<4. Motor de Recomendación Híbrido.md>)* §4.3–4.4)

```
Score(u, j) = 0.80 · señal colaborativa    (SVD de 64 factores sobre MovieLens, D-144)
            + 0.30 · alineación en 7 ejes  (producto punto / 7)
            + 0.12 · piso técnico          (sigmoide del Z-score del rating bayesiano de IMDb)
            + 0.10 · familiaridad          (cuánto viste del equipo en 5 roles, D-135)
```

**Qué ordena y qué no.** Con estos pesos, el orden lo deciden sobre todo SVD, la familiaridad y la calibración final; los ejes casi no lo cambian. En la evaluación (D-144, D-149), el motor empata con SVD solo en el orden dentro de cada franja de popularidad y gana en calibración, en la explicación "por *X*" y en familiaridad. Los ejes quedan para lo que SVD no puede: el **arranque en frío** (duelos), el **mapa del perfil**, el **tono de las explicaciones** y las **películas sin MovieLens** (estrenos), donde el peso colaborativo pasa a los ejes.

Después, el carril principal se **calibra por popularidad** (la mezcla de lo que ves, D-136) y la salida va en **4 carriles** (más tu watchlist, si la importaste):
- **En tu Zona Óptima:** máxima afinidad, bajo riesgo.
- **Fuera de tu Radar:** menos votadas que las que solés ver, con preferencia por décadas y géneros que casi no viste, y alineadas con tu gusto.
- **Un Paso Afuera:** comparte dos cosas con vos, cambia al menos una y está bien calificada.
- **Estrenos para vos:** películas de 2023 en adelante, estén o no en MovieLens, ordenadas por popularidad dentro de su año, familiaridad con el equipo, calidad y SVD cuando existe; se explican con "Estreno 2025 · del director de *X*, que viste" (D-145, D-151).

### 4.4 Explicación (Rol 2) y copiloto (Rol 3) (*[doc 5](<5. Conversación y Explicabilidad.md>)*)

- **Explicación determinista, sin LLM:** "por *X*", las 3 películas que te gustaron que más aportan a la señal SVD, % de contribución por eje para el tono, y un aviso cuando la película se aparta del consenso.
- **Copiloto LLM acotado:** "hoy quiero algo corto y menos solemne" → el LLM devuelve **solo** un ajuste `δ` a los ejes y filtros en JSON. El motor recalcula con `clip(u + δ)` y el LLM redacta la justificación usando únicamente la ficha de TMDB. No puede inventar títulos.

### 4.5 Cómo lo validamos (*[doc 7](<7. Evaluación, Baselines y Validación.md>)*)

1. **Calidad de los ejes:** ρ fuera de muestra, correlaciones entre ejes, PCA.
2. **Offline vs. baselines** (popularidad, TF-IDF, SVD) sobre 2.000 usuarios hold-out de MovieLens: NDCG@10, novedad (*long tail*), diversidad y convergencia del Cold Start.
3. **Sanity Profile Check (4 críticos):** ¿los separa? ¿ubica sus favoritas en el top 3–5%?
4. **Piloto con 15–20 personas** (~5 con Letterboxd + ~10–15 por Cold Start): ¿se reconocen en su perfil? ¿quieren ver lo recomendado?

### 4.6 Stack

Python 3.11 · `polars` · `scikit-learn` · `sentence-transformers` · ONNX Runtime · DuckDB + Parquet · FastAPI + Pydantic v2 · Next.js + Tailwind + Recharts · LLM liviano (Gemini Flash-Lite / GPT-4o-mini) con *structured outputs*.

---

## 5. Mapa del repo y de los docs

```
contracts/      schemas Pydantic compartidos (Rol 3)
pipeline/       ingesta y enriquecimiento offline (Rol 1)
ml/             calibración offline, engine compartido y evaluación (Rol 2)
backend/        API FastAPI + copiloto (Rol 3)
frontend/       Next.js (Rol 3)
data/           raw, cache y eval (gitignored), curated (versionado), artifacts (Drive), mocks
reports/        métricas, figuras y resultados del piloto
tests/
```

| Doc | Para qué leerlo |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Flujo de Git (PRs chicos, merge por CI, auditoría por subagente) y reglas para agentes |
| [`contracts.md`](contracts.md) | Qué entrega cada rol, esquemas, API, Gates con fecha |
| [1. Negocio](<1. Resumen Ejecutivo y Negocio.md>) | Problema, propuesta, clientes, KPIs |
| [2. Modelo teórico](<2. Modelo Teórico, Espacio Latente y Arquetipos.md>) | Definición de los 7 ejes y arquetipos |
| [3. Datos y pipeline](<3. Estrategia de Datos y Pipeline Offline.md>) | Catálogo, enriquecimiento y calibración en 3 capas |
| [4. Motor](<4. Motor de Recomendación Híbrido.md>) | Warm/Cold Start, fórmula de scoring y carriles |
| [5. Conversación](<5. Conversación y Explicabilidad.md>) | Explicabilidad y copiloto LLM |
| [6. Arquitectura](<6. Arquitectura y Funcionalidades de Producto.md>) | Diagrama, funcionalidades y stack |
| [7. Evaluación](<7. Evaluación, Baselines y Validación.md>) | Métricas, baselines, críticos y piloto |
| [8. Plan](<8. Plan de Ejecución.md>) | Cronograma día por día y riesgos |
