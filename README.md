# film-axes

**Un copiloto de cine que entiende de qué trata cada película a partir de datos, no de la memoria de un LLM.** Le pedís "algo sobre la culpa pero liviano", "como Zodiac pero más corto" o "desarmame Eyes Wide Shut" y responde solo con películas del catálogo. Cada una viene con un *por qué* que sale de un dato verificable: un tag temático, un pasaje de diálogo o lo que comparte con la película que nombraste.

> **Estado (18/12/2026).** `main` incluye el copiloto temático, importación y análisis de exports de Letterboxd, retrato por etapas, carriles personalizados y explicaciones por película. El primer recomendador de 7 ejes y sus duelos de cold start ya no son el flujo activo; el cold start actual es el onboarding por categorías y películas ancla. Ver [§7](#7-historia-qué-cambió-y-por-qué).
> Antes de escribir código, leé [`AGENTS.md`](AGENTS.md) (cómo trabajamos).

| Rol | Persona | Foco |
| --- | --- | --- |
| Rol 1 — Datos & Pipeline | Franco | IMDb, MovieLens, TMDB, Wikipedia y subtítulos → catálogo y artefactos; ajustes de herramientas y reglas del agente |
| Rol 2 — Modelado & Evaluación | Tomás | Análisis de Letterboxd y motor temático: mapeo de conceptos a tags del Genome y búsqueda con evidencia |
| Rol 3 — Backend, LLM & Frontend | Ian | FastAPI, contratos y Next.js; onboarding guiado para cold start |

---

## 1. Para qué sirve

**Para quién.** Plataformas de streaming con un catálogo acotado: regionales, de cine de autor, de festivales, cineclubes y bibliotecas. Quieren un copiloto conversacional sobre **su** catálogo, que explique sus recomendaciones y no invente títulos.

**Qué tiene que un LLM con acceso al catálogo no tiene.** Restringir un LLM a una lista de títulos es fácil; lo que no es fácil es que entienda los temas de cada película sin depender de lo que recuerda de ella.

- **El *por qué* es auditable.** Sale de los tags temáticos con su percentil real, de pasajes de subtítulos o de lo que una película comparte con otra. Si no hay dato, no hay afirmación.
- **Entiende pedidos que una búsqueda semántica no resuelve:** "como X pero más íntimo", "sobre el duelo pero sin golpes bajos", "de menos de 90 minutos", "de Wes Anderson que no sean las más famosas".
- **Funciona con un modelo chico y barato** (Gemini Flash-Lite). La comprensión temática la ponen los datos; el LLM conversa, elige herramientas y redacta.
- **Filtros exactos:** actor, director, saga, productora, duración, año y género salen de los datos, no del LLM.

**Personalización.** La persona puede importar su export de Letterboxd. El producto arma un retrato con evidencia de sus películas, genera carriles para explorar y permite que el copiloto use rasgos del perfil cuando la consulta es abierta. Una búsqueda temática concreta sigue guiándose por lo que pidió la persona.

**También serviría para** el equipo editorial de una plataforma: armar colecciones temáticas ("películas sobre dobles e identidad") o ver qué temas le faltan al catálogo antes de comprar derechos.

---

## 2. Qué puede hacer el agente

| Pedido | Qué hace |
| --- | --- |
| Por tema o trama: "una película sobre alguien que vuelve a su pueblo y no reconoce a nadie" | Traduce el pedido a tags temáticos reales (`find_tags`) y busca combinando temas, texto, tono y trama |
| "Como X pero más Y" | Toma la firma temática de X, junta sus vecinas y las reordena por lo que pediste de más |
| Desarmar una película | `film_dossier`: temas, trama, pasajes de diálogo y películas parecidas, todo de datos |
| Filtros duros | Actor, director, saga, productora, duración, año, género, "que no sean las más conocidas" |
| Palabras ambiguas (#182) | Si los datos muestran que un concepto tiene varias lecturas, busca con la más coherente y ofrece las otras |
| Explorar sin historial (cold start) | Onboarding por categorías y películas ancla; consolida temas y propone carriles explicables sin exigir un perfil previo |
| Importar Letterboxd | Analiza gustos y elecciones por separado, favoritos y rechazos, cambios entre etapas, sorpresas, relación con el consenso, hábitos, watchlist, equipo y palabras de reseñas |
| Recomendaciones personalizadas | Construye carriles desde rasgos actuales del retrato (temas elegidos, watchlist afín, equipo y un género menos visto); permite preguntar por películas y recibir razones basadas en datos |
| “¿A cuál de las mías se parece?” | Compara una película con todo lo visto y devuelve las más parecidas; considera el historial importado cuando está disponible |

Ejemplo real: *"Algo como Blade Runner pero más íntimo"* → Her, Robot & Frank, Code 46, Moon, Arrival. Cada una con los tags que comparte con Blade Runner según el genome.

---

## 3. Datos y para qué se usa cada uno

| Fuente | Qué tomamos | Para qué |
| --- | --- | --- |
| **IMDb** (TSV públicos) | ~36k películas; se recomiendan las de ≥ 5.000 votos (~19.800). Año, duración, géneros, equipo, rating | Catálogo y filtros. El `tconst` es el ID de todo el sistema |
| **MovieLens Tag Genome** | Relevancia de 1.116 tags temáticos (*surreal*, *bleak*, *guilt*…) por película | El canal temático principal. En las películas sin genome se imputa, pero el *por qué* visible solo usa genome real |
| **MovieLens ratings** | Factorización SVD de 64 factores | "Le gustó a la misma gente": vecinos de público |
| **TMDB** | Sinopsis, keywords (82% de cobertura), productoras, pósters | Trama, filtros y un puente de keywords → tags para las películas sin genome |
| **Wikipedia** | Trama, temas, recepción | Documento descriptivo de cada película (canal de trama y léxico) |
| **Subtítulos** | Diálogos | Pasajes citables que ilustran un tema ("la frase donde se ve la culpa") |
| **Reseñas de Rotten Tomatoes** | Embeddings agregados por película | Canal de tono: cómo se siente la película |
| **Export de Letterboxd** (del usuario) | Ratings, diario, reseñas, watchlist, likes y vistas | Retrato individual, cambios por etapas y personalización. El parser prepara el historial en memoria; el perfil de la aplicación se mantiene en el cliente |

---

## 4. Cómo funciona

```
usuario ──► agente (Gemini Flash-Lite, function calling)
              │
              ├─ find_tags ─────────────► tags reales del genome y pistas de lectura
              ├─ search_catalog ────────► búsqueda temática, por trama, tono o similitud + filtros
              ├─ film_dossier ──────────► firma temática, trama, pasajes y películas vecinas
              ├─ get_film_details ──────► ficha y coincidencias de título
              ├─ viewer_profile ────────► hechos detallados del retrato (si hay perfil)
              ├─ fit_check ─────────────► ajuste de una película al perfil y vistas parecidas
              ├─ log_watched_film ──────► registra una vista declarada en la sesión
              └─ save_user_memory ──────► guarda una preferencia duradera en la sesión
              ▼
         respuesta en castellano: cada película con un dato que la justifica
```

Las nueve herramientas no están siempre habilitadas a la vez: `viewer_profile` requiere un perfil importado; `fit_check`, un perfil o películas vistas. `recommend_for_user` ya no se ofrece al agente. El onboarding y los carriles personalizados son flujos de la aplicación aparte.

### Retrato de Letterboxd

El import convierte el ZIP de Letterboxd en historial y hechos explicables, no en una nota global ni en un vector único de gusto. Uno de sus objetivos es **descubrir tendencias y conocer mejor al usuario** a partir de lo que ve, puntúa y escribe. Distingue **qué elige ver** de **qué puntúa alto**, calibra las estrellas dentro de su escala y, cuando hay suficiente historial fechado, detecta una etapa actual y cambios respecto de etapas anteriores. El retrato puede incluir extremos, cambios de hábitos y de catálogo, afinidades temáticas, películas inesperadas para su patrón, diferencias frente al consenso de IMDb, maratones, watchlist, personas del equipo y vocabulario de reseñas. Cada afirmación apunta a películas que la sostienen; hechos tentativos se presentan como preguntas.

La vista Retrato muestra la línea de tiempo y compara períodos. Los carriles de Explorar se derivan de señales firmes y actuales; no requieren una llamada al LLM. Al abrir una película, “¿Por qué esta?” consulta al agente a demanda. El perfil resumido puede dar contexto a una recomendación abierta, mientras que la consulta concreta conserva prioridad. El retrato completo y sus límites estadísticos están documentados en [`ESTADISTICAS_LETTERBOXD.md`](ESTADISTICAS_LETTERBOXD.md).

### Herramientas del agente

| Herramienta | Para qué sirve |
| --- | --- |
| `find_tags` | Encuentra etiquetas temáticas medidas y lecturas posibles para conceptos |
| `search_catalog` | Combina tema, trama, tono, similitud, filtros y, cuando corresponde, perfil |
| `film_dossier` | Reúne evidencia temática, trama, pasajes de subtítulos y vecinas de una película |
| `get_film_details` | Devuelve ficha, reparto y dirección para un título |
| `viewer_profile` | Consulta secciones detalladas del retrato Letterboxd; solo con perfil |
| `fit_check` | Evalúa encaje con el perfil, historial visto, favoritos, watchlist y películas parecidas |
| `log_watched_film` | Registra en el perfil de la sesión una película que la persona dice haber visto |
| `save_user_memory` | Conserva preferencias expresadas para futuras respuestas de la sesión |

La disponibilidad y el esquema de cada función se definen en [`backend/copilot_tools.py`](backend/copilot_tools.py). El agente solo puede recomendar títulos que le devuelven las herramientas.

**El motor de búsqueda** (`ml/engine/thematic.py`) combina con *Reciprocal Rank Fusion* ponderada:

| Canal | Qué mide | Peso |
| --- | --- | --- |
| Temas | Tags del genome pedidos (z-scores) | 1 |
| Léxico | TF-IDF sobre el documento de la película | 1 |
| Tono | Embeddings de reseñas | 1 |
| Keywords | Keywords TMDB pedidas (#182) | 1 |
| Público | SVD (para "como X") | 0,7 |
| Trama | MiniLM sobre el documento de la película | 0,5 |

Reglas que sostienen la confianza en el *por qué*:
- Un tag se muestra como evidencia solo si la película está en el **percentil ≥ 95** de ese tag entre las películas con genome real.
- Los valores imputados ordenan, pero nunca se muestran como evidencia.
- El LLM no puede proponer títulos: solo comenta lo que devolvieron las herramientas.

**Robustez:** reintentos con backoff ante errores 429/5xx; si el LLM falla después de una búsqueda, responde igual con las películas encontradas; los parámetros mal escritos se corrigen o se informan.

---

## 5. Cómo se evaluó

Los números salen de `ml/eval/` y están en `reports/`.

- **Búsqueda temática** (`ml/eval/eval_thematic.py`): 13 consultas prerregistradas, con placebo de tags al azar. En las consultas ciegas, la búsqueda combinada dio **2,43 aciertos en el top 10 (MRR 0,66)** contra 1,71 (0,57) del camino anterior y 0,24 del placebo.
- **Recuperar una película desde una reseña** ([`reports/eval_auto_channels.md`](reports/eval_auto_channels.md)): 600 reseñas, pool de 19.768 películas. La fusión de canales encuentra la película en el top 10 el **20%** de las veces (azar: 0,1%). Esa eval fijó los pesos.
- **Variantes de la consulta del canal de trama** ([`reports/eval_plot_variants.md`](reports/eval_plot_variants.md)): sinopsis hipotética (HyDE), literal y mezclas empatan en la búsqueda combinada; los tags del genome hacen el trabajo.

Con 13 consultas las diferencias chicas no significan nada. Falta un set ciego más grande antes de seguir ajustando pesos.

---

## 6. Cómo correrlo

Requisitos: Python 3.11 o más, Node, los artefactos en `data/artifacts/` (van por Drive o el Dataset de Hugging Face, ver [`DEPLOY.md`](DEPLOY.md)) y una `GEMINI_API_KEY`.

```bash
pip install -e .
cp .env.example .env      # completar GEMINI_API_KEY y DATA_DIR=data/artifacts
python -m uvicorn backend.app:app --port 8000
cd frontend && npm install && npm run dev
```

En Windows, `run_platform.bat` levanta las dos cosas. El agente responde en `POST /copilot/agent` (y `/copilot/agent/stream`). Sin artefactos reales, `DATA_DIR=data/mocks` alcanza para desarrollar.

Tests: `pytest tests/`.

---

## 7. Historia: qué cambió y por qué

El plan original (docs `1.` a `8.`) era un **recomendador** que proyectaba películas y usuarios en 7 ejes estéticos, con duelos de *cold start* y carriles como “Zona Óptima” y “Fuera de tu Radar”. Esa versión dejó de ser el flujo de producto: la señal colaborativa (SVD) dominaba el orden y los ejes aportaban poco. El código y las evaluaciones históricas permanecen como referencia.

El 17/12 se decidió centrar la entrega en el agente temático y, desde entonces, se incorporó el retrato de Letterboxd. El onboarding actual reduce el cold start con categorías y películas ancla; si se importa Letterboxd, el perfil habilita carriles personalizados y más contexto para el agente. No confundir esto con el sistema antiguo de duelos bayesianos de 7 ejes. Las decisiones están en [`decisiones.md`](decisiones.md); los docs `1.` a `8.` quedan como registro del plan original.

---

## 8. Límites conocidos

- **Licencias.** MovieLens (incluido el Tag Genome) e IMDb son para uso no comercial o de investigación, y los subtítulos también tienen restricciones. Un producto comercial necesitaría licenciar esos datos o generar sus propios tags; las imputaciones desde trama y subtítulos que ya usamos para las películas sin genome son un camino.
- **Genome hasta 2019.** Las películas posteriores dependen de tags imputados, keywords, trama y subtítulos.
- **El modelo chico decide antes de buscar.** Si traduce una palabra ambigua a una sola lectura ("ilusión" → magia), las otras lecturas no llegan a las herramientas.
- **Evaluación temática chica.** 13 consultas prerregistradas; sus pesos son orientativos.
- **Retrato Letterboxd.** Solo hay ocho exports reales para la evaluación actual. No está medido todavía si las personas sienten que el retrato las describe bien; algunos umbrales exploratorios y la cobertura incompleta del genome limitan las conclusiones.

---

## 9. Mapa del repo

```
ml/engine/      motor: thematic.py (búsqueda), keyword_bridge.py, subs_passages.py, catalog.py
ml/eval/        evaluaciones; resultados en reports/
backend/        FastAPI; copilot.py (agente) y copilot_tools.py (herramientas)
contracts/      esquemas Pydantic compartidos
pipeline/       ingesta y enriquecimiento offline
frontend/       Next.js
data/           artifacts (Drive/HF), curated y mocks versionados; raw, cache y eval fuera de git
tests/
```

| Doc | Para qué |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | Flujo de Git y reglas para agentes |
| [`decisiones.md`](decisiones.md) | Qué se decidió y por qué |
| [`contracts.md`](contracts.md) | Esquemas y API |
| [`DEPLOY.md`](DEPLOY.md) | Deploy gratuito (Vercel + Hugging Face + Turso) |
| [`ESTADISTICAS_LETTERBOXD.md`](ESTADISTICAS_LETTERBOXD.md) | Métodos, mínimos, validación y límites del retrato |
| [`legacy/`](legacy/) | Plan original del recomendador (histórico) |
