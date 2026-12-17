# film-axes

**Un copiloto de cine que entiende de qué trata cada película a partir de datos, no de la memoria de un LLM.** Le pedís "algo sobre la culpa pero liviano", "como Zodiac pero más corto" o "desarmame Eyes Wide Shut" y responde solo con películas del catálogo. Cada una viene con un *por qué* que sale de un dato verificable: un tag temático, un pasaje de diálogo o lo que comparte con la película que nombraste.

> **Estado (17/12/2026).** El agente temático está en `main` y es lo que se muestra en la demo. La personalización con exports de Letterboxd se está sumando ahora. El recomendador original (7 ejes, duelos, carriles) quedó abandonado: ver [§7](#7-historia-qué-cambió-y-por-qué).
> Antes de escribir código, leé [`AGENTS.md`](AGENTS.md) (cómo trabajamos).

| Rol | Persona | Foco |
| --- | --- | --- |
| Rol 1 — Datos & Pipeline | Franco | IMDb, MovieLens, TMDB, Wikipedia y subtítulos → catálogo y artefactos |
| Rol 2 — Modelado & Evaluación | Tomás | Motor temático (`ml/engine/`), evaluación y agente |
| Rol 3 — Backend, LLM & Frontend | Ian | FastAPI, contratos, Next.js |

---

## 1. Para qué sirve

**Para quién.** Plataformas de streaming con un catálogo acotado: regionales, de cine de autor, de festivales, cineclubes y bibliotecas. Quieren un copiloto conversacional sobre **su** catálogo, que explique sus recomendaciones y no invente títulos.

**Qué tiene que un LLM con acceso al catálogo no tiene.** Restringir un LLM a una lista de títulos es fácil; lo que no es fácil es que entienda los temas de cada película sin depender de lo que recuerda de ella.

- **El *por qué* es auditable.** Sale de los tags temáticos con su percentil real, de pasajes de subtítulos o de lo que una película comparte con otra. Si no hay dato, no hay afirmación.
- **Entiende pedidos que una búsqueda semántica no resuelve:** "como X pero más íntimo", "sobre el duelo pero sin golpes bajos", "de menos de 90 minutos", "de Wes Anderson que no sean las más famosas".
- **Funciona con un modelo chico y barato** (Gemini Flash-Lite). La comprensión temática la ponen los datos; el LLM conversa, elige herramientas y redacta.
- **Filtros exactos:** actor, director, saga, productora, duración, año y género salen de los datos, no del LLM.

**El diferencial que se suma: personalización.** Con el export de Letterboxd del usuario, el mismo copiloto ordena por su gusto: "algo sobre la culpa" deja de ser igual para todos.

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
| **Export de Letterboxd** (del usuario) | Ratings, diario, watchlist | Personalización (en curso). Se procesa en memoria y no se guarda |

---

## 4. Cómo funciona

```
usuario ──► agente (Gemini Flash-Lite, function calling)
              │
              ├─ find_tags(conceptos) ──► tags reales del genome + keywords TMDB, con ejemplos
              │                            (y lecturas si el concepto es ambiguo)
              ├─ search_catalog(...)  ──► motor temático (ml/engine/thematic.py)
              │                            RRF ponderado de canales + filtros exactos
              ├─ film_dossier(título) ──► firma temática, trama, pasajes, vecinas
              └─ get_film_details(...)
              ▼
         respuesta en castellano: cada película con un dato que la justifica
```

**El motor temático** (`ml/engine/thematic.py`) combina con *Reciprocal Rank Fusion* ponderada:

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

El plan original (docs `1.` a `8.`) era un **recomendador** que proyectaba películas y usuarios en 7 ejes estéticos, con duelos de *cold start*, carriles ("Zona Óptima", "Fuera de tu Radar") y un copiloto que solo ajustaba esos ejes. En la evaluación, el orden lo decidía casi todo la señal colaborativa (SVD) y los ejes casi no lo cambiaban; con pocos datos por usuario no había señal suficiente.

El 17/12 se decidió centrar la entrega en el agente temático, que se apoya en datos ricos que ya estaban en disco (genome, subtítulos, Wikipedia, reseñas). El detalle de cada decisión está en [`decisiones.md`](decisiones.md). Los docs `1.` a `8.` quedan como registro del plan original.

---

## 8. Límites conocidos

- **Licencias.** MovieLens (incluido el Tag Genome) e IMDb son para uso no comercial o de investigación, y los subtítulos también tienen restricciones. Un producto comercial necesitaría licenciar esos datos o generar sus propios tags; las imputaciones desde trama y subtítulos que ya usamos para las películas sin genome son un camino.
- **Genome hasta 2019.** Las películas posteriores dependen de tags imputados, keywords, trama y subtítulos.
- **El modelo chico decide antes de buscar.** Si traduce una palabra ambigua a una sola lectura ("ilusión" → magia), las otras lecturas no llegan a las herramientas.
- **Evaluación chica.** 13 consultas prerregistradas; los pesos son orientativos.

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
| Docs `1.` a `8.` | Plan original del recomendador (histórico) |
