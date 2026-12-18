# Contratos entre Roles — film-axes

> **Qué es este documento:** la fuente de verdad de las **interfaces** entre los 3 roles: qué artefacto entrega cada uno, con qué esquema, en qué ruta, a quién y en qué día.
> **Qué no es:** la justificación del diseño. El *porqué* está en los docs 1–8; acá se cita la sección (ej. §4.3 = `legacy/4. Motor de Recomendación Híbrido.md`, sección 4.3).
>
> **Idea central (§8.1):** lo marcado 🔒 se acuerda el Día 1 para que los tres puedan trabajar en paralelo contra mocks. El código vive en `contracts/schemas.py` y `data/mocks/`. Si algo necesita cambiar, se cambia: ver la [§9](#9-protocolo-de-cambios).

---

## 1. Roles y ownership

| Rol | Persona | Carpetas propias | Dueño de |
| --- | --- | --- | --- |
| **Rol 1 — Data Engineering & Pipeline Offline** | Franco | `pipeline/`, `data/raw/`, `data/cache/`, `data/eval/`, `data/curated/critics_profiles/` | Ingesta IMDb/MovieLens/TMDB/Wikipedia, `catalog_base`, Tag Genome, `item_knn_top50`, `title_lookup`, splits hold-out, datos de críticos |
| **Rol 2 — Modelado, Calibración de 7 Ejes & Evaluación** | Tomás | `ml/` (offline, **engine**, eval), `data/curated/anchors_14.yaml`, `gold_standard_250.csv` | Anclas, Gold Standard, `catalog_7axes`, Σ₀, banco de duelos, arquetipos, ONNX, **todo `ml/engine/`** (perfil de usuario, scoring, MMR, explicación), benchmarks |
| **Rol 3 — Backend, Copiloto LLM, Frontend & Demo** | Ian | `contracts/`, `backend/`, `frontend/` | Schemas Pydantic, mocks, FastAPI, copiloto LLM, Next.js, piloto, pitch |

Tests: cada rol escribe los de su código. `tests/test_math_bounds.py` es del Rol 2 y `tests/test_letterboxd_zip.py` del Rol 2, con fixtures que aporta el Rol 3.

### Lectura mínima por rol

| Rol | Leer sí o sí | Leer por encima |
| --- | --- | --- |
| Rol 1 (Franco) | §3.1, §3.2 Capa 2, §6.1, §7.2 (hold-out), §8 | §2.2, §4.3 (cómo se usa el KNN) |
| Rol 2 (Tomás) | §2, §3.2, §4 completo, §5.1, §7 | §6.1 |
| Rol 3 (Ian) | §5.2, §6, §7.4, §1 (pitch), §4.4 (carriles) | §4.1–4.3 (para saber qué te devuelve el engine) |

---

## 2. Convenciones globales 🔒

### 2.1 Ejes: orden y claves

Todo vector de 7 dimensiones (`m_j`, `u`, `δ`, contribuciones) usa **siempre este orden**, `float32`, en `[-1, 1]`:

| # | Clave | Polo `+1` | Polo `-1` |
| --- | --- | --- | --- |
| 0 | `artifice` | Artificio / Formalismo | Naturalismo Observacional |
| 1 | `myth` | Gravedad Mítica / Trascendencia | Materialismo / Escepticismo |
| 2 | `traction` | Ingeniería / Tracción Narrativa | Deriva / Atmósfera |
| 3 | `opacity` | Sugerencia / Opacidad | Claridad / Dialéctica Explícita |
| 4 | `catharsis` | Catarsis / Pulso Emocional | Contención / Lucidez Analítica |
| 5 | `ludic` | Lúdico / Irónico | Solemnidad / Gravedad |
| 6 | `epic` | Escala Épica / Espectáculo | Escala Íntima / Cámara |

- En Parquet: una columna por eje, con el nombre `ax_<clave>` (ej. `ax_artifice`).
- En JSON/Python: lista o `np.ndarray` de shape `(7,)` en este orden. La constante `AXES` vive en `contracts/schemas.py` y nadie la redefine.

### 2.2 Identificadores y escalas

- **ID canónico de película: `tconst` de IMDb** (`str`, ej. `"tt0111161"`). Toda tabla, endpoint y mock lo usa como clave primaria. `movie_id` (MovieLens) y `tmdb_id` pueden ser nulos y nunca se usan como clave de join entre roles.
- Ratings de usuario en `[0.5, 5.0]` (Letterboxd). IMDb `average_rating` en `[1, 10]`.

### 2.3 Rutas

Siguen el árbol del repo. Los archivos marcados con ➕ **no figuraban en el árbol original**: hacen falta para cerrar los handoffs y se agregan.

```
data/raw/                      # Rol 1 · gitignored
data/cache/                    # Rol 1 · gitignored
data/curated/                  # versionado en Git
  anchors_14.yaml              # Rol 2
  gold_standard_250.csv        # Rol 2
  catalog_extra.csv            # ➕ Rol 2 (películas sumadas al catálogo a mano)
  critics_profiles/<slug>/     # Rol 1 · Sanity Profile Check (4 críticos)
  public_profiles/             # ➕ Rol 1 · Public Profiles (directores S&S 2022 y famosos Fameboxd para modo lúdico)
data/artifacts/                # gitignored · se comparten por Drive
  catalog_base.parquet         # ➕ Rol 1 (intermedio: metadata + documento unificado)
  genome_pre2019.parquet       # ➕ Rol 1
  genome_tags.csv              # ➕ Rol 1
  title_lookup.parquet         # ➕ Rol 1 (matching del import de Letterboxd)
  item_knn_top50.npz           # Rol 1
  item_knn_index.json          # ➕ Rol 1 (ya no lo usa el motor: D-144)
  svd_item_factors.npz         # ➕ Rol 2 (SVD 64, señal colaborativa w₂: D-144)
  svd_item_index.json          # ➕ Rol 2
  subs_tfidf_svd64.npz         # ➕ Rol 2 · opcional: similitud de diálogo en off_radar, D-165/D-166
  catalog_7axes.parquet        # Rol 2
  axes_report.json             # ➕ Rol 2
  sigma0.npy                   # ➕ Rol 2
  pop_mean.npy                 # ➕ Rol 2
  review_background.json       # ➕ Rol 2 (fondo de palabras de reseñas, D-134; sin él, review_voice = null)
  cold_start_bank.parquet      # Rol 2
  archetypes_gmm.json          # Rol 2
  models/                      # ➕ Rol 2 (ONNX + tokenizer MiniLM)
  minilm_calibrator.json       # ➕ Rol 2 (Ridge de MiniLM a los 7 ejes)
  doc_minilm.npy               # ➕ Rol 2 (doc_text codificado con MiniLM: filtro por tema)
  genome_full.npz              # ➕ Rol 2 · opcional: 1.128 tags del Genome (D-179/D-183; solo se cargan los curados)
data/mocks/                    # Rol 3 · mismos nombres y esquemas que data/artifacts/
data/eval/                     # ➕ Rol 1 · gitignored (splits hold-out)
reports/                       # ➕ Rol 2 (benchmarks, figuras) + Rol 3 (pilot.csv)
```

- La API lee de `DATA_DIR` (variable de entorno): `data/mocks` o `data/artifacts`.
- Cuando regenerás un artefacto que comparte otro rol, avisá en el grupo.

---

## 3. Mapa de handoffs

```
Día 1   Rol 3 ─► todos   contracts/schemas.py + data/mocks/
        Rol 2 ─► todos   anchors_14.yaml
        Rol 1 ─► Rol 2   catalog_base v0 (IMDb + links)
Día 2   Rol 1 ─► Rol 2   catalog_base v1 (+TMDB/Wiki, documento unificado)
        Rol 2 ─► Rol 3   gold_standard_250.csv (para mocks realistas)
Día 3   Rol 1 ─► Rol 2   genome_pre2019, title_lookup, eval/ml_ratings_train
        Rol 1 ─► Rol 2   item_knn_top50 (lo consumía ml/engine/hybrid_scorer hasta D-144; hoy SVD, ver svd_item_factors)
        Rol 2 ─► Rol 3   catalog_7axes + axes_report (Gate 3)
Día 4   Rol 1 ─► Rol 2   critics_profiles/*
        Rol 1 ─► Rol 2   eval/profile, eval/future, holdout_users
        Rol 2 ─► Rol 3   ml/engine/ completo + sigma0, pop_mean, cold_start_bank, archetypes, models/, minilm_calibrator, doc_minilm
                         → Rol 3 cambia DATA_DIR a data/artifacts (Gate 4)
Día 5   Rol 3 ─► Rol 2   reports/pilot.csv
        Rol 2 ─► Rol 3   reports/benchmarks.json (para el pitch)
```

---

## 4. Contratos de artefactos

Formato de cada ficha: **dueño → consumidor · día de entrega · referencia**.

### 4.1 Entregables del Rol 1 (Franco)

#### `data/artifacts/catalog_base.parquet` 🔒 ➕
**Rol 1 → Rol 2 · v0 Día 1 (IMDb + links), v1 Día 2 (+TMDB/Wiki), final Día 3 · §3.1** — sale de `pipeline/01` a `03`

Una fila por película (`titleType` `movie` o `tvMovie`, sin contenido adulto, `numVotes >= 5000`; o `numVotes >= 100` si su director tiene 3 o más películas de 5.000 votos; o `numVotes >= 2500` con `averageRating >= 7.0`; o si está en `data/curated/catalog_extra.csv`; ~36k filas al 12/12).

| Columna | Tipo | Null | Notas |
| --- | --- | --- | --- |
| `tconst` | str | no | PK |
| `movie_id` | int32 | sí | MovieLens; nulo si no está en 32M (p. ej., estrenos post-2023) |
| `tmdb_id` | int32 | sí | |
| `title` / `original_title` | str | no | |
| `year` | int16 | no | |
| `runtime_minutes` | int16 | sí | |
| `genres` | list[str] | no | hasta 3, IMDb |
| `director_ids` / `director_names` | list[str] | no | `nm…` y nombres, mismo orden |
| `writer_ids` | list[str] | no | |
| `average_rating` | float32 | no | IMDb |
| `num_votes` | int32 | no | |
| `imdb_z` | float32 | no | Z-score del rating bayesiano ponderado sobre el catálogo (entrada de σ(·) en §4.3) |
| `num_votes_quartile` | int8 | no | 1–4 dentro del catálogo (cuartil de votos) |
| `original_language` | str | sí | TMDB |
| `budget_usd_adj` | float32 | sí | ajustado por inflación |
| `cast_size` | int16 | sí | |
| `overview` | str | sí | TMDB (lo usa el grounding del copiloto, §5.2) |
| `tmdb_keywords` | list[str] | no | puede ser lista vacía |
| `poster_path` | str | sí | ruta TMDB (`/abc.jpg`) |
| `providers` | list[str] | no | streaming providers TMDB (filtro de inventario) |
| `has_genome` / `has_wiki` | bool | no | |
| `doc_text` | str | no | **Documento Descriptivo Unificado** (formato §3.1) |

Invariantes: `tconst` único; `doc_text` no vacío; `has_genome ⇒ movie_id no nulo`.

#### `data/artifacts/genome_pre2019.parquet` + `genome_tags.csv` ➕
**Rol 1 → Rol 2 · Día 3 · §3.2 Capa 2**

- Parquet *wide*: `tconst` + una columna `g_<tagId>` (float32, `[0,1]`) por cada uno de los 1.128 tags. Solo las filas con `has_genome == True`.
- `genome_tags.csv`: `tag_id,tag`. La selección de los ~60 tags la hace el **Rol 2** (`ml/offline/genome_imputer.py`).

#### `data/artifacts/item_knn_top50.npz` + `item_knn_index.json`
**Rol 1 → Rol 2 (`hybrid_scorer`, eval) · Día 3 · §4.3 término w₂, §7.2** — sale de `pipeline/04_build_item_knn.py`

- `scipy.sparse.csr_matrix` de shape `(N, N)`, con a lo sumo 50 valores no nulos por fila, **ya normalizados a `[-1, 1]` con `tanh`**.
- `item_knn_index.json`: lista de `tconst`; la posición `i` corresponde a la fila/columna `i`.
- Solo incluye películas con `movie_id`. **Se calcula excluyendo a los 2.000 usuarios hold-out.** Tamaño < 50 MB.
- Desde D-144 el motor no lo usa (la señal colaborativa es SVD); queda para la evaluación.

#### `data/artifacts/svd_item_factors.npz` + `svd_item_index.json` ➕
**Rol 2 (`hybrid_scorer`, explicación) · D-144 · §4.3 término w₂** — sale de `ml/offline/build_svd_factors.py`

- `svd_item_factors.npz`: clave `V`, `float32` de shape `(películas con notas, 64)`: factores de PureSVD de `eval/ml_ratings_train` (notas crudas, `randomized_svd` con 4 iteraciones y semilla 42, el mismo procedimiento evaluado en D-143).
- `svd_item_index.json`: lista de `tconst` alineada con las filas de `V`.
- **Excluye a los 2.000 usuarios hold-out** (sale de `ml_ratings_train`). Pesa unos 7 MB. Si falta, `load_catalog` avisa con un *warning*, la señal colaborativa queda en `None` y w₂ pasa a los ejes (configuración no evaluada).

#### `data/artifacts/title_lookup.parquet` ➕
**Rol 1 → Rol 2 (`letterboxd_parser`, críticos) · Día 3**

El export de Letterboxd trae `Name` + `Year`, no `tconst`. Este archivo hace la traducción.

| `title_norm` (str: minúsculas, sin acentos; los apóstrofos se borran y el resto de la puntuación pasa a espacio, con espacios colapsados: `ml.engine.copilot_session.normalize_title`) | `year` (int16) | `tconst` (str) | `source` (`primary`/`original`/`aka`) |

Regla de matching: exacto `title_norm` + `year` → si no aparece, `year ± 1` → si no, se descarta como *unmatched*. Si varias coinciden, gana `primary`, después `original` y después `aka`; a igualdad, la de más `num_votes`.

#### `data/eval/` ➕
**Rol 1 → Rol 2 · Día 3 (`ml_ratings_train`), Día 4 (resto) · §7.2** — el split se hace en `pipeline/01_ingest_imdb_ml.py`

| Archivo | Contenido |
| --- | --- |
| `holdout_users.parquet` | `user_id` — 2.000 usuarios con ≥ 80 ratings |
| `ml_ratings_train.parquet` | ratings de MovieLens 32M **sin** los hold-out: `user_id, movie_id, tconst, rating, timestamp`. Lo usan Σ₀, el GMM y el baseline SVD |
| `profile.parquet` | 80% del historial de cada hold-out (mismas columnas) |
| `future.parquet` | 20% restante |

Partición **temporal por usuario** (el 20% más reciente va a `future`). Solo se incluyen ratings cuyo `tconst` está en el catálogo.

#### `data/curated/critics_profiles/<slug>/` — *Sanity Profile Check*
**Rol 1 → Rol 2 · Día 4 · §7.3**

4 críticos del **Sanity Profile Check** (antes llamados "críticos públicos" en los docs), con **el mismo formato que una exportación de Letterboxd**, para que pasen por el mismo `letterboxd_parser`:
- `ratings.csv`: `Date,Name,Year,Letterboxd URI,Rating`, con `Rating` **ya normalizado a `[0.5, 5]`** (equivale a `[1,10]` tras `R' = 2R`).
- `reviews.csv`: `Date,Name,Year,Letterboxd URI,Rating,Review`.
- `favorites.csv`: `Name,Year,tconst`. Es el hold-out: **no debe aparecer en `ratings.csv`**.
- `meta.json`: `{slug, name, sensibility, source_urls[]}`.

#### `data/curated/public_profiles/` ➕ — *Public Profiles* (modo lúdico)
**Rol 1 → Rol 2 / Rol 3 · modo lúdico (compararse con gente conocida)**

No reemplaza a `critics_profiles/<slug>/` (el **Sanity Profile Check** de 4 críticos de §7.3). El nombre **Public Profiles** queda reservado exclusivamente para este juego lúdico de comparación en dos pools separados:
- **Directores (`sight_and_sound_2022_directors.parquet`):** votos binarios (~10 películas favoritas por director) de la encuesta *Sight & Sound* 2022. Se proyectan por separado usando la vara del **director promedio** (`dir_mean` en lugar de `pop_mean`) para distribuirlos en el espacio y responder *"¿a qué director te parecés?"*.
- **Celebridades / personas públicas (`fameboxd_people.parquet` + `fameboxd_entries.parquet`):** perfiles públicos de Letterboxd (Fameboxd, escala `[0.5, 5.0]`), **excluyendo a quienes ya aparecen en Sight & Sound 2022** para mantener ambos pools disjuntos. Se proyectan con la misma tubería estándar (`user_from_history` contra `pop_mean`) para responder *"¿a qué celebridad te parecés?"*.
- `sanitization_report.json`: métricas de cobertura y auditoría de títulos recuperados.
- **Imágenes de personalidades (Rol 3):** si este modo lúdico se expone en la UI, el **Rol 3** se encarga de obtener y servir las imágenes/avatares de las celebridades, directores y críticos mostrados en las tarjetas de comparación.

### 4.2 Entregables del Rol 2 (Tomás)

#### `data/curated/anchors_14.yaml` 🔒
**Rol 2 → Rol 1 (contexto), Rol 3 (etiquetas UI), `ml/` · Día 1 · §3.2 Capa 1, §4.1.3**

```yaml
version: 1.0.0
axes:
  artifice:
    pos: {label: "Artificio Estético", en: "…", es: "…"}
    neg: {label: "Naturalismo Observacional", en: "…", es: "…"}
  # … las 7 claves de §2.1
```
Los textos no nombran películas. Los `label` son los que muestra la UI en las barras divergentes.

#### `data/curated/gold_standard_250.csv`
**Rol 2 → Rol 3 (mocks realistas) · Día 2 · §3.2 Capa 3**

`tconst,title,year,stratum,ax_artifice,…,ax_epic,notes` — N = 250.

#### `data/artifacts/catalog_7axes.parquet` 🔒 (esquema) — **artefacto central**
**Rol 2 → Rol 3, Rol 1 · Día 3 (Gate 3) · §3.2, §6.1** — sale de `ml/offline/train_axes_ridge.py`

Es **un superconjunto de `catalog_base`** (todas sus columnas menos `doc_text`) más:

| Columna | Tipo | Notas |
| --- | --- | --- |
| `ax_artifice` … `ax_epic` | float32 | `[-1, 1]`, `0.0` = equilibrio entre polos. Salida Ridge estirada alrededor de la media de las etiquetas, sin centrar por catálogo (o anclas solas calibradas en un eje, doc 7 §7.1) · doc 3 §3.2 |
| `polarization` | float32 | `‖m‖₂ / √7` ∈ `[0, 1]` (término w₄, §4.3) |
| `axes_source` | str | `genome` \| `imputed` (régimen pre/post-2019) |

Invariantes (las verifica `ml/offline/audit_geometry.py` antes de publicar): sin nulos en los ejes; `|r_ab| < 0.70` entre pares; ρ OOF ≥ 0.65 por eje y media ≥ 0.72.

#### `data/artifacts/axes_report.json` ➕
**Rol 2 → todos (evidencia del Gate 3) · Día 3 · §7.1**

`{per_axis: {artifice: {rho, rmse, rho_imputed}, …}, rho_mean, corr_matrix: [[7×7]], pca_explained_variance: [7], imputation_r2}`

#### `data/artifacts/sigma0.npy` ➕
**Rol 2 → `ml/engine/cold_start_bayes` · Día 4 · §4.2**

Matriz de covarianza poblacional 7×7 `float64`, calculada **sin los usuarios hold-out**: covarianza de los `u` que `user_from_history` le da a cada usuario de `ml_ratings_train` con 10 o más calificaciones (`ml/offline/cluster_archetypes.py`, D-101).

#### `data/artifacts/pop_mean.npy` ➕
**Rol 2 → `ml/engine/letterboxd_parser` · Día 4 · doc 4 §4.1**

Sale de `ml/offline/cluster_archetypes.py`, igual que `sigma0.npy`. Vector `(7,)` `float32`: promedio de `m` sobre las calificaciones de `ml_ratings_train` (**sin los usuarios hold-out**). Es el punto de comparación de la señal de elección. En los mocks va en ceros. Si el archivo falta, `Catalog.pop_mean = None`, β = 0 y un import sin contraste responde `not_enough_signal`: ceros no sería neutro.

#### `data/artifacts/cold_start_bank.parquet`
**Rol 2 → `ml/engine` · Día 3 preliminar, Día 4 final · §4.2**

| `pair_id` (str) | `target_axis` (str, clave §2.1) | `tconst_a` | `tconst_b` | `separation` (float, > 1.2) | `off_axis_dist` (float) |

Ambas películas con `num_votes >= 100000` y con `average_rating` a no más de 0,5 entre sí (doc 4 §4.2). Al menos 4 pares por eje, para que la selección adaptativa tenga opciones y haya reemplazos cuando el usuario salta un duelo (§5).

#### `data/artifacts/archetypes_gmm.json`
**Rol 2 → Rol 3 · Día 4 · §2.3, §6.2.2** — sale de `ml/offline/cluster_archetypes.py`

```json
{
  "version": "1.0.0",
  "k": 10,
  "archetypes": [
    {"id": "a3", "name": "…", "description": "…", "weight": 0.12,
     "mean": [7 floats], "cov": [[7×7]], "exemplar_tconsts": ["tt…"]}
  ],
  "critics": [{"slug": "…", "name": "…", "u": [7 floats]}]
}
```

Campo opcional en cada arquetipo: `"coldstart": {"weight", "mean", "cov"}`, la distribución de los resultados de duelos de sus usuarios (simulados con `cold_start_bank`). `profile_view` la usa cuando `user.source == "coldstart"`; si falta, usa la mezcla de historiales. Hay que regenerarla si cambia el banco o el modelo de los duelos (D-103).

#### `data/artifacts/models/` ➕
**Rol 2 → `ml/engine/text_encoder_onnx` · Día 4 · §4.1.3, §6.3**

- `review_encoder.onnx` (exportación int8 de `paraphrase-multilingual-MiniLM-L12-v2`; **multilingüe**, para que las reseñas en español proyecten bien) + `tokenizer/`

#### `data/artifacts/minilm_calibrator.json` ➕
**Rol 2 → `ml/engine/text_encoder_onnx` · Día 4 · §4.1.3** — sale de `ml/offline/calibrate_minilm.py`

Un Ridge por eje lee los 7 ejes del embedding MiniLM de un texto (D-113). Se entrena sobre el `doc_text` de las 500 puntuadas (D-74), con los mismos tags filtrados que en los ejes (D-75). `r2` y `spearman` son fuera de fold, agrupados por director.

```json
{"version": "2.0.0", "method": "ridge",
 "axes": {"artifice": {"coef": [384 floats], "intercept": 0.0}, "…": {}}, "clip": [-1, 1],
 "fit": {"artifice": {"r2": 0.0, "spearman": 0.0}}, "n": 500}
```
En línea: `p_k = clip(coef_k · x + intercept_k, -1, 1)`, con `x` el embedding de la reseña cortada a 3 trozos de 126 tokens (D-114), antes de promediar en `u_texto`.

#### `data/artifacts/doc_minilm.npy` ➕
**Rol 2 → `ml/engine` · Día 4 · doc 5 §5.2** — sale de `ml/offline/encode_docs.py`

Shape `(N, 384)`, `float16`, normalizado L2, filas en el orden de `catalog_7axes`. Es el `doc_text` de cada película, sin los tags de valoración (D-75), codificado con el mismo MiniLM de `models/`; los textos largos van en trozos promediados (D-110) (~28 MB). Sirve para el filtro por tema (`Filters.theme`): como el encoder es multilingüe, un pedido en castellano encuentra películas descritas en inglés.

#### `data/artifacts/subs_tfidf_svd64.npz` ➕ (opcional)
**Rol 2 (`reranker_explainer._off_radar`) · D-165/D-166** — exportado por `ml/offline/build_subs_svd.py` (`export_subs_artifact`)

Copia compacta en `float16` ya normalizada L2 (~3.5–4.5 MB) con claves `tconsts`, `vectors` `(N, 64)` y `has_sub` `(bool)`. Si falta (ej. `data/mocks/`), `load_catalog` deja `Catalog.subs` en ceros silenciosamente y `_off_radar` reparte su peso (`0,25`) proporcionalmente entre `base` y `svd`.

#### `reports/benchmarks.json` + `reports/figures/`
**Rol 2 → Rol 3 (pitch) · Día 5 · §7.2, §7.3** — sale de `ml/eval/*`

`{models: {hybrid|popularity|tfidf|svd|hybrid_no_axes|axes_only|svd7|genres: {ndcg10_highres, novelty10, ild10}}, coldstart_rmse_by_step: {adaptive: [10], fixed: [10]}, coldstart_pilot: {n, sign_agreement, cosine, rmse}, critics: {slug: {recall50, mean_rank_pct}}}`

Claves de `models` (doc 7 §7.2): `hybrid` es el motor completo; `popularity`, `tfidf` y `svd` son los *baselines*; las otras cuatro miden cuánto aportan los ejes: `hybrid_no_axes` (híbrido sin ejes), `axes_only` (solo ejes), `svd7` (SVD de 7 factores) y `genres` (solo géneros). `coldstart_pilot` y `critics` van en `null` mientras no se midan. El detalle (intervalos, segunda relevancia, variantes) está en `reports/benchmarks_detail.json` y el ajuste, en `reports/tuning.json`.

### 4.3 Entregables del Rol 3 (Ian)

#### `contracts/schemas.py` + `data/mocks/` 🔒
**Rol 3 → todos · Día 1 (Gate 1) · §8.1**

- `schemas.py` implementa exactamente los modelos de la [§6](#6-contrato-de-la-api-http) más `AXES`.
- `data/mocks/` replica **con el mismo esquema y los mismos nombres de archivo** que `data/artifacts/`: `catalog_7axes.parquet` (~300 películas), `title_lookup.parquet`, `archetypes_gmm.json`, `cold_start_bank.parquet`, `sigma0.npy`, `pop_mean.npy`, `minilm_calibrator.json` (con `a=1, b=0`) y `review_background.json` (conteos inventados, sin texto de reseñas). Así, pasar a los datos reales es solo cambiar `DATA_DIR`.

#### `reports/pilot.csv` ➕
**Rol 3 → Rol 2 · Día 5 · §7.4**

`participant_id,mode(import|coldstart),face_validity(1-5),archetype_ok(bool),lane,tconst,want_to_watch(bool)`. Sin PII.

`reports/pilot_vectors.csv`: `participant_id,source(coldstart|import),artifice,myth,traction,opacity,catharsis,ludic,epic`. Para los participantes con Letterboxd, una fila por cada camino (§7.4). Sin PII. En `pilot.csv`, esos participantes van con `mode = import`, porque las recomendaciones que evalúan salen del import.

---

## 5. Contrato de `ml/engine/` (Python, dueño Rol 2)

`ml/engine/` lo importan **tanto `backend/` como `ml/eval/`**. Así el benchmark mide exactamente el mismo código que se sirve en la demo. El backend **no reimplementa nada de matemática**: solo valida, llama al engine y serializa.

Las firmas públicas quedan congeladas en el Gate 1. Hasta el Día 4, el Rol 2 entrega *stubs* que devuelven datos coherentes leyendo `DATA_DIR`, para que el Rol 3 integre desde el principio.

```python
# ml/engine/catalog.py
@dataclass
class Catalog:
    df: pl.DataFrame               # catalog_7axes
    M: np.ndarray                  # (N, 7) float32, filas en el orden de df
    idx: dict[str, int]            # tconst -> fila
    knn: scipy.sparse.csr_matrix   # reindexada al orden de df (solo evaluación desde D-144)
    svd: np.ndarray                # (N, 64) float32, svd_item_factors alineado a df; ceros sin notas
    subs: np.ndarray | None = None # (N, 64) float32, subs_tfidf_svd64 L2-normalizado; ceros si falta
    lookup: pl.DataFrame           # title_lookup (§4.1): lo usan parse_letterboxd_zip y resolve_titles
    D: np.ndarray                  # (N, 384) float16, doc_minilm.npy: filtro por tema
    bank: pl.DataFrame             # cold_start_bank
    sigma0: np.ndarray             # (7, 7)
    pop_mean: np.ndarray | None    # (7,), pop_mean.npy
    archetypes: dict | None        # archetypes_gmm.json
def load_catalog(data_dir: Path) -> Catalog: ...    # el backend la llama una vez al iniciar

# ml/engine/types.py (o dentro de contracts/schemas.py, ver §8)
@dataclass
class HistoryItem:
    tconst: str
    rating: float | None           # [0.5, 5]; None = visto sin calificar
    watched_date: date | None
    review: str | None
    liked: bool = False            # corazón (likes/films.csv), doc 4 §4.1
    logged_date: date | None = None  # primera vez que aparece en el perfil: define la época (doc 4 §4.1)
    rewatch: bool = False            # el diario marca Rewatch o la película figura 2+ veces en diary.csv
    tags: tuple[str, ...] = ()       # tags propios del diario (Tags), sin repetir, en orden de aparición

# letterboxd_parser.py · §4.1  (HistoryItem trae además rewatch y tags del diario, para el retrato del espectador)
def parse_letterboxd_zip(raw: bytes, cat: Catalog) -> tuple[list[HistoryItem], list[WatchlistItem], ParseStats]  # (historial, watchlist, stats)
def user_from_history(items: list[HistoryItem], watchlist: list[WatchlistItem], cat: Catalog) -> UserVector
    # la watchlist se copia a UserVector.watchlist pero NO entra en el cálculo de u (§8)

# history_view.py · D-262: línea de tiempo y retrato antes / desde el corte, cada época solo con su ventana
build_history_view(history, cat, *, extras=None, review_background=None, evidence=None, seed=0, n_boot=1000) -> ViewerHistoryView
    # pasar la `evidence` del mismo historial (misma seed) reutiliza la etapa actual y el corte; sin ella se calcula acá

# viewer_evidence/base.py · evidencia descriptiva del retrato (capa 1, sin LLM, cada persona contra sí misma)
# viewer_evidence/cut.py · E2 (D-234): corte de etapas; gusto y registro por separado
def detect_cut(history: list[HistoryItem], cat: Catalog, *, min_size=40, agree_window=20, n_perm=200, alpha=0.05,
               penalty_scale=2.0, seed=0) -> CutResult   # cut_date = último corte de gusto aceptado, o None
def cut_fact(result: CutResult, history: list[HistoryItem]) -> EvidenceFact  # id "E2.cut", con habit_cuts
def build_evidence(history: list[HistoryItem], watchlist: list[WatchlistItem], cat: Catalog, *,
                   cut: date | None = None, as_of: date | None = None,
                   extras: pl.DataFrame | None = None, seed: int = 0, n_boot: int = 1000) -> ViewerEvidence
    # hechos E0, E1, E3, E4, E7 (incluye E7.agreement_by_stage: Spearman vs IMDb por etapa actual/previa/sin fecha y su cambio, D-249), E8, E10 (los tags propios de Letterboxd no son evidencia, D-235); sin corte, la etapa actual son los últimos 18 meses (E0.summary.stage_rule = "fallback_18m")
def build_viewer_evidence(history, watchlist, cat, *, as_of=None, extras=None, seed=0, n_boot=1000, review_background=None) -> ViewerEvidence
    # E10 (kind "watchlist"): E10.recent_adds, E10.rabbit_holes y, desde D-257, E10.type.c<k> (values tier "firm" (q ≤ 0,10) | "probable" (0,10 < q ≤ 0,20; se redacta "parece que", D-259), terms_toward, terms_away, direction, d, q, label_mismatch, n_recent, n_previous, evidence_weak; films = altas recientes de ejemplo; con label_mismatch los términos van vacíos y se nombra solo con las películas), E10.type_summary (n_reported, placebo_share, evidence_weak, shift_svd, n_no_genome, n_by_tier, placebo_mean_by_tier, placebo_share_any; evidence_weak es un dict {firm, probable} (placebo_share > 0,10 para firm, placebo_share_any > 0,10 para probable); n_by_tier cuenta todo lo encontrado y n_reported está truncado a 6, firm primero; placebo_share = proporción de corridas con ≥1 firm y placebo_share_any = con ≥1 firm o probable) o E10.type_insufficient (values.reason)
    # E9 (D-247, kind "words"): E9.words (values words, unit "film", quotes [{tconst,words}]; films = las citas, con el texto en films[].quote) o E9.insufficient (values.reason "too_few_loved_reviews" | "no_review_background");
    # review_background None = review_words.load_background(cat.data_dir); contexto de película cacheado por catálogo; usa el historial de as_of
    # viewer_evidence/pipeline.py: corre detect_cut sobre el historial tal como estaba en as_of (history_as_of, el mismo recorte que usa
    # build_evidence), usa su cut_date si fue aceptado (si no, el fallback de 18 meses) e inserta el hecho E2.cut justo después de E0.summary
    # (también si el corte no se aceptó o fue solo de hábito, que no mueve la etapa); cut_date = el corte usado, cut_confirmed = False

# viewer_evidence/taste.py · E5 gusto y E6 sorpresas (D-236): componentes del genoma real, cada persona contra sí misma
def taste_facts(history: list[HistoryItem], cat: Catalog, *, stage_start: date | None, extras: pl.DataFrame | None = None,
                seed: int = 0, n_perm: int = 2000, n_boot: int = 500, space: str = "genome",
                step1_method: str | None = None) -> list[EvidenceFact]  # None = STEP1_METHOD ("spearman", D-238)
    # space: "genome" (principal) | "keywords" (TF-IDF de keywords TMDB, SVD K=25, ≥5 keywords, control log(1+n_keywords); D-239)
    # ids: E5.taste.c{k} (una por faceta, kind "taste", values.sign "likes"/"repels"), E5.taste.summary, E5.taste.insufficient (< 60 películas con genoma real, o con ≥5 keywords si space="keywords"),
    # values de faceta: r y effect_ci con Spearman (d y effect_ci con "quartile"), más step1_method.
    # E6.surprises (kind "surprise", solo si hay al menos una faceta). Catalog.genome_real (N,) bool marca el genoma medido frente al imputado.
    # E11 (D-250 + D-253, kind "crew", viewer_evidence/crew.py): E11.crew.<nmid> (values person_id, name|null, roles, tier "firm"/"probable"/"hint", effect, direction "above"/"below", n, p, q, top_franchise_share, top_franchise (colección de su unidad mayor o null si es una película suelta o la colección tiene una sola película; name sale de person_names.parquet, D-254); films = sus películas con nota), ordenados por nivel y luego |effect|; todos los firm y probable y como máximo 8 hint. Niveles exclusivos, siempre con consistencia >= 2/3: firm q <= 0,10 y |effect| >= 0,15; probable q <= 0,35 y |effect| >= 0,15; hint p <= 0,10 y |effect| >= 0,10. probable y hint se redactan como "parece que", con las películas y sus notas. E11.summary (gate_rho, gate_p, n_candidates, n_reported = suma de n_by_tier, n_by_tier {firm, probable, hint} incluidos los hint recortados, scope, n; placebo_share (solo firm), placebo_mean_by_tier y n_placebo solo si se pidió el placebo), E11.insufficient (reason "too_few_films" | "crew_not_predictive", min_n, scope; con crew_not_predictive también gate_rho, gate_p). Redacción: "puntuás por encima/por debajo de tu propio promedio".

# viewer_evidence/choice.py · E5.choice (D-240): qué elige ver la persona, en los componentes del genome, contra el catálogo igualado por popularidad y período
def choice_facts(history: list[HistoryItem], cat: Catalog, *, stage_start: date | None, extras: pl.DataFrame | None = None,
                 seed: int = 0, n_boot: int = 1000, space: str = "genome") -> list[EvidenceFact]
    # ids: E5.choice.c{k} (kind "choice"; values space, component, d, ci, q, direction "toward_positive"/"toward_negative", terms_toward, terms_away, n, n_dropped, scope, baseline),
    # E5.choice.summary (n, scope, n_reported, n_dropped, components, baseline, bh_q, baseline_n_eff), E5.choice.insufficient (< 60 películas fechadas, D-241).
    # Se reporta |d| >= 0,3 con IC95 excluyendo 0 y BH q <= 0,10 sobre los 25 componentes (D-240 + D-241), hasta 4.

# text_encoder_onnx.py · §4.1.3
def encode_texts(texts: list[str], max_chunks: int | None = None) -> np.ndarray      # (n, 384) float32, normalizado L2; max_chunks=None lee el texto entero
def project_reviews(texts: list[str]) -> np.ndarray   # (n, 7), usa encode_texts (3 trozos) y el Ridge de minilm_calibrator.json

# cold_start_bayes.py · §4.2
def cold_start_init(cat: Catalog) -> BayesState
def cold_start_uncertainty(state: BayesState, cat: Catalog) -> float                      # incertidumbre normalizada en [0, 1] = sqrt(tr(Σ)/tr(Σ₀))
def cold_start_next(state: BayesState, cat: Catalog, max_duels: int | None = 10) -> str | None  # pair_id; None = terminado
    # elige, entre los pares no mostrados, el de mayor score BALD (Houlsby et al. 2011) con empuje suave de afinidad del punto medio a state.mu (D-175),
    # cubriendo primero los 7 ejes distintos en los primeros 7 duelos (D-167). Con max_duels=None (modo abierto) no corta por cantidad ni TRACE_RATIO y sigue hasta agotar el banco;
    # con max_duels fijo termina a los `max_duels` respondidos, o desde el 6.º (si max_duels <= 10) cuando trace(Σ) ≤ 0.35 · trace(Σ₀)
def cold_start_update(state: BayesState, pair_id: str, choice: Literal["a", "b", "both", "neither", "skip"],
                      seen: list[str], cat: Catalog) -> BayesState
    # a/b = gana un polo; both/neither = empate (indiferencia en d); skip = sin actualización. Modelo en doc 4 §4.2
    # seen = tconsts marcados "Ya la vi": se acumulan en state.seen, no cambian μ ni Σ
def cold_start_result(state: BayesState) -> UserVector   # u = clip(μ, -1, 1): la media de la ADF puede salir del rango

# hybrid_scorer.py · §4.3
WEIGHTS = {"w1": 0.30, "w2": 0.80, "w3": 0.12, "w4": 0.0, "w5": 0.10}   # w1: D-138; w2: D-144 (SVD 64); w5: familiaridad en 5 roles (D-135, doc 4 §4.3)
COLDSTART_WEIGHTS = {"w1": 0.95, "w2": 0.15, "w3": 0.12, "w4": 0.0, "w5": 0.10}   # D-167: extremo n_pos==0 en coldstart
WARM_RATINGS_THRESHOLD = 10   # D-176: likes >= 3.0 necesarios para alcanzar WEIGHTS en coldstart
POSITIVE_RATING_FLOOR = 3.0   # D-176: piso de rating positivo (excluye dislikes 0.5★)
def user_weights(user: UserVector) -> dict[str, float]   # D-176: WEIGHTS si source!="coldstart" o n_pos>=10; COLDSTART_WEIGHTS si n_pos<=0; interpolación lineal en 0..10 likes >= 3.0
def svd_inputs(user: UserVector, cat: Catalog) -> tuple[np.ndarray, np.ndarray]   # en coldstart filtra ratings >= 3.0 en catálogo (fallback a anchors_pool con peso 1.0); en import usa todos los ratings en catálogo
def score(user: UserVector, cat: Catalog, mask: np.ndarray | None = None, *, weights: Mapping[str, float] | None = None,
          affinity: np.ndarray | None = None, signal: np.ndarray | None = ...) -> np.ndarray
    # (N,); mask = filtros duros. weights: para ablaciones y ajuste; signal: reemplaza collaborative(user, cat) si se pasa; por defecto lee user_weights(user) en cada llamada (también rank_candidates)

# reranker_explainer.py · §4.4, §5.1
def rank_candidates(user: UserVector, cat: Catalog, filters: Filters | None = None, k: int = 10) -> Lanes  # 🔒 firma fija desde el Día 1
    # off_radar habilita SVD64 + subs_tfidf_svd64 con >= 10 vistas en catálogo y (source == "import" o >= 10 ratings >= 3.0) (D-176)
def explain(user: UserVector, tconst: str, cat: Catalog) -> Explanation
def surprise(user: UserVector, cat: Catalog, filters: Filters | None = None, seed: int | None = None,
             mode: Literal["affine", "stretch"] = "affine") -> RecommendationCard | None
    # sorteo entre las 200 mejores con p ∝ softmax(score / 0.1) (funciona con scores negativos), máx. 2 por director y 50 por década
    # affine: de off_radar, o de optimal si queda vacío; stretch: contradice un eje fuerte (doc 4 §4.4)
    # sin candidatos, None. seed fija = reproducible (tests)
def similar_films(tconst: str, cat: Catalog, k: int = 6) -> list[FilmCard]
    # top-k películas similares a `tconst` combinando SVD, 7 ejes, MiniLM y géneros (máx. 2 por dirección), cacheado en Catalog

# copilot_session.py · §5.2 (doc 5)
def resolve_titles(titles: list[str], cat: Catalog) -> list[str]   # tconsts resueltos, en orden y sin repetidos; los no resueltos se descartan
    # "Drive (2011)" → título + año con regex r"\s*\((\d{4})\)\s*$"; el título se normaliza igual que title_norm (§4.1)
    # con año: mismo matching que §4.1 (exacto → year ± 1); sin año: entre los matches, el de más num_votes
def search_titles(query: str, cat: Catalog, limit: int = 8) -> list[tuple[str, str | None]]
    # búsqueda interactiva por substring/tokens sobre título principal, original y aka (castellano/internacional) en title_lookup
def session_vector(user: UserVector, delta: Vec7, ref_tconsts: list[str], cat: Catalog) -> Vec7
    # base = u si no hay refs; si hay, promedio de sus m. Devuelve clip(base + delta, -1, 1)
def copilot_session_user(user: UserVector, delta: Vec7, ref_tconsts: list[str], cat: Catalog) -> UserVector
    # construye el UserVector transitorio del copiloto (D-169): si hay refs y |delta|_max < 0.25 usa SVD de las refs
    # (ratings={ref: 5.0}, anchors_pool=refs); si |delta|_max >= 0.25 pasa a source="coldstart", ratings={} para no arrastrar w2=0.80 del historial viejo

# archetypes (en reranker_explainer.py o en un archetypes.py aparte)
def profile_view(user: UserVector, cat: Catalog, history=None) -> ProfileView    # arquetipo + afinidad con críticos
```

Reglas:
- Funciones **puras**: sin I/O ni estado global, salvo `load_catalog` y el encoder, que carga una sola vez `models/` y `minilm_calibrator.json` desde `DATA_DIR`. El zip nunca se escribe a disco.
- **Señal colaborativa (D-144):** `S̃_SVD = V @ (notas @ V[vistas])` con `user.ratings`, dividida por su máximo absoluto entre las recomendables no vistas y recortada a `[-1, 1]`; las películas de entrada quedan en 0. Para un usuario *cold start* (sin `ratings`) se usa `user.anchors_pool` con valor 1.
- Si una película no tiene `movie_id`, w₂ se redistribuye hacia w₁ adentro de `score` (§4.3).
- **Filtro por tema (D-169, D-183):** si `filters.theme` viene, `rank_candidates` combina de forma híbrida similitud densa (`cat.D` contra `encode_texts([theme])`) y similitud léxica pura TF-IDF en `scipy.sparse` (`cat.theme_lexical_similarity(theme)` sobre `title`, `overview` y `tmdb_keywords`, con peso extra en keywords y frases multi-palabra). Cuando ambas señales están activas se mezclan `0,55 · d_norm + 0,45 · l_norm` (si falta `doc_minilm.npy`, usa solo TF-IDF); opcionalmente suma la señal de tags curados del Tag Genome (`genome_full.npz`, estandarizados por separado entre reales e imputados) con peso `THEME_GENOME_WEIGHT` (`0,0` por defecto hasta el juicio ciego de D-183; si falta `genome_full.npz`, se apaga sin romper). Selecciona con piso adaptativo y techo estricto hasta 150 películas para `optimal`/`stretch` (mínimo 25) y 500 para `off_radar` (mínimo 80), y mezcla relevancia temática con el puntaje del motor (`0,65` tema + `0,35` score en `optimal` sin `_calibrated`; `0,55` tema + `0,45` key en `off_radar` y `stretch`). La watchlist y `new_releases` no se filtran por tema.
- **Recomendables:** `optimal`, `off_radar` y `stretch` solo toman películas con `num_votes >= 5000`; además, `optimal` deja de recibir películas sin MovieLens (`movie_id` nulo) con `year < 2023` (D-145). `new_releases` toma películas con `year >= 2023` y `num_votes >= 1000`, con o sin MovieLens. El historial, el vector del usuario y la watchlist usan el catálogo completo.
- **Sin repetidos:** `rank_candidates` arma las listas en el orden `watchlist` → `optimal` → `new_releases` → `off_radar` → `stretch`, y cada una excluye los `tconst` ya mostrados en las anteriores, antes de cortar en `k`. Ninguna película sale en dos listas (lo verifica `tests/test_math_bounds.py`).
- **Carril `new_releases` ("Estrenos para vos", D-145):** candidatas con `year >= 2023`, `num_votes >= 1000`, no vistas, que pasan los filtros duros y no salieron en `watchlist` ni en `optimal`, estén o no en MovieLens. Se ordenan por suma ponderada de cinco señales pasadas a percentil (`rango / n`) dentro de las candidatas del usuario: `0,30 · log(num_votes)` dentro de su año de estreno + `0,30 · familiarity` + `0,15 · imdb_z` + `0,20 · SVD` + `0,05 · (u·m/7)`. Sin MovieLens (o sin señal SVD del usuario), el `0,20` de SVD se reparte proporcionalmente entre las otras cuatro (dividiendo por `0,80`). En SVD, el percentil se calcula solo entre las candidatas con MovieLens (D-150). Corte en `k`, sin MMR ni calibración. No aplica `filters.theme` (como la watchlist): el tema ya recorta mucho y los estrenos son pocos. Su `Explanation.release` informa año y la persona del equipo con más películas vistas por el usuario (desempate: director, writer, cinematographer, editor, composer).
- **Carril watchlist:** se ordena por `score + 0.15 · r`, con `r = 2^(−meses / 12)`. Es un bonus sumado, no un factor, para que no invierta el orden cuando el score es negativo. `meses` se cuenta desde `added` hasta la fecha más reciente de la propia watchlist, nunca contra `today()`, así `rank_candidates` sigue siendo pura y reproducible. Sin `added`, `r = 0`.
- **Carril `off_radar` ("Fuera de tu Radar", D-165, D-166, D-167):** en `user.source == "import"` con `>= 10` vistas reconocidas, combina tres señales llevadas a **percentil dentro de 10 franjas de `log(num_votes)` (`bin_pct`)** sobre las candidatas del usuario: `0,20 · p_base + 0,55 · p_svd + 0,25 · p_sub` (`base` = `axis_affinity + 0,05 · rarity`; `svd` = `cat.svd @ (vals @ cat.svd[rows])` sobre `avail_svd` con `movie_id`; `subs` = coseno contra el centroide `loved_centered` `cat.subs[loved] - cat.subs_mean` sobre `avail_sub` con `has_sub`). Donde falta `has_svd` o `has_sub`, el peso se redistribuye proporcionalmente (`convex`) entre las señales disponibles de esa película. Un usuario `coldstart` con `>= 10` ratings positivos (`>= 3.0`) y `>= 10` vistas usa esa misma mezcla (D-176). En el resto de los casos (`coldstart` con menos likes, o `< 10` vistas) mantiene `key_base` puro sin alimentar `anchors_pool` a SVD/subs, filtrando al rango cinéfilo `[20.000, max(q75, 40.000))` votos (con fallback transparente a `< mediana` en catálogos chicos). Además, `_mmr` aplica una penalización suave (`+0,25` a la similitud, recortada a `[0, 1]`) por repetir un mismo `original_language` no-inglés ausente en `user.seen` (D-167).
- `tests/test_math_bounds.py` verifica que `u`, `m_j`, `clip(u + δ)` y `session_vector(...)` nunca salgan de `[-1, 1]^7`.

---

## 6. Contrato de la API HTTP

La API es **stateless** (§6.2.1): el cliente guarda `BayesState` y `UserVector` en `localStorage` y los reenvía en cada request. Ningún endpoint persiste datos del usuario. Todos los modelos viven en `contracts/schemas.py`, y `frontend/src/lib/api.ts` los replica en TypeScript.

### Modelos (`contracts/schemas.py`)

```python
AXES = ("artifice", "myth", "traction", "opacity", "catharsis", "ludic", "epic")
Vec7 = Annotated[list[Annotated[float, Field(ge=-1, le=1)]], Len(7, 7)]   # orden AXES, valida [-1, 1]
Mean7 = Annotated[list[float], Len(7, 7)]  # orden AXES, sin cota (media del cold start)

class FilmCard(BaseModel):
    tconst: str; title: str; year: int; runtime_minutes: int | None
    genres: list[str]; director_names: list[str]
    poster_url: str | None; average_rating: float; num_votes: int
    m: Vec7

class Filters(BaseModel):
    runtime_min: int | None = None; runtime_max: int | None = None
    year_min: int | None = None;    year_max: int | None = None
    # géneros: nombres de IMDb en inglés ("Action", no "Acción"); el prompt del copiloto recibe la lista del catálogo
    genres_include: list[str] = []      # Y: la película tiene TODOS ("acción y romance" = ambos)
    genres_exclude: list[str] = []      # no tiene NINGUNO ("nada de terror")
    providers: list[str] = []           # O: disponible en al menos uno
    languages: list[str] = []           # O: ISO 639-1 lowercase sobre original_language (D-169)
    countries: list[str] = []           # O: ISO 3166-1 alpha-2 uppercase o macro-regiones sobre countries (D-169)
    directors: list[str] = []           # O: tokens normalizados sobre director_names (D-169)
    actors: list[str] = []              # O: nombres de actores/actrices resueltos por filmografía o cast_names
    theme: str | None = None            # trama o tema en texto libre ("un robo planeado", "soledad en la ciudad"), §5

@dataclass
class ParseStats:                       # resultado del parseo del zip (§5)
    matched: int
    unmatched: int
    unmatched_sample: list[str]
    unmatched_watchlist: list[str]      # "Name (Year)" de la watchlist que no están en el catálogo; la UI las muestra sin puntuar
                                        # sin Year en el CSV, solo "Name". matched, unmatched y unmatched_sample cuentan historial y watchlist

class WatchlistItem(BaseModel):
    tconst: str
    added: date | None = None           # columna Date de watchlist.csv

class UserVector(BaseModel):            # lo que guarda el cliente
    u: Vec7
    source: Literal["import", "coldstart"]
    anchors_pool: list[str]             # tconsts con Δ > 0.5, o con corazón y Δ > 0 (import); o elegidas en duelos (coldstart)
    seen: list[str]
    watchlist: list[WatchlistItem] = []
    ratings: dict[str, float] = {}      # tconst -> estrellas en [0.5, 5.0]; opcional (SVD colaborativo, D-144)

class BayesState(BaseModel):
    mu: Mean7
    sigma: Annotated[list[Mean7], Len(7, 7)]  # 7×7
    asked: list[str]                    # pair_ids respondidos (a/b/both/neither)
    skipped: list[str] = []             # pair_ids saltados; no se vuelven a mostrar
    liked: list[str]                    # tconsts elegidas (a/b: una; both: las dos; neither: ninguna)
    seen: list[str] = []                # marcadas "Ya la vi"; pasan a UserVector.seen

class DuelPair(BaseModel):
    pair_id: str; target_axis: str; a: FilmCard; b: FilmCard; step: int; total: int   # total = máximo (10); puede terminar antes

class ArchetypeMatch(BaseModel):
    id: str; name: str; description: str; membership: dict[str, float]
    # aclaración (D-214, sin cambio de esquema): `membership` contiene fracciones de los 8 arquetipos (suman 1.0);
    # el frontend muestra siempre el top 3 y deriva "estimado" de `ProfileView.user.source == "coldstart"` (sin campo nuevo).
    # Nota para Ian: mostrar siempre el top 3 (y "estimado" solo si `source == "coldstart"`); en a6 y a8 mostrar la época (cohorte MovieLens 1996-97, ver `data/curated/archetypes_v2.yaml`).

class CriticMatch(BaseModel):
    slug: str; name: str; similarity: float; divergent_axis: str; u: Vec7

class ReviewQuote(BaseModel):
    tconst: str
    text: str                          # fragmento de quote(), <= 240 caracteres
    words: list[str]                   # palabras distintivas presentes en el fragmento, en la forma que se muestra (D-157: puede ser 'captivating' aunque el fragmento diga 'captivated')

class ReviewVoice(BaseModel):
    words: list[str]                   # palabras distintivas del usuario (8 a 12)
    quotes: list[ReviewQuote]          # 0 a 3 citas de reseñas amadas, cada una con 2 palabras o más (D-153)

class ProfileView(BaseModel):           # Tarjeta de Identidad
    user: UserVector; archetype: ArchetypeMatch; critics: list[CriticMatch]
    review_voice: ReviewVoice | None = None  # solo viene lleno en /import/letterboxd; null si la persona tiene menos de 15 reseñas amadas de 100 caracteres o más (D-153)

class ReleaseNote(BaseModel):
    year: int
    role: str | None = None             # clave en inglés: director | writer | cinematographer | editor | composer (la UI la traduce)
    person: str | None = None           # nombre si es director; en los otros roles, id de IMDb `nm…` (no mostrar tal cual)
    via: FilmCard | None = None         # la película vista de esa persona (la de mejor nota)

class Explanation(BaseModel):
    contributions: dict[str, float]     # clave de eje -> % (suman ~100; todas 0 si ningún eje coincide), §5.1
    anchors: list[FilmCard]             # hasta 3
    consensus_deviation: bool           # IMDb < 7.2 y alta alineación
    contrasts: list[str] = []           # claves de eje en las que rompe con el perfil, la más fuerte primero (§5.1 del doc 5)
    release: ReleaseNote | None = None  # explicación de estreno ("Estreno {year} · del {role} de {via}, que viste"), D-145
    shared_motifs: list[str] = []       # hasta 3 créditos compartidos y keywords TMDB raras frente a las anclas (D-168)

class RecommendationCard(BaseModel):
    film: FilmCard; score: float; explanation: Explanation

class Lanes(BaseModel):
    optimal: list[RecommendationCard]       # En tu Zona Óptima
    off_radar: list[RecommendationCard]     # Fuera de tu Radar
    stretch: list[RecommendationCard]       # Un Paso Afuera (doc 4 §4.4)
    watchlist: list[RecommendationCard] = []     # Tu Watchlist ordenada; vacía si no hay watchlist
    new_releases: list[RecommendationCard] = []  # Estrenos para vos (2023+, D-145)

class CopilotDelta(BaseModel):          # Structured Output del LLM, §5.2
    delta: Vec7                         # cada valor en [-1, 1]
    filters: Filters
    reference_titles: list[str] = []    # películas que el usuario nombra como referencia, tal cual
                                        # ("Drive", "Drive (2011)"); las resuelve el engine, nunca el LLM

# Retrato del espectador (plan Letterboxd): hechos con evidencia, sin vector ni arquetipo · viaja en cada request: todo string y lista tiene tope
# (quote 280, name/id/kind 80, description 400, values ≤ 4.000 caracteres serializados, facts ≤ 120, films ≤ 20 por hecho y ≤ 10 por ítem,
#  facets/repels/blind_spots/drift.* ≤ 12, vocabulary ≤ 50 de 40); rating en [0.5, 5]; ci = (bajo, alto)
class EvidenceFilm(BaseModel):          # película que respalda un hecho
    tconst: str; rating: float | None = None; watched_date: date | None = None; quote: str | None = None
class EvidenceFact(BaseModel):
    id: str                             # "E1.calibration.current"
    kind: str                           # summary, calibration, cut, extremes, drift, choice, taste, surprise, consensus, obsession, words, crew, watchlist
    values: dict[str, Any] = {}; n: int = 0; ci: tuple[float, float] | None = None
    films: list[EvidenceFilm] = []
class ViewerEvidence(BaseModel):
    version: int = 1; n_history: int
    cut_date: date | None = None; cut_confirmed: bool = False   # corte de etapas
    facts: list[EvidenceFact] = []
class PortraitItem(BaseModel):
    name: str; description: str
    evidence_ids: list[str] = []; films: list[str] = []         # ids de hechos y tconsts
    strength: float | None = None                               # [0, 1]
    tentative: bool = False                                     # lo pone el código si cita E11 probable/hint (D-255)
class PortraitDrift(BaseModel):
    toward: list[PortraitItem] = []; away: list[PortraitItem] = []
class ViewerPortrait(BaseModel):
    summary: str = ""                   # máx. 800 caracteres
    facets: list[PortraitItem] = []; repels: list[PortraitItem] = []
    choices: list[PortraitItem] = []    # qué elige ver (facets = qué le gusta entre lo que ve), D-255
    drift: PortraitDrift = PortraitDrift(); blind_spots: list[PortraitItem] = []
    vocabulary: list[str] = []
    archetype: PortraitItem | None = None   # nombre libre + justificación que define el LLM solo con evidencia firme (D-258)
    source: Literal["llm", "template"] = "template"
class ViewerContext(BaseModel):
    evidence: ViewerEvidence
    portrait: ViewerPortrait | None = None
    corrections: list[str] = []         # correcciones del usuario, máx. 20 de 500 caracteres
    rejected: tuple[str, ...] = ()      # ids de evidencia que el usuario rechazó (máx. 100); se filtran por código, D-263
    ratings: dict[str, float] = {}      # tconst -> estrellas (máx. 5000); solo lo lee fit_check, nunca va al prompt ni a viewer_profile, D-268

# Vista del historial (D-262), para la pantalla Retrato: va APARTE de ViewerContext y no viaja al agente.
class HistoryFilm(BaseModel):
    title: str; year: int | None = None
class TimelineYear(BaseModel):          # un año de diario (solo películas con fecha)
    year: int; n: int; n_rated: int; mean_rating: float | None = None; share_liked: float
    median_release_year: float | None = None; share_pre_1980: float | None = None
    films: list[str] = []               # máx. 6, las mejor puntuadas del año
class EpochStats(BaseModel):
    n: int; n_rated: int; mean_rating: float | None = None; share_liked: float
    franchise_share: float | None = None; imdb_spearman: float | None = None
class HistoryEpoch(BaseModel):
    key: Literal["before", "since"]     # respecto del corte aceptado
    start: date; end: date              # primera y última fecha de diario de la ventana
    stats: EpochStats
    portrait: ViewerPortrait            # plantilla, solo con la ventana; "before" va en pasado; drift vacío
    not_enough_data: list[Literal["taste", "choice", "crew", "words"]] = []
class EpochChange(BaseModel):           # por nombre de ítem (vocabulary: por palabra)
    section: Literal["facets", "repels", "choices", "blind_spots", "vocabulary"]
    appeared: list[str] = []; gone: list[str] = []; kept: list[str] = []
class ViewerHistoryView(BaseModel):
    version: int = 1; cut_date: date | None = None
    n_dated: int; n_undated: int        # sin fecha de diario: ni en la línea de tiempo ni en las épocas
    timeline: list[TimelineYear] = []   # ascendente, máx. 200
    epochs: list[HistoryEpoch] = []     # [before, since]; vacío sin corte
    changes: list[EpochChange] = []     # máx. 5; no compara lo que no tuvo datos en alguna época
    films: dict[str, HistoryFilm] = {}  # todo tconst que la vista referencia (máx. 3000)
# Topes: name/word 80, appeared/gone/kept ≤ 50, title 300. Con quién = ítems con evidence_ids "E11.*"; favoritas/rechazos = "E3.*"; palabras = vocabulary y el ítem "E9.words".
```

### Endpoints

| Método y ruta | Request | Response | Notas |
| --- | --- | --- | --- |
| `GET /meta/axes` | — | `[{key, pos_label, neg_label}]` ×7 | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** sale de `anchors_14.yaml` |
| `GET /meta/filters` | — | `{genres: list[str], providers: list[str]}` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** vocabulario ordenado del catálogo actual |
| `POST /cold-start/step` | `{state: BayesState \| null, answer: {pair_id, choice: "a"\|"b"\|"both"\|"neither"\|"skip", seen: list[str] = []} \| null, max_duels: int \| null = 10, finish: bool = false}` | `{state: BayesState, duel: DuelPair \| null, result: ProfileView \| null, uncertainty: float \| null}` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** Primera llamada: `state = null`. `max_duels = null` activa modo abierto hasta agotar el banco; `finish = true` cierra con el `state` actual y devuelve `result`. Cuando `duel` es `null`, viene `result`. `uncertainty` ∈ `[0, 1]` es `sqrt(tr(Σ)/tr(Σ₀))` (D-175) |
| `POST /import/letterboxd` | `multipart/form-data`, `file=.zip` | `{result: ProfileView, matched: int, unmatched: int, unmatched_sample: list[str], unmatched_watchlist: list[str]}` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** El zip se procesa en RAM y se descarta. Objetivo < 3 s. `unmatched_watchlist` y `result.review_voice` solo vienen llenos acá (`/profile/view` no tiene el historial con reseñas): el cliente los guarda junto al `UserVector` |
| `POST /profile/view` | `{user: UserVector}` | `ProfileView` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** recalcula arquetipo y críticos |
| `POST /recommend` | `{user: UserVector, filters: Filters \| null, k: int = 10}` | `Lanes` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** excluye `user.seen` |
| `POST /copilot/chat` | `{user: UserVector, message: str, filters: Filters \| null}` | `{copilot: CopilotDelta, references: list[FilmCard], u_session: Vec7, lanes: Lanes, narrative: str, fallback: bool}` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** `copilot_session_user(...)` (§5, D-169): calcula `u_session = session_vector(...)`, suma `refs` a `seen` y evita arrastrar `w2=0.80` del historial viejo cuando hay `refs` o `\|delta\|_max >= 0.25`. `references` = `FilmCard` de los títulos resueltos, para que la UI muestre qué entendió. Los filtros desconocidos se descartan y los conflictos `genres_include` vs `genres_exclude` se resuelven a favor del pedido entrante. Si el LLM falla: `fallback = true`, `δ = 0`, intenta resolver el mensaje como título exacto (si coincide, devuelve `references` y aplica `copilot_session_user`; si no, `references = []`) y carriles deterministas (§8.4) |
| `POST /surprise` | `{user: UserVector, filters: Filters \| null, seed: int \| null, mode: "affine"\|"stretch" = "affine"}` | `RecommendationCard` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** botón "Sorprendeme"; excluye `user.seen`, donde el cliente suma las ya mostradas. `404 no_candidates` si no queda ninguna candidata (filtros o ya mostradas). En `stretch` también si ninguna contradice el perfil: no se completa con películas afines (doc 4 §4.4). Por lo mismo, `Lanes.stretch` puede venir vacío en `/recommend`, y el front debe mostrar un aviso en ese caso |
| `GET /films/search` | `?q={str}&limit={int=8}` | `[{film: FilmCard, matched_alias?: str \| null}]` | Restaurado para el buscador de películas ancla del onboarding: busca por título principal, original o variante `aka` vía `search_titles` (`q` requerido, ≥ 2 caracteres, `limit` en `[1, 20]`) |
| `GET /onboarding/categories` | — | `[{key, label, description, count, featured}]` | Categorías disponibles en el catálogo activo (`featured=true` principales; `featured=false` géneros extra buscables) |
| `POST /onboarding/candidates` | `{categories: list[str] (≥3), exclude_tconsts?: list[str], limit?: int=8}` | `{candidates: [{film: FilmCard, kind: "category"\|"contrast", matched_category?: str \| null}]}` | Grilla de películas características con estilos contrastantes dentro de las categorías elegidas más títulos de contraste (`kind="contrast"`) fuera de ellas |
| `POST /onboarding/consolidate` | `{categories: list[str] (≥3), anchor_tconsts: list[str] (≥1), contrast_tconsts?: list[str]}` | `{source: "guided", selected_categories, selected_anchors, topics: [{id, title, genres, keywords, anchor_titles, agent_prompt, reply, films, recommendations, fallback}]}` | Extrae `genres` y `tmdb_keywords` del catálogo sin entrenar ML, consolida en 2–3 tópicos y arma `recommendations` localmente (hasta 12 títulos únicos por tópico), sin llamar al agente; `reply` es una frase corta que dice por qué está el carril (D-267) |
| `POST /onboarding/letterboxd` | `multipart/form-data`, `file=.zip` | `OnboardingConsolidateResponse` + `{source: "letterboxd", matched, unmatched, total_seen, watchlist_count, viewer: ViewerContext\|null, history_view: ViewerHistoryView\|null, seen_tconsts, watchlist_tconsts}`; `viewer` trae el retrato (arquetipo de Gemini si hay key; si no, plantilla) y la evidencia recortada; ninguno de los dos hace fallar el import | **Modo experto:** procesa el `.zip` de Letterboxd en RAM (máx. 20 MB), toma favoritas/puntuadas como anclas y sus géneros, consolida 2–3 tópicos y arma los carriles sin agente, excluyendo todo el historial visto; si el retrato da al menos 2 carriles (facetas, watchlist, equipo firme y uno fuera del perfil, D-266), `topics` sale de ahí (`422 invalid_zip` / `422 not_enough_signal` / `413 file_too_large`) |
| `POST /copilot/agent` y `/copilot/agent/stream` | `{messages, user?, filters?, lanes?, viewer?: ViewerContext}` | respuesta del agente (stream: eventos) | `viewer`: retrato del espectador; va en el prompt (≤800 caracteres) y habilita `viewer_profile` y `fit_check` (este también sin `viewer` si hay `seen`; devuelve `closest_seen`, las 5 vistas más parecidas, D-268); lo de `viewer.rejected` no llega al modelo (D-263) |
| `GET /films/{tconst}` | — | `FilmCard` + `overview` + `backdrop_url?` + `image_urls[]` + `trailer_key?` + `trailer_search_url?` + `watch_link?` + `providers[]` + `similar_films[]` | `providers` incluye `{name, url}` clickeables desde el catálogo y (si hay `TMDB_API_KEY`) tráiler YouTube y proveedores en `TMDB_REGION`; `similar_films` devuelve hasta 6 `FilmCard` vía `similar_films(tconst, cat, k=6)` |
| `POST /auth/register` | `{username: str, password: str, state: dict = {}}` | `{token: str, username: str, state: dict, updated_at: str}` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** opcional (D-215): crea cuenta simple (`scrypt` + token HMAC) y guarda estado inicial del invitado. `409 username_taken` si ya existe |
| `POST /auth/login` | `{username: str, password: str}` | `{token: str, username: str, state: dict, updated_at: str}` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** opcional: valida credenciales y devuelve el último estado guardado. `401 invalid_credentials` si falla |
| `GET /auth/me` | Header `Authorization: Bearer <token>` | `{username: str, state: dict, updated_at: str}` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** opcional: verifica sesión y trae el estado sincronizado |
| `PUT /auth/state` | Header `Authorization: Bearer <token>`, `{state: dict}` | `{username: str, updated_at: str}` | **RETIRADO por el pivot al copiloto (17/12): el backend ya no lo sirve.** opcional: persiste el estado del usuario (límite 512 KB, `413 state_too_large` si excede) |

Errores: `422` para validación (Pydantic), `404` si el `tconst` no existe, `429 rate_limited` si se supera el límite por IP del copiloto. El cuerpo siempre tiene la forma `{"error": code, "detail": str}`. (Los códigos `401`, `409`, `413` y `422 not_enough_signal` eran de endpoints retirados por el pivot al copiloto, D-231.)

---

## 7. Checklist de Gates (qué se entrega y a quién)

**Deadline: jueves 17/12** (Gate 7: entrega y defensa). Día 1 = sábado 12/12.

| Gate | Rol 1 (Franco) | Rol 2 (Tomás) | Rol 3 (Ian) |
| --- | --- | --- | --- |
| **G1 · Día 1** · Sáb 12/12 | `catalog_base` v0 (IMDb + links, ~36k) | `anchors_14.yaml`, rúbrica del Gold Standard, firmas + stubs de `ml/engine/` | `contracts/schemas.py`, `data/mocks/`, esqueletos de `backend/` y `frontend/` |
| **G2 · Día 2** · Dom 13/12 | `catalog_base` v1 (TMDB + Wiki, `doc_text` al 100%) | `gold_standard_250.csv` | `BinaryDuelCard` + `DivergingBarChart` contra mocks |
| **G3 · Día 3** · Lun 14/12 | `genome_pre2019`, `item_knn_top50` + index, `title_lookup`, `eval/ml_ratings_train` | `catalog_7axes`, `axes_report.json` (ρ̄ ≥ 0.72), `cold_start_bank` preliminar | `/import/letterboxd` + `ZipDropzone`, `RecommendationRail` |
| **G4 · Día 4** · Mar 15/12 | `critics_profiles/*`, `eval/profile`, `eval/future`, `holdout_users` | `ml/engine/` real, `sigma0.npy`, `pop_mean.npy`, `cold_start_bank` final, `archetypes_gmm.json`, `models/`, `minilm_calibrator.json`, `doc_minilm.npy` | cambio de `DATA_DIR` a `data/artifacts` → flujo end-to-end real |
| **G5 · Día 5** · Mié 16/12 | — | `reports/benchmarks.json` (NDCG, Novelty, ILD) | `/copilot/chat` + `CopilotDrawer` con fallback, botón "Sorprendeme" |
| **G6 · Día 5** · Mié 16/12 | auditoría de bordes (post-2019, latencia) | Sanity Profile Check (`critics_profiles`) en `benchmarks.json` | `reports/pilot.csv`; **freeze** de código |
| **G7 · Día 6** · Jue 17/12 | README del pipeline reproducible | conclusiones y figuras | pitch + demo grabada |

---

## 8. Decisiones

### Tomadas

1. **Nombre: `film-axes`** en código, carpetas, paquetes y docs (coincide con el repo). Si hace falta una marca para la demo, `FilmAxes`.
2. **`archetypes_gmm.json` y `sigma0.npy` son del Rol 2** (`ml/offline/cluster_archetypes.py`). El Rol 1 aporta `ml_ratings_train`. Ya está corregido el Día 4 de §8.3.
3. **Scoring y MMR viven en `ml/engine/` (Rol 2)** y son la única fuente de verdad: la API y `ml/eval/` importan la misma `rank_candidates(...)`. Su firma queda fija desde el Día 1. **Contingencia:** si el Día 4 el Rol 2 viene justo con la evaluación, Ian implementa `hybrid_scorer.py` y `reranker_explainer.py` respetando esa firma.
4. **Se agregan los artefactos marcados con ➕:** `sigma0.npy`, `title_lookup.parquet`, `review_encoder.onnx` + tokenizer, splits de `data/eval/`, `minilm_calibrator.json` y `doc_minilm.npy`. Ya están incorporados en el diagrama de §6.1.
5. **Calibración de MiniLM:** un Ridge por eje sobre sus embeddings, entrenado con el Gold Standard (ver `minilm_calibrator.json`, D-113).
6. **Los mocks van en `data/mocks/`**, con los mismos nombres y esquemas que `data/artifacts/`.
7. **Copiloto = agente acotado, una sola llamada:** el LLM no encadena herramientas; devuelve un `CopilotDelta` (δ + filtros + títulos de referencia) y el resto es determinista. El backend ya tiene el vector del usuario, así que no hace falta que el LLM lo pida. Los títulos de referencia los resuelve `resolve_titles` contra el catálogo: el LLM nunca produce un `tconst`.
8. **Señales abiertas del export de Letterboxd:** las **listas** personalizadas se ignoran (son libres y cada uno las usa distinto). La **watchlist** no entra en `u`: es aspiracional y no hay cómo validar su aporte (MovieLens no tiene watchlists); solo se ordena en su propia lista, con más peso a lo agregado hace poco (§5). Los **tags** no se usan: que alguien puntúe más bajo lo que ve acompañado no es un patrón general, y cada uno los usa a su manera.
9. **Valores que se mantienen de los docs:** 7 ejes, Gold Standard de N = 250, encoder `paraphrase-multilingual-MiniLM-L12-v2`, latencia del import de 1.5–3 s.

### Propuestas (si nadie objeta, quedan así)

1. **Los tipos `HistoryItem`, `BayesState` y `UserVector` viven en `contracts/schemas.py`** y el engine los importa de ahí. Así hay una sola definición.
2. **Priors autorales (§3.2 Capa 2):** el doc habla de "toda su filmografía registrada en IMDb", pero las películas fuera del catálogo no tienen `doc_text` ni proyección. Se calculan solo sobre la filmografía que está dentro del catálogo de ~36k.
3. **Partición 80/20 (§7.2): temporal por usuario.**

---

## 9. Protocolo de cambios

Esto es una guía, no un trámite. **Cualquier cambio justificado es bienvenido**: si algo de acá no cierra, se cambia. La única condición es que nadie se entere tarde.

- Si el cambio **no rompe nada** (columna o campo nuevo, endpoint extra), hacelo y actualizá este doc.
- Si el cambio **rompe a otro rol** (renombrar, quitar algo, cambiar un tipo, una escala o el orden de los ejes), avisale antes y actualizá en el mismo commit este doc, `contracts/schemas.py` y los mocks afectados.
- Si un artefacto real todavía no está listo o no cumple lo esperado, seguí con la versión anterior o con el mock. Nadie se queda bloqueado esperando (§8.4).

El flujo de Git (ramas, PRs chicos, quién aprueba qué) está en [`AGENTS.md`](AGENTS.md).
