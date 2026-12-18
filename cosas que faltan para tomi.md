# Cosas que faltan para Tomi — Motor de Letterboxd y Copiloto

Resumen breve de lo que **ya quedó conectado al agente** y de lo que **todavía falta** implementar o conectar según [`PLAN.md`](PLAN.md).

---

## 1. Lo que ya está conectado hoy al agente

- **Capa 1 (`ml/engine/viewer_evidence/`):** E1 (calibración), E2 (corte de etapas), E3 (extremos), E4 (deriva), E5 (gusto), E5.choice (elección), E6 (sorpresas), E7 (consenso IMDb), E8 (obsesiones/rewatches) y E10 (watchlist) se calculan con `build_viewer_evidence(history, watchlist, cat)` al importar el `.zip` en `POST /onboarding/letterboxd`.
- **Persistencia en el frontend:** `OnboardingLetterboxdResponse` devuelve `viewer` (`ViewerContext`), `seen_tconsts` y `watchlist_tconsts`, que se guardan en `localStorage` (`film-axes:viewer-context`) y se envían en cada mensaje al copiloto.
- **Prompt compacto (≤ 800 chars):** `_build_agent_system_prompt` inyecta el resumen de `viewer` (usa `viewer.portrait.summary` si existe, o lo arma determinísticamente desde `viewer.evidence`).
- **Tools activas cuando hay `viewer`:**
  - `viewer_profile(section)` → *"Consultando tu historial de Letterboxd..."*
  - `fit_check(title, tconst)` → *"Evaluando qué tanto encaja '\<title\>' con tu perfil..."*
  - `search_catalog`: excluye `seen` (Letterboxd + películas marcadas como vistas en el chat) y marca `in_watchlist: true`.

---

## 2. Lo que falta del motor de Letterboxd (`ml/engine/`)

1. **E9 — Palabras distintivas (`ml/engine/review_words.py`):**
   - Falta implementar los cambios de E9: unidad por franquicia vs. película (regla prerregistrada en D-244 / PR `#206`), descuento de palabras presentes en sinopsis/keywords/título y nombres propios del catálogo, y conectarlo dentro de `build_viewer_evidence`.
2. **Capa 2 — Retrato (`ml/engine/viewer_portrait.py`):**
   - El módulo todavía no existe. Falta `build_portrait(evidence, *, llm=True) -> ViewerPortrait` para que el modelo chico nombre y redacte `facets[]`, `repels[]`, `drift`, `blind_spots[]` y `vocabulary[]` con validación de `evidence_ids` y plantilla determinista de respaldo.
3. **Validación (`PLAN.md` §4):**
   - Correr las pruebas V1–V6 sobre los exports reales (estabilidad E5 por mitades, corte E2, `fit_check` V3, palabras V4 y prueba a ciegas de 3 brazos V5).

---

## 3. Aspectos del agente que quedan sin conectar todavía

1. **Generación de `ViewerPortrait` al importar:**
   - `POST /onboarding/letterboxd` hoy llena `ViewerContext(evidence=evidence)` con `portrait=None`. Cuando exista `build_portrait(evidence)`, falta llamarlo ahí (o en un `POST /profile/import` dedicado) para poblar `viewer.portrait` y activar el vocabulario propio en el prompt.
2. **Proyección PCA numérica en `fit_check`:**
   - Hoy `fit_check_tool` cruza tags del genome, géneros, estado visto/watchlist y favoritas/rechazos de E3. Cuando esté estable el contrato de las componentes PCA de E5, falta sumar la proyección numérica de la película sobre las componentes de `E5.taste` y los 3 vecinos más cercanos dentro de lo visto por el usuario.
3. **Copiloto por voz (`backend/copilot_live.py`):**
   - `viewer` y `watchlist` están conectados en `POST /copilot/agent` y `POST /copilot/agent/stream` (chat). Falta pasar `viewer`, `seen` y `watchlist` también en el WebSocket `/copilot/live` y su fallback de audio (`_fallback_audio_generate_content`).
4. **Correcciones del usuario y UI de Retrato (`frontend/`):**
   - `ViewerContext.corrections` ya es soportado por el prompt y por `viewer_profile`, pero falta la interfaz en `frontend/` para que el usuario edite/confirme su corte de etapa o agregue correcciones, y la página "Retrato" cuando el esquema de `ViewerPortrait` quede congelado.
