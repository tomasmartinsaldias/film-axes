---
status: active
theming: white-label
---

# film-axes — sistema de diseño

Este archivo documenta **lo que no cambia entre clientes** (las reglas del producto, los tokens fijos y el comportamiento de los componentes) junto con la configuración implementada en `frontend/src/themes/`.

El contexto de producto está en [`PRODUCT.md`](PRODUCT.md).

## White-label: qué cambia y qué no

| Capa | Ejemplos | ¿Cambia según el cliente? |
| --- | --- | --- |
| **Producto** | Barras divergentes, carriles, explicaciones, flujo de duelos, jerarquía, accesibilidad | **No.** Es lo que vendemos |
| **Marca** | Acento, logo, tipografía de títulos, modo claro u oscuro | **Sí**, por tema |

**Implementación:** todos los valores visuales son variables CSS cargadas desde `frontend/src/themes/` y seleccionables en vivo desde `AppHeader` (`ThemeProvider` + `localStorage` con script pre-render en `layout.tsx`). Ningún componente usa colores ni fuentes hardcodeados.

### Temas implementados para la demo

1. **Sala Sur (`frontend/src/themes/sala-sur.css`, por defecto):** modo oscuro editorial de cinemateca (`#111113` / `#1A1A1D` / `#232327`), acento crema neutro (`#E8E4D8`), display `Fraunces Variable`, cuerpo `IBM Plex Sans`.
2. **Cinedoc (`frontend/src/themes/cinedoc.css`):** modo claro editorial (`#F7F5F0` / `#FFFFFF` / `#EFECE4`), acento terracota (`#8C2D19`), display `Plus Jakarta Sans Variable`, cuerpo `IBM Plex Sans`.

Todas las tipografías (`@fontsource-variable/fraunces`, `@fontsource-variable/plus-jakarta-sans`, `@fontsource/ibm-plex-sans`, `@fontsource/ibm-plex-mono`) se empaquetan localmente en `frontend/src/app/layout.tsx` sin depender de Google Fonts en build/runtime.

## Tokens que define cada tema

| Token | Uso | Regla |
| --- | --- | --- |
| `--color-background`, `--color-surface`, `--color-surface-raised`, `--color-border` | Fondos y separadores | Neutros. Los pósters mandan |
| `--color-text`, `--color-text-muted` | Texto | ≥ 4.5:1 sobre todos los fondos (WCAG AA) |
| `--color-accent`, `--color-accent-contrast` | CTA principal, foco, selección | El único color de marca |
| `--font-display` | Títulos de películas, arquetipo, encabezados de carril | Definida por tema |
| `--font-body` | UI, explicaciones, chat | Legible en tamaños chicos y en proyector |

## Tokens fijos del producto (`frontend/src/themes/tokens.css`)

| Token | Valor / Regla |
| --- | --- |
| `--color-pole-positive`, `--color-pole-negative` | Oscuro: `#E0A040` (ámbar) vs. `#5B9BE0` (azul cobalto). Claro: `#9A5B00` vs. `#1D5FA7`. Par apto para daltonismo con ≥ 4.5:1 sobre ambos fondos, usado **solo** en las barras divergentes y en las barras de contribución por eje |
| `--color-media-scrim`, `--color-media-scrim-mid`, `--color-media-text`, `--color-media-text-muted`, `--color-media-pill-bg`, `--color-media-pill-border` | Contraste oscuro translúcido + texto marfil fijo para botones, metadatos y badges superpuestos sobre imágenes/pósters en cards streaming, Hero y modal Sorprendeme, garantizando legibilidad AA tanto en **Sala Sur** como en **Cinedoc** |
| `--font-mono` | `IBM Plex Mono` con `tabular-nums` para puntajes, porcentajes, años y duración |
| `--radius-sm` / `--radius-md` / `--radius-lg` | `4px` / `8px` / `12px` |

## Reglas del producto

- **Explicación siempre visible:** ninguna recomendación aparece sin sus ejes principales y sus películas ancla (o procedencia de equipo en *Estrenos para vos*).
- **Barras divergentes:** nacen de un `0` central marcado, con etiquetas de ambos polos siempre visibles (desde `GET /meta/axes`). Nada de gráficos radar ni de torta.
- **Pósters en 2:3**, como protagonistas (`FilmPoster`), integrados visualmente con gradientes de token hacia la información (`RecommendationCard`, `StreamingHero`, `FilmDetailModal`).
- **Sin barras de scroll ni íconos decorativos de IA:** scrollbars ocultos vía CSS (`tokens.css`) y notas editoriales con texto tabular (`IMDb X.X`) sin emojis ni íconos de estrella o destellos.
- **Navegación con rutas reales:** `/`, `/onboarding`, `/importar`, `/explorar`, `/descubrite` y `/perfil` sincronizadas con `history` para soportar Atrás/Adelante del navegador.
- **Tarjeta de identidad compartible:** toggle de formato vertical (`max-w-md`) en `IdentityCard`.
- **Accesibilidad:** contraste AA como mínimo, `:focus-visible` con `--color-accent`, cierre con `Escape` en modales/drawers y `prefers-reduced-motion`.
- **Idioma:** castellano rioplatense, con voseo.

## Componentes implementados

| Componente | Comportamiento |
| --- | --- |
| `AppHeader` | Barra de navegación sticky única (`max-w-[1600px]`): marca + navegación horizontal subrayada en desktop (`Explorar`, `Descubrite`, `Tu Perfil`), input dual **Buscador + Copiloto** conectado a `GET /films/search` (soporta títulos en castellano/AKA, errores de tipeo y similitud semántica con etiqueta *Por similitud*, apertura directa de ficha y botón *Similares*) y a `POST /copilot/chat` con indicador de carga visible en pantalla, accesos rápidos (`Filtros`, `Mi lista`, `Sorprendeme`, panel del Copiloto, arquetipo) y selector entre **Sala Sur** y **Cinedoc**. |
| `LandingView` | Portada en una sola pantalla sin scroll: titular, dos acciones (*Test rápido* / *Importar Letterboxd*) y vista previa animada de los 7 ejes. |
| `ColdStartFavoritesStep` | Paso previo opcional de `/onboarding` antes de los duelos (*"Elegí 3 a 5 películas que te encanten"*): buscador en vivo con `GET /films/search` (soporta títulos en castellano/AKA), chips rápidos de búsqueda, bandeja removible de hasta 5 elegidas (`2:3` mini póster) y botón siempre visible *Omitir y pasar a los duelos*. |
| `BinaryDuelCard` | Duelos binarios usados en `/onboarding` (¿Con cuál te quedás?) y en `/descubrite` desktop (misma funcionalidad bayesiana y estética). En `/onboarding`, corre en modo abierto por etapas sin corte automático (`7`: *Perfil inicial*, `20`: *Perfil afinado*, `50`: *Perfil fino*) con pausa de decisión para ver recomendaciones o seguir afinando, e indicador de etapa y precisión relativa `(1 - u) / (1 - 0.36)` (en `/descubrite` termina el bloque mostrando **¡Terminaste!** y pasa al deck continuo). Incluye botón no invasivo **Conocer** (desktop y mobile) con sinopsis, estilo por ejes, botón **Ver tráiler** bajo demanda y opción *No la conozco*. En desktop, altura bloqueada al viewport (`100dvh`, sin scroll); en mobile (`/onboarding`), tarjeta única a pantalla completa estilo Tinder. |
| `DiscoveryCardDeck` | Feed continuo de `/descubrite` (y principal en mobile `<= 767px`): en mobile funciona como Reels/Tinder limpio sobre una sola película por vez con póster/backdrop y botón central **Play** (sin montar `<iframe>` hasta que el usuario lo abre mediante el portal `MobileTrailerModal` a `100vw` en `document.body`; máximo 1 activo y metadata pre-cargada solo para la actual y la siguiente), gestos `←` *Me interesa*, `→` *No me interesa*, `↑` *Saltar*, botón *Ya la vi* con confirmación rápida (*¿Te gustó?* → *Me gustó* / *No me gustó*) y cola mezclada persistida en `localStorage` para no repetir películas ya votadas o saltadas. |
| `MobileTrailerModal` | Portal en `document.body` para reproducción de tráilers en mobile (`<= 767px`) usado en `DiscoveryCardDeck` y `BinaryDuelCard` (*Conocer*), escapando de contenedores con `backdrop-filter`/`overflow-hidden` para garantizar reproductor `100vw` (`w-screen`, `16:9`) con cierre por botón o tecla `Escape`. |
| `MobileBottomNav` | Barra de navegación inferior fija en mobile estilo red social (`Explorar`, `Descubrite`, `Copiloto`, `Sorpresa`, `Perfil` en el recomendador; `Inicio`, `Descubrir`, `Importar`, `Tema` en el onboarding). |
| `StreamingHero` | Billboard minimalista `100vw` sin bordes al estilo HBO/Prime con artwork edge-to-edge fundido al fondo, info esencial superpuesta (título, sinopsis corta, hasta 2 proveedores y 1 motivo principal) y barra de acciones limpia (*Ver ficha* + íconos *Quiero ver*, *Me gustó* y *No me interesa*). |
| `TrailerFeed` | Componente reel opcional con tráiler embebido/backdrop TMDB y acciones Tinder (*Me gusta* / *No me interesa* / *Ya la vi*). |
| `DivergingBarChart` | Barras horizontales divergentes desde `0` en `--font-mono`, superposición opcional de marcador en diamante (crítico o película) y franjas de confianza del 90% (`BayesState.sigma`) con etiqueta «abierto» si cruza `0`. |
| `IdentityCard` | Arquetipo, `DivergingBarChart`, **Tu voz en reseñas**, resumen del import, **Películas vistas y feedback** (*Me gustó* / *No* para ajustar el algoritmo en vivo), **Críticos de referencia** interactivos, **Seguir afinando** y toggle de formato vertical. |
| `ZipDropzone` | Guía en 3 pasos para exportar desde Letterboxd, validación cliente (`.zip`, ≤ 20 MB), estado de carga y CTA al test rápido ante `422 not_enough_signal`. |
| `RecommendationRail` / `RecommendationCard` | 5 carriles estables (no se reordenan en vivo al marcar *Me gustó* / *No me interesa* / *Quiero ver* en `/explorar`, evitando saltos mientras explorás) con cards `aspect-[4/5]`, botón ícono *Quiero ver* flotando arriba a la derecha, superficie clickeable para abrir la ficha y barra inferior limpia con *Me gustó* (*ya la vi y me gustó*) y *No me interesa* (solo íconos en mobile, con etiqueta en desktop hover) más chevron de info en mobile. |
| `FilmDetailModal` | Ficha completa (`z-[60]` para abrirse por encima de `CopilotDrawer`, `WishlistDrawer` y `SurpriseModal`; pantalla completa edge-to-edge en mobile, modal en desktop) con imagen/backdrop inicial y tráiler YouTube grande bajo demanda (`100%` del ancho del modal en proporción `16:9` exacta sin alturas fijas ni barras negras sobrantes, con barra de controles arriba y link directo a YouTube, solo al pulsar *Ver tráiler*), **Películas ancla de tu historial** clickeables, **Explorar con el Copiloto desde esta película** (*Parecidas a esta*, *Más luminosa*, *Más intensa*, *Más corta*, 0 tokens LLM), acciones *Quiero ver*, *Ya la vi (ocultar)*, *Me gustó* y *No me interesa*, y grilla inferior de **Películas similares** clickeables. |
| `WishlistDrawer` | Panel lateral **Mi lista** accesible desde el navbar con las películas guardadas vía *Quiero ver*, con acciones rápidas *Ver ficha*, *Me gustó*, *Ya la vi* y *Quitar*. |
| `CopilotSessionPanel` | Panel limpio de sesión activa debajo del Hero en `/explorar` con narrativa del Copiloto, píldoras clickeables de películas recomendadas para abrir su ficha al instante, chips editables para recalcular sin gastar consultas de API, comparación visual en vivo en `DivergingBarChart` (*Tu perfil* vs. *Sesión actual*) y botón *Volver a mi perfil habitual*. |
| `CopilotDrawer` | Panel lateral "Copiloto" desde el navbar con chips editables/eliminables antes de aplicar resultados, hasta 6 cards clickeables para abrir ficha encima (`FilmDetailModal`), banner honesto en fallback determinista y síntesis narrativa con grounding. |
| `SurpriseModal` | Modal "Sorprendeme" tipo streaming con sinopsis, proveedores, póster/título clickeables, botón *Ver ficha*, *Otra sorpresa*, *Ya la vi*, *Me gustó* y *No me interesa*, modos *Algo para mí* y *Sacame de mi zona*, exclusión de ya mostradas y manejo de `404 no_candidates`. |
| `PilotPanel` | Panel oculto activado solo con `?pilot=1` para registrar métricas del piloto (§7.4) y descargar `pilot.csv` y `pilot_vectors.csv` sin PII. |

## Pendiente para Rol 3 (Frontend — `/perfil`)

- **Estrellas y reseñas cargadas por el Copiloto:** la tool `log_watched_film` del Copiloto (`CopilotChatView`) ya persiste automáticamente cada película vista en `localStorage`:
  - `film-axes:profile`: agrega el `tconst` a `user.seen` y el puntaje `0..5` (en pasos de `0.5`) a `user.ratings`.
  - `film-axes:feedback-history`: agrega la entrada en `FeedbackEntry` para que aparezca en **Películas vistas y feedback** dentro de `IdentityCard`.
  - `film-axes:film-reviews` (`loadFilmReviews()` en `frontend/src/lib/storage.ts`): guarda `Record<string, LoggedFilmEntry[]>` indexado por `tconst` con `{ tconst, title, year, rating, review, logged_at, film }`, permitiendo múltiples reseñas fechadas de una misma película en distintos momentos.
- **Qué falta conectar en `IdentityCard` (`/perfil`):** leer `loadFilmReviews()` para mostrar visualmente las estrellas (`0..5`), la fecha (`logged_at`) y el historial de reseñas de cada película cargada desde el chat. Hoy el perfil muestra la película en la lista de vistas/feedback, pero todavía no renderiza las estrellas ni las reseñas.
