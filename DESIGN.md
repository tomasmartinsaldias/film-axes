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
| `AppHeader` | Cabecera compacta con enlace al inicio, marca activa y selector en vivo entre **Sala Sur** y **Cinedoc**. |
| `LandingView` | Portada en una sola pantalla sin scroll: titular, dos acciones (*Test rápido* / *Importar Letterboxd*) y vista previa animada de los 7 ejes. |
| `BinaryDuelCard` | Pregunta "¿Con cuál te quedás?" (*la hayas visto o no*). En desktop, dos pósters `2:3` enfrentados en altura bloqueada al viewport (`100dvh`, sin scroll vertical), atajos `1`/`2`/flechas, "Las dos", "Ninguna", "Saltar duelo" y "Ya la vi". En mobile (`<= 767px`), tarjeta única a pantalla completa (`100dvh`) con barra inferior tipo red social (`MobileBottomNav`), swipe izquierda/derecha (*No* / *Me gusta*) y botón independiente "Ya la vi". |
| `MobileBottomNav` | Barra de navegación inferior fija en mobile estilo red social (`Explorar`, `Descubrite`, `Copiloto`, `Sorpresa`, `Perfil` en el recomendador; `Inicio`, `Descubrir`, `Importar`, `Tema` en el onboarding). |
| `StreamingHero` | Cabecera destacada tipo plataforma de streaming (100% por tokens del tema) para la primera recomendación de *En tu Zona Óptima*, en el orden fijo: imagen -> título -> descripción -> dónde verla -> por qué te la recomendamos. |
| `TrailerFeed` | Sección **Descubrite** estilo reel a pantalla única sin scroll (`100dvh`), con tráiler embebido o imagen/backdrop TMDB, orden fijo de ficha, swipe estilo Tinder (*Me gusta* / *No me interesa*), botón independiente *Ya la vi* y acceso directo a *Afinar algoritmo*. |
| `DivergingBarChart` | Barras horizontales divergentes desde `0` en `--font-mono`, superposición opcional de marcador en diamante (crítico o película) y franjas de confianza del 90% (`BayesState.sigma`) con etiqueta «abierto» si cruza `0`. |
| `IdentityCard` | Arquetipo, `DivergingBarChart`, **Tu voz en reseñas** (`review_voice` cuando existe), resumen del import, **Críticos de referencia** interactivos, **Seguir afinando (hasta 20 duelos)** y toggle de formato vertical. |
| `ZipDropzone` | Guía en 3 pasos para exportar desde Letterboxd, validación cliente (`.zip`, ≤ 20 MB), estado de carga y CTA al test rápido ante `422 not_enough_signal`. |
| `RecommendationRail` / `RecommendationCard` | 5 carriles (*En tu Zona Óptima*, *Estrenos para vos*, *Fuera de tu Radar*, *Un Paso Afuera* con aviso explícito D-92 si queda vacío, y *Tu Watchlist Ordenada* con lista de títulos sin puntuar), badge «Quizás no la conozcas», motivos cortos y botón rápido *Ya la vi*. |
| `FilmDetailModal` | Ficha completa en orden fijo: tráiler YouTube embebido (o backdrop/póster + búsqueda YouTube), título + metadatos, descripción (`GET /films/{tconst}`), dónde verla con links directos por plataforma, comparación `DivergingBarChart`, motivos cortos, anclas y botón "Ya la vi (ocultar)". |
| `CopilotDrawer` | Panel lateral "Copiloto" con chips editables/eliminables antes de aplicar resultados (referencias, ajustes de ejes y filtros), banner honesto en fallback determinista y síntesis narrativa con grounding. |
| `SurpriseModal` | Modal "Sorprendeme" con modos *Algo para mí* y *Sacame de mi zona*, exclusión de ya mostradas en sesión y manejo de `404 no_candidates`. |
| `PilotPanel` | Panel oculto activado solo con `?pilot=1` para registrar métricas del piloto (§7.4) y descargar `pilot.csv` y `pilot_vectors.csv` sin PII. |
