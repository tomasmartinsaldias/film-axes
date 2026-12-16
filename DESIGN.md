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
| `AppHeader` | Barra de navegación sticky única (`max-w-[1600px]`): marca + navegación horizontal subrayada en desktop (`Explorar`, `Descubrite`, `Tu Perfil`), accesos rápidos (`Filtros`, `Sorprendeme`, `Copiloto`, arquetipo) y selector en vivo entre **Sala Sur** y **Cinedoc**. |
| `LandingView` | Portada en una sola pantalla sin scroll: titular, dos acciones (*Test rápido* / *Importar Letterboxd*) y vista previa animada de los 7 ejes. |
| `BinaryDuelCard` | Duelos binarios usados tanto en `/onboarding` (¿Con cuál te quedás?) como en `/descubrite` (misma funcionalidad bayesiana y estética, sin límite de 10). En desktop, dos pósters `2:3` enfrentados en altura bloqueada al viewport (`100dvh`, sin scroll vertical), atajos `1`/`2`/`b`/`n`/`s`/flechas, "Las dos", "Ninguna", "Saltar duelo" y "Ya la vi". En mobile (`<= 767px`), tarjeta única a pantalla completa (`100dvh`) con swipe izquierda/derecha (*No* / *Me gusta*) y botón independiente "Ya la vi". |
| `MobileBottomNav` | Barra de navegación inferior fija en mobile estilo red social (`Explorar`, `Descubrite`, `Copiloto`, `Sorpresa`, `Perfil` en el recomendador; `Inicio`, `Descubrir`, `Importar`, `Tema` en el onboarding). |
| `StreamingHero` | Billboard minimalista `100vw` sin bordes al estilo HBO/Prime con artwork edge-to-edge fundido al fondo, info esencial superpuesta (título, sinopsis, proveedores, motivos) y botones de acción directa (`Ver ficha`, `Ir a Descubrite`, `Me gustó`, `Ya la vi`, `No me interesa`). |
| `TrailerFeed` | Componente reel opcional con tráiler embebido/backdrop TMDB y acciones Tinder (*Me gusta* / *No me interesa* / *Ya la vi*). |
| `DivergingBarChart` | Barras horizontales divergentes desde `0` en `--font-mono`, superposición opcional de marcador en diamante (crítico o película) y franjas de confianza del 90% (`BayesState.sigma`) con etiqueta «abierto» si cruza `0`. |
| `IdentityCard` | Arquetipo, `DivergingBarChart`, **Tu voz en reseñas**, resumen del import, **Películas vistas y feedback** (*Me gustó* / *No* para ajustar el algoritmo en vivo), **Críticos de referencia** interactivos, **Seguir afinando** y toggle de formato vertical. |
| `ZipDropzone` | Guía en 3 pasos para exportar desde Letterboxd, validación cliente (`.zip`, ≤ 20 MB), estado de carga y CTA al test rápido ante `422 not_enough_signal`. |
| `RecommendationRail` / `RecommendationCard` | 5 carriles con cards streaming proporcionadas (`aspect-[4/5]`), texto e íconos sobre el póster con `--color-media-scrim`, detalle revelado en hover desktop (y expandible con toque en mobile) y botones rápidos *Ver ficha*, *Ya la vi*, *Me gustó* y *No me interesa* sobre la imagen. |
| `FilmDetailModal` | Ficha completa en orden fijo con imagen/backdrop inicial y tráiler YouTube a demanda (solo al pulsar *Ver tráiler*), título + metadatos, descripción (`GET /films/{tconst}`), dónde verla con links directos por plataforma, comparación `DivergingBarChart`, motivos cortos, **Películas ancla de tu historial** clickeables para navegar entre fichas (con botón *Volver*) y acciones *Ya la vi (ocultar)*, *Me gustó* y *No me interesa*. |
| `CopilotDrawer` | Panel lateral "Copiloto" con chips editables/eliminables antes de aplicar resultados (referencias, ajustes de ejes y filtros), banner honesto en fallback determinista y síntesis narrativa con grounding. |
| `SurpriseModal` | Modal "Sorprendeme" tipo streaming con sinopsis, proveedores, póster/título clickeables, botón *Ver ficha*, *Otra sorpresa*, *Ya la vi*, *Me gustó* y *No me interesa*, modos *Algo para mí* y *Sacame de mi zona*, exclusión de ya mostradas y manejo de `404 no_candidates`. |
| `PilotPanel` | Panel oculto activado solo con `?pilot=1` para registrar métricas del piloto (§7.4) y descargar `pilot.csv` y `pilot_vectors.csv` sin PII. |
