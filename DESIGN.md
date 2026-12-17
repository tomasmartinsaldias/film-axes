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
- **Una sola ruta:** `/` es el copiloto (D-231). Las pantallas del recomendador (`/onboarding`, `/importar`, `/explorar`, `/descubrite`, `/perfil`) se retiraron y quedan en el historial de git.
- **Accesibilidad:** contraste AA como mínimo, `:focus-visible` con `--color-accent`, cierre con `Escape` en modales/drawers y `prefers-reduced-motion`.
- **Idioma:** castellano rioplatense, con voseo.

## Componentes implementados

| Componente | Comportamiento |
| --- | --- |
| `AppHeader` | Barra superior con logo y marca, sin navegación ni cuenta (D-231). Estilos desde las variables del tema. |
| `DivergingBarChart` | Barras horizontales divergentes desde `0` en `--font-mono`, superposición opcional de marcador en diamante (crítico o película) y franjas de confianza del 90% (`BayesState.sigma`) con etiqueta «abierto» si cruza `0`. |
| `FilmDetailModal` | Ficha completa (`z-[60]` para abrirse por encima de `CopilotDrawer`, `WishlistDrawer` y `SurpriseModal`; pantalla completa edge-to-edge en mobile, modal en desktop) con imagen/backdrop inicial y tráiler YouTube grande bajo demanda (`100%` del ancho del modal en proporción `16:9` exacta sin alturas fijas ni barras negras sobrantes, con barra de controles arriba y link directo a YouTube, solo al pulsar *Ver tráiler*), **Películas ancla de tu historial** clickeables, **Explorar con el Copiloto desde esta película** (*Parecidas a esta*, *Más luminosa*, *Más intensa*, *Más corta*, 0 tokens LLM), acciones *Quiero ver*, *Ya la vi (ocultar)*, *Me gustó* y *No me interesa*, y grilla inferior de **Películas similares** clickeables. |

## Reseñas cargadas por el Copiloto

- La tool `log_watched_film` guarda cada película vista en `film-axes:film-reviews` (`frontend/src/lib/storage.ts`): `Record<string, LoggedFilmEntry[]>` por `tconst`, con `{ tconst, title, year, rating, review, logged_at, film }`. Sin pantalla de perfil (D-231), por ahora solo se confirma con el aviso del chat.
