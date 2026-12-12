---
status: seed
colors:
  background: "#111113"
  surface: "#1A1A1D"
  surface-raised: "#232327"
  border: "#2E2E33"
  text: "#EDEDED"
  text-muted: "#A1A1AA"
  accent: "#E8E4D8"
  accent-contrast: "#111113"
  pole-positive: "#E0A040"
  pole-negative: "#5B9BE0"
  danger: "#E5484D"
fonts:
  display: "Fraunces, Georgia, serif"
  body: "IBM Plex Sans, system-ui, sans-serif"
  mono: "IBM Plex Mono, ui-monospace, monospace"
font-sizes:
  xs: "0.75rem"
  sm: "0.875rem"
  base: "1rem"
  lg: "1.25rem"
  xl: "1.75rem"
  2xl: "2.5rem"
radius:
  sm: "4px"
  md: "8px"
  lg: "12px"
spacing-unit: "4px"
---

# film-axes — sistema visual (semilla)

**Es una semilla:** fija una dirección, no una implementación. Cuando exista el frontend, Ian corre `/impeccable document` para regenerarlo a partir del código real. El contexto de producto está en [`PRODUCT.md`](PRODUCT.md).

## Dirección

Una **cinemateca editorial**, no un clon de Netflix. Fondo oscuro como una sala, los pósters como protagonistas y la tipografía con carácter de revista de cine. La información (ejes, porcentajes, explicaciones) se presenta con la claridad de un buen gráfico, no con adornos.

**Anti-referencias:**
- Grillas genéricas de streaming con rojo de marca y autoplay.
- La estética típica de "app de IA": gradientes violetas, glassmorphism, brillos, emojis decorativos.
- Gráficos radar o de torta para los ejes.
- Cards dentro de cards, sombras pesadas, todo centrado.

## Color

- **Neutros oscuros** (`background`, `surface`, `surface-raised`) para que manden los pósters.
- **`accent`** es el único color de marca, y es el que reemplaza el cliente en el white-label. Por defecto es un crema neutro, para no competir con los polos. Se usa en el CTA principal, en el foco y en la selección.
- **Polos de los ejes:** `pole-positive` (ámbar) y `pole-negative` (azul). Es un par apto para daltonismo y ninguno de los dos se lee como "bien" o "mal". Se usan **solo** en las barras divergentes y en los porcentajes de cada eje, nunca como color decorativo.
- Todo texto sobre fondo cumple WCAG AA (≥ 4.5:1), y mejor AAA para la demo en proyector.

## Tipografía

- **`display` (Fraunces):** títulos de películas, nombre del arquetipo y encabezados de los carriles.
- **`body` (IBM Plex Sans):** UI, explicaciones y chat.
- **`mono` (IBM Plex Mono):** números (porcentajes por eje, scores, años), con cifras tabulares.
- La escala tiene pocos tamaños (ver frontmatter). La jerarquía sale del peso y del espacio, no de multiplicar tamaños.

## Layout

- Base de 4 px. Carriles horizontales con scroll y pósters en proporción 2:3.
- La tarjeta de identidad tiene que poder capturarse en formato vertical (para compartir) sin perder legibilidad.
- Mobile y desktop. La demo se hace en desktop con proyector.

## Componentes clave

| Componente | Notas de diseño |
| --- | --- |
| `BinaryDuelCard` | Dos pósters grandes enfrentados y un "No vi ninguna" discreto. Progreso visible (paso n de 8). Elegir tiene que sentirse instantáneo. |
| `DivergingBarChart` | Un `0` central marcado, etiquetas de ambos polos siempre visibles y el valor en `mono`. Puede superponer un segundo marcador (usuario frente a una película o un crítico). |
| `RecommendationRail` | El título del carril en `display` y una línea de por qué existe el carril. Cada póster muestra al hover o al tocar sus 2 ejes principales. |
| `RecommendationCard` / explicación | Los porcentajes por eje en orden, las películas ancla como miniaturas y la marca de "desvío del consenso" cuando corresponde. |
| `ZipDropzone` | Instrucciones de cómo exportar desde Letterboxd, estado de carga (1.5–3 s) y el resultado `matched / unmatched` dicho con honestidad. |
| `CopilotDrawer` | Muestra qué entendió el copiloto (filtros, tema, películas de referencia) como chips editables, antes de los resultados. Si cae al fallback, lo dice. |
| Botón "Sorprendeme" | Secundario pero siempre a mano. Revela una sola película grande, con su explicación. |

## Movimiento

Poco y con propósito: la entrada de las barras al revelar el perfil (el momento *Wrapped*) y las transiciones entre duelos. Respetar `prefers-reduced-motion`.
