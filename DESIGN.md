---
status: seed
theming: white-label
---

# film-axes — sistema de diseño

Este archivo fija **lo que no cambia entre clientes**: las reglas del producto y qué tokens puede personalizar cada empresa. **No define una estética**: colores, tipografías y dirección visual salen del tema de cada cliente. Para la demo hay una propuesta en [`design/tema-demo-sugerido.md`](design/tema-demo-sugerido.md), que es **solo una sugerencia** y todavía no se eligió.

El contexto de producto está en [`PRODUCT.md`](PRODUCT.md). Cuando exista el frontend, se regenera con `/impeccable document` (AGENTS.md §5).

## White-label: qué cambia y qué no

| Capa | Ejemplos | ¿Cambia según el cliente? |
| --- | --- | --- |
| **Producto** | Barras divergentes, carriles, explicaciones, flujo de duelos, jerarquía, accesibilidad | **No.** Es lo que vendemos |
| **Marca** | Acento, logo, tipografía de títulos, modo claro u oscuro | **Sí**, por tema |

**Implementación:** todos los valores visuales son variables CSS (`--color-accent`, `--font-display`…) cargadas desde un archivo de tema por cliente (`frontend/src/themes/<cliente>.css` o equivalente). Ningún componente usa colores ni fuentes hardcodeados. La demo trae al menos dos temas de marcas ficticias para poder cambiarlos en vivo.

## Tokens que define cada tema

| Token | Uso | Regla |
| --- | --- | --- |
| `--color-background`, `--color-surface`, `--color-surface-raised`, `--color-border` | Fondos y separadores | Neutros. Los pósters mandan |
| `--color-text`, `--color-text-muted` | Texto | ≥ 4.5:1 sobre todos los fondos (WCAG AA) |
| `--color-accent`, `--color-accent-contrast` | CTA principal, foco, selección | El único color de marca |
| `--font-display` | Títulos de películas, arquetipo, encabezados de carril | Puede ser la tipografía del cliente |
| `--font-body` | UI, explicaciones, chat | Legible en tamaños chicos y en proyector |
| `--radius-*` | Bordes | Escala chica (2–3 valores) |

## Tokens fijos del producto (no los cambia el cliente)

| Token | Regla |
| --- | --- |
| `--color-pole-positive`, `--color-pole-negative` | Par apto para daltonismo, con ≥ 4.5:1 sobre fondo claro y oscuro. Ninguno de los dos se lee como "bien" o "mal" (nada de rojo contra verde). Se usan **solo** en las barras divergentes y en los porcentajes por eje. **Valores a definir por el equipo.** |
| `--font-mono` | Números (porcentajes, scores, años), con cifras tabulares |
| Espaciado | Base de 4 px |

## Reglas del producto

- **Explicación siempre visible:** ninguna recomendación aparece sin sus ejes principales y sus películas ancla.
- **Barras divergentes:** nacen de un `0` central marcado, con etiquetas de ambos polos siempre visibles (salen de `GET /meta/axes`). Nada de gráficos radar ni de torta (doc 6).
- **Pósters en 2:3**, como protagonistas. Carriles horizontales con scroll.
- **La tarjeta de identidad** se puede capturar en formato vertical para compartir.
- **Accesibilidad:** contraste AA como mínimo, foco visible y `prefers-reduced-motion`.
- **Idioma:** castellano rioplatense, con voseo.

## Componentes

| Componente | Comportamiento |
| --- | --- |
| `BinaryDuelCard` | Pregunta "¿Con cuál te quedás?" (*la hayas visto o no*). Dos pósters grandes enfrentados; respuestas secundarias "Las dos", "Ninguna" y "Saltar"; un "Ya la vi" opcional por póster. Progreso visible (máximo 10). Elegir tiene que sentirse instantáneo (doc 4 §4.2). |
| `DivergingBarChart` | Ver *Reglas del producto*. El valor va en `--font-mono`. Puede superponer un segundo marcador (usuario frente a una película o un crítico). |
| `RecommendationRail` | Título del carril y una línea que explica por qué existe. Al hover o al tocar un póster aparecen sus 2 ejes principales. |
| `RecommendationCard` / explicación | Porcentajes por eje en orden, películas ancla como miniaturas y la marca de "desvío del consenso" cuando corresponde. |
| `ZipDropzone` | Instrucciones de cómo exportar desde Letterboxd, estado de carga (1.5–3 s) y el resultado `matched / unmatched` dicho con honestidad. |
| `CopilotDrawer` | Muestra qué entendió el copiloto (filtros, tema, películas de referencia) como chips editables antes de los resultados. Si cae al fallback, lo dice. |
| Botón "Sorprendeme" | Secundario pero siempre a mano. Ofrece *Algo para mí* y *Sacame de mi zona*. Revela una sola película grande, con su explicación. |
