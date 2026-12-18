---
status: provisional
theming: single-brand
---

# Lette — sistema de diseño (base provisoria)

Versión provisoria escrita el 17/12/2026, antes del rediseño. Fija lo que ya está decidido y deja marcado lo que se define al construir. Cuando exista el código nuevo se regenera con `/impeccable document`, a partir de lo construido.

El contexto de producto y la marca están en [`PRODUCT.md`](PRODUCT.md) (*Brand Commitments*); la decisión, en D-243 de [`decisiones.md`](decisiones.md).

## Qué cambió respecto de la versión anterior

- **Se abandona el white-label** en la UI: hay una sola marca, **Lette**. Los temas `Sala Sur` y `Cinedoc`, el selector de tema en el header y la regla de "nada de color de marca hardcodeado" por cliente dejan de valer.
- **Se abandona el cine noir oscuro** del chat anterior como dirección. La app elige su propio mundo; la dirección de arte del video (`lette-art-direction`) no la obliga.
- Las pantallas son el **chat del copiloto**, la **carga del export de Letterboxd** y el **retrato del espectador**. Una sola ruta (`/`), se entra directo al chat.

> Hasta que el rediseño llegue a `frontend/`, `frontend/src/themes/` sigue con los temas viejos. Es código heredado: no se extiende ni se toma como referencia visual.

## Marca (decidido)

- **Nombre:** Lette. En la UI el chat se llama **copiloto** (nunca "IA" ni "asistente").
- **Logo:** la oruga, con los tres círculos de Letterboxd (naranja → verde → celeste, con las dos intersecciones blancas), antenas y colita enrulada. **Sin cara** en la app (sin ojos, sonrisa ni mejillas); se redibuja en vector. Los colores de Letterboxd son punto de partida, no paleta obligatoria.
- **Mariposa del copiloto:** medio translúcida y adulta, diseñada de cero. **Sin retrato se ve dibujada en lápiz o lapicera, sin pintar.** El retrato de Letterboxd la pinta: color, textura, forma y tamaño salen de él.
- **No se cuenta** la historia de la oruga que se transforma: se sugiere, no se explica.

## Lo que no puede pasar

- Que se vea infantil.
- Que parezca una app de IA genérica (gradientes violetas, brillos, burbujas de chat estándar, íconos de destellos).
- Que vuelva al cine noir oscuro del chat anterior.
- Que se confunda con la interfaz de Letterboxd.

## Reglas del producto (siguen valiendo)

- **Evidencia siempre visible:** ninguna película aparece sin su motivo (tags del genome con su percentil, trama o diálogo). La UI solo muestra películas que vienen del backend.
- **Pósters en 2:3** (`FilmPoster`), como protagonistas.
- **La espera se muestra:** el copiloto tarda decenas de segundos y eso es parte de la experiencia.
- **Barras divergentes:** si se usan, nacen de un `0` central con ambos polos etiquetados, y nada de radar ni torta. Los dos polos son igual de válidos: ningún color los marca como "bueno" o "malo".
- **Idioma:** castellano rioplatense con voseo.
- **Accesibilidad:** contraste AA como mínimo y legible en proyector, `:focus-visible` visible, cierre con `Escape` en modales y paneles, `prefers-reduced-motion` respetado. La translucidez y el movimiento de la mariposa no pueden comprometer la lectura.
- **Valores visuales como variables CSS** (color, tipografía, radios, espaciado): ya no por cliente, sino para mantener un solo sistema coherente.
- **Sin barras de scroll visibles** y sin íconos decorativos de IA.

## Dirección elegida (D-244)

Muestrario de gelatinas de iluminación. Tokens en `frontend/src/themes/lette.css`.

- **Color:** modo claro, fondo blanco frío y tinta grafito. Gelatinas ámbar, verde, celeste, magenta y azul congo, saturadas, solo como campos y trazos grandes (no como texto); se superponen con `multiply`.
- **Tipografía:** Archivo variable. Ancho normal para leer; comprimido y en negrita para títulos y rótulos.
- **Películas:** carrusel de pósters grandes con el porqué en prosa debajo; una gelatina se desliza sobre el póster al entrar en foco.
- **Mariposa sin retrato:** dibujo a lápiz, sin relleno.

## Por definir en el rediseño

Se decide al construir y se documenta con `/impeccable document`:

- El contenido del *por qué* (la justificación actual no convence y depende del backend).
- Qué rasgos del retrato mueven qué rasgos de la mariposa.
- Diseño del retrato del espectador y de la carga del export.
- Componentes: los actuales (`FilmDetailModal`, `RecommendationCard`, `DivergingBarChart`, `LetteMascot` siguen sin rediseñar) se revisan uno por uno.
