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
- **Gelatina en el carrusel del chat (D-258):** en hover o foco, una capa de color (`--gel-*`, `multiply`) entra de izquierda a derecha sobre el póster en 520 ms. Con `prefers-reduced-motion` no se desliza.
- **La espera se muestra:** el copiloto tarda decenas de segundos y eso es parte de la experiencia.
- **Barras divergentes:** si se usan, nacen de un `0` central con ambos polos etiquetados, y nada de radar ni torta. Los dos polos son igual de válidos: ningún color los marca como "bueno" o "malo".
- **Idioma:** castellano rioplatense con voseo.
- **Accesibilidad:** contraste AA como mínimo y legible en proyector, `:focus-visible` visible, cierre con `Escape` en modales y paneles, `prefers-reduced-motion` respetado. La translucidez y el movimiento de la mariposa no pueden comprometer la lectura.
- **Valores visuales como variables CSS** (color, tipografía, radios, espaciado): ya no por cliente, sino para mantener un solo sistema coherente.
- **Sin barras de scroll visibles** y sin íconos decorativos de IA.

## Por definir en el rediseño

Se decide al construir y se documenta con `/impeccable document`:

- El contenido del *por qué* de cada película (la justificación actual no convence). La forma ya está: `FilmCarousel`, pósters grandes en fila con el porqué debajo y flechas para mouse (D-252).
- Qué rasgos del retrato mueven qué rasgos de la mariposa en profundidad a partir de `ViewerPortrait`.
- Diseño completo del retrato del espectador.

## Sistema visual aplicado en esta rama (papel editorial cálido · Lette)

- **Paleta diurna sobre papel cálido (`frontend/src/themes/tokens.css`):** fondo `#F6F3EC`, superficies `#FFFFFF` / `#EDE8DD`, bordes `#D9D2C5`, tinta `#171614` / `#57524A`, acento naranja Lette (`--color-lette-orange: #D9621F`, texto accesible `#B84C12`), verde `#15803D` y azul de contraste `#1D6FA5`.
- **Tipografías:** `--font-display` (`Fraunces Variable`), `--font-body` (`IBM Plex Sans`) y `--font-mono` (`IBM Plex Mono` con `tabular-nums` exclusivamente para datos).
- **Rutas actuales:** `/` (landing sin navbar con entrada de oruga gigante + metamorfosis cuando no hay perfil, o `ExploreHomeView` con `AppHeader` cuando ya completó el proceso), `/onboarding` (flujo estilo Spotify con barra de progreso, búsqueda no invasiva de géneros extra, grilla 2×4 y modo experto animado), `/explorar` (carriles streaming automáticos por tópico + modo `Interactuar` con tráilers + Copiloto integrado), `/copiloto` (chat a pantalla completa) `/retrato` (historial por año y por época, con confirmaciones) y `/perfil` (lo que sabemos de vos, guardadas y vistas).

## Componentes nuevos y actualizados

| Componente | Comportamiento |
| --- | --- |
| `LetteLogo` | Vector limpio de la oruga de Lette **sin cara** (3 círculos `#FF8000` / `#00E054` / `#40BCF4`, dos intersecciones blancas, antenas y colita enrulada). |
| `LetteButterfly` | Mariposa vitral generativa: diagrama de Voronoi ponderado (Power Diagram) donde los intereses dominantes empujan bordes vecinos, subdivisión fractal interna de 2 niveles para sub-métricas (`Inicio`, `Interacciones`, `Agenda`), geometría de bordes gobernada por dispersión e intensidad (`organic` / `straight` / `fractured`), relieve en SVG y micro-animación reactiva al cursor. |
| `LetteMetamorphosisHero` | Emblema animado de portada con entrada protagonista de la oruga que se transforma suavemente en mariposa y aletea (respeta `prefers-reduced-motion`). |
| `LetteMetamorphosisLoader` | Loader animado en flujo (`inline`) o modal (`overlay`): stream orgánico de partículas de datos y pigmentos hacia Lette que ondula como oruga, las absorbe con ondas y despliega la mariposa personalizada del usuario. |
| `LetterboxdFlowAnimation` | Diagrama animado vectorial que explica el flujo `.zip` → prisma de Lette → recomendaciones sin repetidas en el modo experto. |
| `AppHeader` | Barra superior de marca única **Lette** visible solo post-onboarding (`Explorar`, `Copiloto`, `Retrato`, `Tu perfil` con contador de guardadas; en móvil queda solo el logo). |
| `LandingHeroView` | Pantalla principal (`/`) sin navbar, con entrada escalonada alrededor de `LetteMetamorphosisHero`, barra central redondeada estilo producto tecnológico, enlace limpio a Letterboxd y texto `"2 pasos para calibrar tus gustos"`. |
| `OnboardingFlowView` | Flujo `/onboarding` sin navbar global, con barra de progreso dinámica, tarjetas redondeadas estilo Spotify + buscador inline de categorías extra, grilla 2×4 con contraste y modo experto marketinero. Redirige a `/explorar` alimentando `copilotStore`. |
| `ExploreHomeView` | Home post-onboarding (`/explorar`) con sub-tabs **Para vos** (hero compacto + carriles streaming automáticos de hasta 12 títulos por tópico con motivo visible, cards clickeables y `CopilotChatView` fijo en `lg+` o drawer lateral en `< lg`) e **Interactuar** (tarjetas una a una con tráiler YouTube `16:9` y encolado de similares). `FilmDetailModal` omite el gráfico de ejes divergentes retirado. |
| `ProfileView` | Vista `/perfil` con **Lo que sabemos de vos** (incluido acceso explícito a `?recalibrate=1`), **Películas que guardaste** y **Películas que viste** (interacciones, reseñas del Copiloto y anclas iniciales), todas clickeables para abrir ficha. |
