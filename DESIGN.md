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

## Por definir en el rediseño

Se decide al construir y se documenta con `/impeccable document`:

- Cómo se muestran las películas en el chat (póster y *por qué*; la justificación actual no convence).
- Qué rasgos del retrato mueven qué rasgos de la mariposa en profundidad a partir de `ViewerPortrait`.
- Diseño completo del retrato del espectador.

## Sistema visual aplicado en esta rama (papel editorial cálido · Lette)

- **Paleta diurna sobre papel cálido (`frontend/src/themes/tokens.css`):** fondo `#F6F3EC`, superficies `#FFFFFF` / `#EDE8DD`, bordes `#D9D2C5`, tinta `#171614` / `#57524A`, acento naranja Lette (`--color-lette-orange: #D9621F`, texto accesible `#B84C12`), verde `#15803D` y azul de contraste `#1D6FA5`.
- **Tipografías:** `--font-display` (`Fraunces Variable`), `--font-body` (`IBM Plex Sans`) y `--font-mono` (`IBM Plex Mono` con `tabular-nums` exclusivamente para datos).
- **Rutas actuales:** `/` (landing sin barra de navegación superior, con metamorfosis oruga → mariposa y disparador hacia `/onboarding`), `/onboarding` (flujo compacto de 1 pantalla por paso, sin navbar global: Modo guiado de categorías + grilla de 8 películas con pureza tonal + contraste, y Modo experto `.zip` de Letterboxd) y `/copiloto` (chat del agente con `AppHeader`, donde aterrizan directamente los tópicos consolidados y pósters).

## Componentes nuevos y actualizados

| Componente | Comportamiento |
| --- | --- |
| `LetteLogo` | Vector limpio de la oruga de Lette **sin cara** (3 círculos `#FF8000` / `#00E054` / `#40BCF4`, dos intersecciones blancas, antenas y colita enrulada). |
| `LetteButterfly` | Mariposa adulta translúcida en tinta fina (`tinted=false` sin pintar en la espera del chat). |
| `LetteMetamorphosisHero` | Emblema animado de portada: la oruga sin cara de Lette se transforma suavemente en la mariposa adulta y aletea (respeta `prefers-reduced-motion`). |
| `AppHeader` | Barra superior de marca única **Lette** visible solo en `/copiloto` (`LetteLogo` + navegación editorial), sin selector white-label. |
| `LandingHeroView` | Pantalla principal (`/`) sin navbar, en papel cálido con `LetteMetamorphosisHero`, input central grande estilo editorial con placeholders disparadores animados hacia `/onboarding`, enlace al modo experto (`/onboarding?mode=expert`) y franja inferior sobria de 3 pilares. |
| `OnboardingFlowView` | Flujo compacto `/onboarding` (mínimo scroll, sin navbar global) con titular destacado, salto directo a `/copiloto`, selector **Modo guiado** (≥ 3 categorías, buscador con dropdown flotante + grilla 2×4 de 8 películas con títulos de contraste) y **Modo experto · Letterboxd** (dropzone `.zip`). Al confirmar dispara la consolidación en `copilotStore` y redirige directo a `/copiloto`. |
