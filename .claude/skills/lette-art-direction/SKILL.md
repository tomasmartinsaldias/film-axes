---
name: lette-art-direction
description: Dirección de arte cinematográfica, tipografía editorial y física de animación en HTML/SVG/GSAP (optimizado para HyperFrames) para Lette. Usar siempre que se cree, edite, refine o planifique un motion graphic, pieza promocional, loop, storyboard animado o prototipo visual de Lette, incluso si el usuario pide cambios de guion, nuevas escenas o ajustes de estilo sin mencionar explícitamente esta skill.
---

# Dirección de Arte y Animación — Lette

Este sistema define el lenguaje visual, tipográfico y cinético de **Lette**. Su propósito es traducir conceptos de recomendación cinematográfica en movimiento expresivo y artesanal, evitando clichés de interfaces web genéricas (*AI slop*).

Para el guion específico y los timestamps del video promocional de lanzamiento (22s), consultar `references/launch-film-22s.md`. Si el usuario plantea un guion nuevo o una pieza distinta, aplicar los principios de este documento sin forzar escenas de ese guion.

---

## 1. Sistema Visual y Paleta

### Identidad Dual Controlada
El lenguaje visual de Lette articula dos registros unidos por una misma gramática geométrica (círculos, intersecciones aditivas y recortes angulares):
1. **Registro Base y Editorial (Claridad Narrativa):** Estética limpia, geométrica y táctil que respeta al 100% los vectores originales de las mascotas de Lette (la oruga de 3 círculos con intersecciones blancas y la mariposa poligonal). Fondos oscuros profundos (`#12171B` a `#090C0F`) o papel hueso (`#F4F2EC`) con grano analógico sutil (`feTurbulence` al 10–12% de opacidad en una capa fija).
2. **Registro de Metamorfosis (Inmersión *Vertigo*):** Ruptura óptica inspirada en los créditos de *Vertigo* (Saul Bass / John Whitney). El espacio colapsa hacia negro tinta (`#07090B`) donde espirales paramétricas o elipses concéntricas en los 3 colores de marca rotan en contrafase para esculpir la siguiente escena.

### Paleta Estricta
No introducir colores fuera de estos 5 valores ni degradados neón de interfaz SaaS:
- **Negro Tinta / Base Oscura:** `#07090B` / `#12171B`
- **Papel Hueso / Tinta Clara:** `#F4F2EC` / `#F4F7FA`
- **Naranja (Deseo / Favoritos / Rating):** `#FF8000`
- **Verde (Validación / Match / Afinidad):** `#00E054`
- **Azul (Análisis / Reseñas / Crítica):** `#40BCF4`

---

## 2. Tipografía Cinematográfica (Anti-Slop)

Para evitar el aspecto genérico de plantilla tecnológica, **no usar fuentes monoespaciadas** (*JetBrains Mono*, *Space Mono*, etc.) ni sombras difusas (`drop-shadow`) detrás del texto.

- **Voz Narrativa y UI Editorial (`Plus Jakarta Sans` o `DM Sans`):**
  - Usar pesos marcados: `700` para titulares limpios y `500` para cuerpo o metadatos.
  - Para cifras, porcentajes de afinidad o duraciones, activar `font-variant-numeric: tabular-nums` en CSS sobre la misma fuente sans en lugar de cambiar a mono.
- **Voz de Ruptura / Clímax Saul Bass (`Syne` peso `800` o `Bricolage Grotesque`):**
  - Reservar exclusivamente para momentos de impacto, títulos de acto o transiciones de metamorfosis.
  - Aplicar tracking cerrado (`-0.03em`), cortes geométricos mediante `clip-path` y alineación asimétrica contra los ejes de la composición, evocando títulos de crédito recortados en papel.
- **Contraste de Escala:** Evitar tamaños tibios intermedios. Trabajar con jerarquía marcada (ej. titulares de `64px–96px` frente a etiquetas secundarias de `13px–15px` en mayúsculas con `letter-spacing: 0.1em`).

---

## 3. Física de Animación y Cadencia

### Anticipación y Peso
Ningún impacto o cambio de estado ocurre en seco:
- **Anticipación:** Antes de una acción brusca (comer una tarjeta, saltar, eclosionar), el personaje retrocede ligeramente (`10–16px`), comprime su masa (`scaleX: 0.92, scaleY: 1.12`) o vibra con un micro-temblor creciente durante `0.2s–0.4s`.
- **Locomoción con desfase:** Al desplazarse, el cuerpo principal tiene rebote vertical doble (`-Math.abs(Math.sin(freq)) * 5.5`) e inclinación sutil, mientras elementos secundarios (antenas, cola) responden con desfase de fase (`freq - 0.9`).

### Smear Frames y Ruptura de Cadencia (*Spider-Verse*)
- **Smear en impactos:** Durante los 2 frames exactos de un choque o colapso, aplicar estiramiento direccional (`scaleX: 1.32, scaleY: 0.84` con leve `skewX`) seguido de rebote elástico (`elastic.out(1, 0.4)`).
- **FPS diferenciados:** Para darle textura artesanal al sujeto protagonista frente a un entorno digital fluido, evaluar la animación del protagonista en pasos discretos (`~12–15 fps` mediante `Math.floor(t * 14) / 14` en `gsap.ticker` o `steps(1)`) mientras la cámara y el fondo mantienen interpolación continua a 60 fps.

### Jerarquía Focal ("Where the Eye Goes")
- **Un solo foco por segundo:** Nunca superponer simultáneamente un titular grande arriba, subtítulos abajo y acción compleja en el centro. Alternar momentos de alta energía cinética (`0.3s–0.6s`) con pausas de lectura limpia (`1.2s–1.8s`).

---

## 4. Arquitectura Técnica (HyperFrames / HTML-SVG-GSAP)

Para garantizar exportaciones fluidas y sin artefactos de renderizado:
1. **Presupuesto de nodos SVG:** Mantener las espirales *Vertigo* y geometrías paramétricas en un máximo de 8–14 trazos `<path>` o `<ellipse>` animados por `transform` y `stroke-dashoffset`. Evitar sistemas de cientos de partículas DOM.
2. **Capa de grano única:** Aplicar el filtro SVG `feTurbulence` una sola vez en un `div` overlay fijo (`pointer-events: none`) para no penalizar el renderizado cuadro a cuadro.
3. **Posicionamiento compatible con GSAP:** Nunca usar `transform: translateX(-50%)` en elementos que GSAP anime en `x` o `y` (GSAP sobrescribe `transform`). Centrar con `left: 0; right: 0; margin: 0 auto` o mediante atributos `x`/`y` nativos dentro del `viewBox` del `<svg>`.
4. **Integridad del código:** Incluir un único `<script>` de GSAP sin duplicados de CDN, respetar intactos los paths vectoriales originales de las mascotas y validar la sintaxis JavaScript antes de entregar.

---

## 5. Lista Negra Anti-Slop (Qué Evitar)
- **Prohibido modificar los vectores base** de Lette o de la mariposa de Voronoi original.
- **Prohibido usar siluetas humanas genéricas** ("clipart" de persona mirando un teléfono) o rectángulos grises simulando bloques de texto (*skeleton loaders*).
- **Prohibido `ease: "none"`** en entradas, salidas o desplazamientos de personajes y tarjetas (usar `back.out`, `elastic.out`, `power3.inOut` o `expo.out`).
- **Prohibido el "look dashboard":** nada de bordes con `1px solid rgba(255,255,255,0.1)`, tarjetas con `backdrop-filter: blur()` genérico ni tipografía monoespaciada para simular "datos de IA".