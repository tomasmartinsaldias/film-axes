# Product

<!-- impeccable:product-schema 1 -->

Contexto de producto para Impeccable. Lo leen los agentes que trabajan en `frontend/`. Reemplaza la versión del recomendador (duelos, carriles, 7 ejes), abandonado el 17/12/2026: ver `README.md` §7 y `decisiones.md`.

## Platform

web

## Users

- **Quien usa la app:** alguien que quiere decidir qué ver y sabe describirlo con palabras ("algo sobre la culpa pero liviano", "como Zodiac pero más corto", "desarmame Eyes Wide Shut"). Si tiene cuenta de Letterboxd, sube su export y espera que el copiloto lo reconozca: que el retrato le suene a él y que las respuestas cambien según su gusto.
- **Quien compraría:** plataformas de streaming con catálogo acotado (regionales, de autor, de festivales, cineclubes, bibliotecas) que quieren un copiloto conversacional sobre su catálogo que explique lo que recomienda y no invente títulos.
- **Quien ve la demo:** el jurado de la defensa. Se proyecta desde una laptop.

## Product Purpose

Un copiloto de cine que entiende de qué trata cada película a partir de datos (Tag Genome de MovieLens, tramas, pasajes de subtítulos, reseñas), no de la memoria de un LLM. Responde solo con películas del catálogo, y cada una viene con un *por qué* que sale de un dato verificable.

Con el export de Letterboxd, el mismo copiloto arma un **retrato del espectador** (facetas de su gusto, lo que le repele, cómo cambió con el tiempo, puntos ciegos) y ordena las respuestas por ese gusto.

Éxito: que el espectador encuentre algo que quiera ver, entienda por qué se lo propusieron y, si subió Letterboxd, se reconozca en el retrato.

## Positioning

- El *por qué* es auditable: tags temáticos con su percentil real, pasajes de diálogo, lo que una película comparte con otra. Si no hay dato, no hay afirmación.
- Entiende pedidos que una búsqueda semántica no resuelve: "como X pero más íntimo", "sobre el duelo sin golpes bajos", "de menos de 90 minutos".
- El retrato sale de los datos del espectador (notas, corazones, diario, reseñas, rewatches); el LLM solo lo nombra y lo redacta.

## Operating Context

- Pantallas de esta etapa: **chat del copiloto**, **carga del export de Letterboxd** (`.zip`) y **retrato del espectador**. Se entra directo al chat, con la mariposa sin pintar; Letterboxd es una invitación, no un paso obligatorio.
- Lo que no puede pasar: que se vea infantil, que parezca una app de IA genérica (gradientes violetas, brillos, burbujas estándar), que vuelva al cine noir oscuro del chat anterior, o que se confunda con la interfaz de Letterboxd.
- El copiloto tarda (varias vueltas del LLM, decenas de segundos): la espera es parte de la experiencia y tiene que mostrarse.
- El export se procesa en memoria y no se guarda.
- El usuario confirma la fecha de corte entre etapas de su gusto que detecta el sistema.

## Capabilities and Constraints

- **El LLM no inventa títulos:** la UI solo muestra películas que vienen del backend.
- **Evidencia siempre visible:** ninguna película aparece sin su motivo. Los tags que se muestran salen solo del genome real; en las películas sin genome el motivo es trama o diálogo.
- **Retrato:** `ViewerPortrait` en `contracts/schemas.py` (resumen, facetas, repele, deriva hacia/desde, puntos ciegos, vocabulario; cada ítem con nombre, descripción, películas y fuerza en `[0, 1]`). Los tags propios de Letterboxd no se usan.
- Datos de desarrollo: `data/mocks/` (`DATA_DIR=data/mocks`).
- **Idioma:** castellano rioplatense con voseo ("elegí", "mirá").
- **Proyector:** contraste alto y texto legible a distancia.
- Stack existente: Next.js en `frontend/`, FastAPI en `backend/`.

## Brand Commitments

- **Nombre: Lette** (de *Letterboxd* sin *rboxd*). Marca propia (17/12/2026): se abandona el white-label en la UI. Ya no hace falta que colores y logo salgan de tokens por cliente.
- **Logo:** la oruga de Lette, los tres círculos de Letterboxd (naranja → verde → celeste, con las dos intersecciones blancas), con antenas y colita enrulada. **En la app va sin cara** (sin ojos, sonrisa ni mejillas) y se redibuja en vector; hoy solo existe como imagen de Gemini en `Advertisement/` (con cara, para el video). Los colores de Letterboxd son punto de partida, no paleta obligatoria.
- **El copiloto es una mariposa** medio translúcida y adulta, diseñada de cero (no la de `Advertisement/`, que es solo para el video). **Sin retrato, se ve dibujada en lápiz o lapicera, todavía sin pintar.** El retrato de Letterboxd la pinta: color, textura, forma y tamaño salen del retrato (más delicada o más grotesca, más chica o más grande).
- La dirección de arte del video (`lette-art-direction`: fondo oscuro, paleta de 5 colores, Bricolage/Jakarta) **no obliga a la app**; la app elige su propio mundo.
- La historia de la oruga que come tus reseñas y se transforma no se cuenta en la UI: se sugiere, no se explica.
- Al chat se le dice **copiloto**. No le decimos "IA" ni "asistente" en la UI.

## Evidence on Hand

- `README.md` (pitch y capacidades del agente) y `contracts.md` / `contracts/schemas.py`.
- Ejemplo real del README: "algo como Blade Runner pero más íntimo" → Her, Robot & Frank, Code 46, Moon, Arrival.
- Pósters y sinopsis de TMDB vía backend.
- 8 exports reales de Letterboxd en `data/raw/letterboxd/` (privados: nunca en la UI ni en el repo). Para mostrar el retrato se usan fixtures anonimizados.
- No hay testimonios, usuarios ni métricas de uso: no inventarlos.

## Product Principles

1. Datos antes que memoria: lo que la app afirma tiene que poder rastrearse a un dato.
2. El espectador se reconoce: el retrato y la mariposa tienen que sentirse suyos, no un horóscopo.
3. Mostrar el porqué al lado de cada película, nunca escondido.
4. Sugerir la metáfora, no narrarla.

## Accessibility & Inclusion

- Contraste suficiente para proyector y para WCAG AA en texto.
- La translucidez y el movimiento de la mariposa no pueden comprometer la lectura; respetar `prefers-reduced-motion`.

## Open decisions

- Cómo se muestran las películas recomendadas en el chat: se conservan póster y *por qué* por película, pero la justificación actual no convence y se puede hacer más con esas películas (parte del problema es del backend).
- Qué rasgos del retrato mueven qué rasgos de la mariposa.
