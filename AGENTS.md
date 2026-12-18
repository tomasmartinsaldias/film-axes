# Cómo trabajamos — film-axes

Guía para los tres integrantes y para cualquier agente de código. El objetivo es **ir rápido sin pisarnos**, no sumar trámites.

**Deadline: jueves 17/12/2026.** Los Gates con fecha están en [`contracts.md` §7](contracts.md#7-checklist-de-gates-qué-se-entrega-y-a-quién).

> **Este archivo es la única fuente de reglas para agentes.** Antigravity, Codex y Cursor leen `AGENTS.md` de forma nativa; Claude Code lo carga a través de `CLAUDE.md` (que solo contiene `@AGENTS.md`). No crees `GEMINI.md`, `.agents/rules/` ni otros archivos de reglas con contenido propio: si una herramienta necesita su propio archivo, que solo apunte acá. (Excepciones: `.claude/agents/pr-auditor.md` y `.agents/workflows/pr-audit.md`, que solo apuntan a `.github/pr-audit.md`, y la skill de diseño Impeccable de §5, que es una herramienta y no reglas del repo.)

- **Qué hace cada rol y qué se entregan entre sí:** [`contracts.md`](contracts.md)
- **Plan original y decisiones históricas:** [`legacy/`](legacy/) (el plan de 6 días está en el doc 8)
- **Qué se fue decidiendo y por qué:** [`decisiones.md`](decisiones.md) (§6)

| Rol | Persona | Prefijo de rama | Carpetas propias |
| --- | --- | --- | --- |
| Rol 1 — Datos & Pipeline | Franco | `r1/` | `pipeline/`, `data/raw/`, `data/cache/`, `data/eval/`, `data/curated/critics_profiles/` |
| Rol 2 — Modelado & Evaluación | Tomás | `r2/` | `ml/`, `data/curated/anchors_14.yaml`, `data/curated/gold_standard_250.csv` |
| Rol 3 — Backend, LLM & Frontend | Ian | `r3/` | `contracts/`, `backend/`, `frontend/`, `data/mocks/` |

---

## 1. Flujo de Git

1. **Nadie pushea directo a `main`.** Todo entra por PR. `main` tiene que correr siempre, porque es lo que se usa en la demo.
2. **Ramas cortas**, desde `main` actualizado: `r2/ridge-axes`, `r3/duel-ui`, `r1/tmdb-enrich`. Una rama dura horas, no días.
3. **PRs chicos:** un PR hace *una* cosa.
   - Apuntar a menos de ~300 líneas cambiadas, sin contar archivos generados ni lockfiles.
   - Si crece, partilo: primero la firma o el stub, después la implementación, después los tests.
   - Si tu trabajo no está terminado pero no rompe nada, mergealo igual detrás del mock o del stub. Es mejor que acumular una rama gigante.
4. **Abrí el PR temprano como *draft*** si querés que otro vea hacia dónde vas.
5. **Merge con *squash*** y borrá la rama. Antes de pedir review, actualizá tu rama con `git pull --rebase origin main`.
6. **Mensajes de commit / título del PR:** `[r2] calibración Ridge con GroupKFold`. En castellano, cortos y en imperativo.

### Merge: sin aprobaciones, con tests y auditoría

**Nadie aprueba PRs.** Un PR se mergea cuando **pasa el CI** (`.github/workflows/ci.yml`). Lo mergea su autor.

**Auditoría:** apenas se abre un PR, **el agente que lo abrió lanza un subagente auditor** con contexto limpio. El auditor sigue [`.github/pr-audit.md`](.github/pr-audit.md) y publica un comentario en el PR con `gh`. No hay API keys ni servicios externos: corre con la herramienta y la cuenta de quien abre el PR.

**Excepciones:** no se lanza auditoría si el PR (a) solo cambia archivos `.md` (docs, README, guías), o (b) es chico (menos de ~50 líneas, sumando agregadas y borradas) y de config o housekeeping (`.gitignore`, `.github/`, typos, renombres). En ambos casos sí se audita si el PR toca `contracts.md`, `contracts/`, `ml/engine/` o `backend/`, porque ahí viven esquemas, firmas y matemática que rompen la demo.

| Herramienta | Cómo se lanza |
| --- | --- |
| Claude Code | subagente `pr-auditor` (`.claude/agents/pr-auditor.md`) |
| Antigravity | workflow `/pr-audit` (`.agents/workflows/pr-audit.md`) |
| Otra / a mano | pedile a tu agente: *"auditá el PR #N siguiendo `.github/pr-audit.md`"* |

El auditor revisa:

1. **Qué resuelve:** si el PR hace lo que dice su descripción.
2. **Completitud:** TODOs, stubs no declarados, casos borde sin cubrir, tests que faltan.
3. **Optimalidad:** si hay una forma claramente más simple o más eficiente.
4. **Contratos:** nombres, esquemas, orden de `AXES`, rangos `[-1, 1]` y carpetas del rol.
5. **Higiene:** datos, secretos o archivos grandes commiteados por error.

La auditoría **no bloquea el merge**: es un segundo par de ojos. Corregí lo que tenga sentido y, si descartás algo importante, respondé en el PR por qué. Si el PR toca `contracts/` o `contracts.md`, avisá en el grupo (ver [§9 de contracts](contracts.md#9-protocolo-de-cambios)).

Para que la auditoría sirva, completá la plantilla del PR (`.github/pull_request_template.md`): qué resuelve, qué queda pendiente y cómo probarlo.

**Requisito para cada integrante:** `gh` instalado y autenticado (`gh auth login`).

### Configuración en GitHub (una sola vez)

**Protección de `main`:** *Settings → Branches → Add rule → `main`*:
- *Require a pull request before merging*, con **0 aprobaciones**;
- *Require status checks to pass*: marcar **`python`** y **`frontend`** (si todavía no hay frontend, el job pasa solo);
- *Do not allow bypassing the above settings*.

---

## 2. Qué no se commitea

- `data/raw/`, `data/cache/`, `data/artifacts/`, `data/eval/`: van por Drive. **Sí** se commitean `data/curated/` y `data/mocks/`.
- `.env` y cualquier API key. Las variables que hacen falta se documentan en `.env.example`.
- Archivos de más de ~5 MB, notebooks con outputs pesados y modelos (`.onnx`, `.pt`).
- Datos personales de participantes del piloto o exports de Letterboxd reales: solo fixtures anonimizados.

---

## 3. Antes de abrir un PR

- [ ] `pytest tests/` pasa, o al menos los tests de tu parte.
- [ ] Si tocaste un esquema o una firma compartida, actualizaste `contracts.md`, `contracts/schemas.py` y los mocks en el mismo PR.
- [ ] Ningún vector sale de `[-1, 1]` y los ejes respetan el orden de `AXES` (`tests/test_math_bounds.py`).
- [ ] Nada de lo listado en §2 entró al commit.
- [ ] La descripción del PR dice qué resuelve y qué queda pendiente.
- [ ] Las decisiones que aplica el PR están en `decisiones.md` (§6).

---

## 4. Reglas para agentes de código

Si sos un agente trabajando en este repo:

1. **Leé [`contracts.md`](contracts.md) antes de escribir código.** Los nombres de archivos, columnas, firmas y endpoints salen de ahí; no inventes variantes.
2. **Trabajá en las carpetas del rol de quien te lo pidió** (tabla de arriba). Los cambios chicos y que no cambian comportamiento en carpetas de otro rol (un `.gitignore`, un typo, un import, un fix de una línea, un test) se pueden hacer directo: mencionalo en la descripción del PR y listo. Lo que sí hay que avisar antes en el grupo es lo grande o lo que cambia lógica de otro rol, y todo lo que toque esquemas, firmas o endpoints (`contracts/`, `contracts.md`, ver [§9 de contracts](contracts.md#9-protocolo-de-cambios)). Ante la duda, hacelo y avisá; es más barato que frenarse.
3. **Nunca pushees a `main`** ni hagas `push --force` sobre ramas ajenas. Creá una rama con el prefijo del rol y abrí el PR con `gh pr create`.
4. **Cambios chicos:** un PR por tarea, siguiendo el tamaño de §1. Completá la plantilla del PR, sobre todo *qué queda pendiente*.
5. **Después de abrir un PR, lanzá la auditoría** en un subagente (ver §1, *Merge*), salvo que aplique alguna de las excepciones de §1 (solo `.md` distintos de `contracts.md`, o PR chico de config). Si encuentra algo que rompe (❌), corregilo en la misma rama antes de dar la tarea por terminada.
6. **Constantes compartidas:** importá `AXES` y los modelos desde `contracts/schemas.py`; no los redefinas. Son **7 ejes**, en el orden de `contracts.md` §2.1.
7. **La matemática vive en `ml/engine/`.** El backend valida, llama al engine y serializa; no reimplementa fórmulas.
8. **No inventes datos ni métricas.** Si un artefacto real no existe todavía, usá `data/mocks/` (`DATA_DIR=data/mocks`) y decilo. Los números de evaluación salen de correr `ml/eval/`, nunca de estimaciones.
9. **No descargues datasets ni llames APIs pagas** (TMDB, LLM) en bucle sin que te lo pidan. Usá la caché de `data/cache/`.
10. **Idioma:** el código (identificadores y comentarios técnicos) va en inglés; los docs, PRs y commits en castellano.

---

## 5. Frontend: diseño con Impeccable

Todo el trabajo en `frontend/` se hace con **[Impeccable](https://impeccable.style)**, una skill de diseño para agentes de código (Claude Code, Cursor, Codex, Gemini CLI y otros). El objetivo es que la app no tenga la estética genérica de "hecha por IA" y que respete un mismo sistema visual aunque la toquen varios agentes.

**Contexto de diseño (en la raíz del repo, versionado):**
- [`PRODUCT.md`](PRODUCT.md): usuarios, propósito, restricciones y terminología.
- [`DESIGN.md`](DESIGN.md): reglas del producto, qué tokens personaliza cada cliente (white-label) y comportamiento de los componentes. **No fija una estética.** Cuando exista el frontend, se regenera con `/impeccable document`.
- [`design/tema-demo-sugerido.md`](design/tema-demo-sugerido.md): propuesta de estética para la demo. **Es solo una sugerencia**: no se aplica hasta que el equipo la elija.

**Instalación (Rol 3, una sola vez, Día 1):**
1. Desde la raíz del repo: `npx impeccable skills install` (detecta la herramienta y escribe en `.claude/skills/`, `.cursor/skills/` o `.agents/skills/`). Con Claude Code también sirve `/plugin marketplace add pbakaus/impeccable`.
2. Commitear la carpeta de la skill que se generó, así cualquier agente que toque `frontend/` la tiene en la misma versión. Para actualizarla: `npx impeccable update`.
3. Correr `/impeccable init`, que lee y completa `PRODUCT.md`. No debería pisar las decisiones que ya están ahí.

**Uso regular (cualquier agente que trabaje en `frontend/`):**

| Cuándo | Comando |
| --- | --- |
| Antes de construir una pantalla o un componente nuevo | `/impeccable shape <pantalla>` |
| Para construirlo | `/impeccable craft <pantalla>` |
| **Antes de abrir cada PR de frontend** | `/impeccable critique` y `/impeccable audit` sobre lo que cambió. Corregir lo importante y mencionar en el PR lo que quede |
| Después de cambiar colores, tipografía o componentes base | `/impeccable document`, para mantener `DESIGN.md` al día |
| **Antes del freeze del Día 5** | `/impeccable polish` y `/impeccable harden` sobre las pantallas de la demo |

Reglas:
- Si una decisión de diseño contradice `DESIGN.md`, se cambia primero `DESIGN.md` (en el mismo PR) y después el código.
- Todo valor visual sale de variables CSS del tema del cliente (white-label): nada de colores ni fuentes hardcodeados en los componentes.

### Video y motion (`Advertisement/`)

Para cualquier pieza audiovisual, motion graphic, storyboard o edición del video comercial en `Advertisement/`, usar las skills `lette-art-direction`, `hyperframes` y `hyperframes-cli` (instaladas en `.agents/skills/` y `.claude/skills/`).

---

## 6. Registro de decisiones

Toda decisión queda en [`decisiones.md`](decisiones.md), para poder auditarla y entenderla después.

- **Qué se anota:** lo que cambia cómo funciona el producto, los datos, la evaluación o la forma de trabajo, y las alternativas que se probaron y se descartaron. No van los arreglos de bugs ni los detalles que se entienden leyendo el código.
- **Cuándo:** en el mismo PR que la aplica. Si se decidió en una charla y todavía no hay código, se anota igual.
- **Docs al día:** los docs `legacy/1.` a `legacy/8.` conservan el plan original y no describen el estado actual. Si una decisión cambia cómo funciona algo, actualizá la documentación vigente que lo explica y citá esa documentación en `decisiones.md`.
- **Cómo:** una fila con id (`D-NN`), fecha, decisión, por qué y dónde quedó. No se reescriben las filas viejas: se agrega la nueva y la anterior se marca como reemplazada.
- **Agentes:** antes de proponer un cambio de diseño, leé `decisiones.md` para no volver sobre algo ya resuelto. Cuando el usuario decida o confirme algo, anotalo.
