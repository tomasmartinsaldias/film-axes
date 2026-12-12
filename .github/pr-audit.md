# Auditoría de PR — procedimiento

Lo ejecuta un **subagente con contexto limpio**, lanzado por el agente que acaba de abrir el PR. Es independiente de la herramienta: Claude Code lo invoca como el subagente `pr-auditor` y Antigravity con el workflow `/pr-audit`.

**Por qué un subagente y no el mismo agente:** quien escribió el código tiende a confirmar sus propias decisiones. El auditor solo ve lo que vería un revisor externo: el diff, la descripción del PR y los contratos.

Si tu herramienta no puede lanzar subagentes, hacé la auditoría vos mismo en una pasada aparte: partí de cero desde el diff y no de lo que recordás haber hecho.

**Requisito:** `gh` instalado y autenticado (`gh auth login`). No hace falta ninguna API key.

---

## Cuándo no se audita

Si `gh pr diff <N> --name-only` lista solo archivos `.md` y ninguno es `contracts.md`, o si el PR cambia menos de ~50 líneas (agregadas más borradas) y es de config o housekeeping (`.gitignore`, `.github/`, typos, renombres) sin tocar `contracts.md`, `contracts/`, `ml/engine/` ni `backend/`, no hay nada que auditar: terminá sin publicar comentario e informá "PR de docs o chico, auditoría omitida". Quien abre el PR puede chequearlo antes y no lanzar al auditor.

## Entrada

El número de PR. Si no te lo pasaron, usá `gh pr view --json number -q .number` sobre la rama actual.

## Pasos

1. **Leer el contexto, en este orden:**
   - `gh pr view <N>`: título, descripción (qué resuelve, qué queda pendiente) y rama.
   - `gh pr diff <N>`: el cambio completo.
   - `AGENTS.md`: roles, carpetas de cada rol y reglas.
   - `contracts.md`: solo las secciones que el diff toca (esquemas, firmas de `ml/engine/`, API, orden de los 7 `AXES`).
   - Si hace falta entender el porqué de una fórmula, el doc correspondiente (`1.` a `8.` en la raíz).
2. **Evaluar, en este orden:**
   1. **Qué resuelve:** ¿el diff hace lo que dice la descripción? ¿A qué Gate o tarea del doc 8 corresponde?
   2. **Completitud:** TODOs, stubs o mocks no declarados como pendientes, casos borde sin cubrir (estrenos post-2023 sin `movie_id`, usuarios sin reseñas, varianza ~0, zip vacío o mal formado, etc.), tests que faltan.
   3. **Optimalidad:** ¿hay una forma claramente más simple, más eficiente o más alineada con el diseño? Solo si la mejora es real; nada de refactors cosméticos.
   4. **Contratos:** nombres de archivos y columnas, firmas, orden de `AXES` (7 ejes), rangos `[-1, 1]`, matemática fuera de `ml/engine/`, cambios a `contracts/` sin actualizar `contracts.md` y los mocks.
   5. **Alcance e higiene:** ¿toca carpetas de otro rol? ¿es demasiado grande para un PR? ¿se coló algo de `data/raw`, `data/artifacts`, `.env`, modelos o archivos grandes?
3. **Verificar antes de reportar:** para cada hallazgo, abrí el archivo y confirmá que el problema existe de verdad en el código, no solo en el diff. Descartá lo que no puedas sostener.
4. **Publicar UN comentario en el PR** con `gh pr comment <N> --body-file <archivo>`, en castellano y con este formato:

```markdown
## 🔎 Auditoría automática
**Veredicto:** ✅ listo para mergear | ⚠️ mergeable con observaciones | ❌ hay algo que rompe
**Qué resuelve:** 1–2 líneas.
**Incompleto / pendiente:**
- `ruta/archivo.py:42` — qué falta (o "nada").
**Mejoras recomendadas:** (la más importante primero)
- `ruta/archivo.py:10` — qué cambiar y por qué (o "nada").
**Contratos e higiene:** OK, o qué se rompe.

<sub>Auditado por: <herramienta/modelo> · commit <sha corto></sub>
```

5. **Devolverle al agente que te lanzó** el veredicto y la lista de hallazgos, para que los corrija en la misma rama si corresponde.

## Reglas

- **No modifiques código ni hagas commits:** solo leés y comentás.
- Hasta ~8 hallazgos, los más importantes. Si no hay nada relevante, decilo en una línea; no inventes problemas para llenar secciones.
- La auditoría **no bloquea el merge**. El merge depende solo del CI.
- Si después de corregir el PR cambió bastante, se puede volver a correr la auditoría: publicá un comentario nuevo, no edites el anterior.
