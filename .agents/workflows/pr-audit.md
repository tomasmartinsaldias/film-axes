---
description: Audita un PR recién abierto de film-axes y publica un comentario con gh
---

0. Si `gh pr diff <N> --name-only` lista solo archivos `.md` y ninguno es `contracts.md`, no auditar: avisá que se omite y terminá.
1. Si podés, lanzá esta auditoría en un agente nuevo, sin el contexto de la tarea que generó el PR. Si no, hacela en una pasada aparte, partiendo de cero desde el diff.
2. Leé `.github/pr-audit.md` y seguí ese procedimiento al pie de la letra para el PR indicado (o el de la rama actual).
3. No modifiques archivos ni hagas commits: solo leés, verificás y publicás un comentario con `gh pr comment`.
4. Informá el veredicto y los hallazgos al usuario, y ofrecé corregirlos en la misma rama.
