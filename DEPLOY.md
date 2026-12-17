# Deploy gratuito de Film-Axes (Vercel + Hugging Face Spaces + Turso)

Arquitectura 100% gratuita pensada para que **los 3 integrantes** trabajen en local sin configurar nada extra y puedan desplegar a producción al mergear cualquier PR a `main`:

| Capa | Servicio gratuito | Qué corre ahí | Costo |
| --- | --- | --- | --- |
| **Frontend** | **Vercel** (Hobby, vía GitHub Actions) | `frontend/` (Next.js) | $0 |
| **Backend + Motor ML** | **Hugging Face Spaces** (Docker, vía GitHub Actions) | `backend/` + `ml/` + `data/artifacts/` (~255 MB, 16 GB RAM gratis) | $0 |
| **Artefactos** | **Hugging Face Dataset** | Parquet/NPZ/ONNX de `data/artifacts/` (sin `catalog_base.parquet`) | $0 |
| **Cuentas de usuario** | **Turso** (Free tier) | Tabla `users` (SQLite cloud, no se duerme ni se borra al redeployar) | $0 |

> **Por qué usamos `.github/workflows/deploy.yml` para Vercel:** el plan gratis (Hobby) de Vercel bloquea deploys automáticos cuando el commit en GitHub lo hace un colaborador distinto al dueño de la cuenta de Vercel. Al desplegar con `vercel deploy --prebuilt --prod` desde **GitHub Actions**, **cualquiera de los 3** (Franco, Tomás o Ian) puede mergear su PR a `main` y producción se actualiza automáticamente.

---

## Cómo trabajamos en local (0 configuración extra)

1. Franco (Rol 1), Tomás (Rol 2) e Ian (Rol 3) siguen trabajando en ramas `r1/`, `r2/`, `r3/` con PRs a `main` como siempre.
2. En local, si **no** seteás `TURSO_DATABASE_URL` ni `TURSO_AUTH_TOKEN`, el backend crea y usa automáticamente `data/cache/users.db` (SQLite local).
3. El CI de GitHub (`.github/workflows/ci.yml`) tampoco necesita secretos ni bases externas.

---

## Setup de producción (una sola vez, ~10 minutos)

### 1. Base de datos gratuita en Turso
1. Creá cuenta gratis en [turso.tech](https://turso.tech).
2. Creá una base (ej. `film-axes-prod`) y generá un **Token** de lectura/escritura.
3. Guardá:
   - `TURSO_DATABASE_URL` (ej. `libsql://film-axes-prod-tuusuario.turso.io`)
   - `TURSO_AUTH_TOKEN`

### 2. Artefactos en Hugging Face Dataset
1. En [huggingface.co](https://huggingface.co) creá un **Dataset** (público o privado), ej. `tu-org/film-axes-artifacts`.
2. Subí el contenido de `data/artifacts/` (no hace falta subir `catalog_base.parquet`).
   - Cuando Tomás o Franco actualicen un modelo (ej. `archetypes_v2_model.npz` o `genome_full.npz`), solo lo suben a ese Dataset y reinician el Space.

### 3. Backend en Hugging Face Spaces (Docker, 16 GB RAM gratis)
1. En Hugging Face creá un **Space** nuevo con SDK **Docker** (hardware gratuito: `CPU basic · 2 vCPU · 16 GB RAM`).
2. En **Settings → Variables and secrets** del Space cargá:
   - `DATA_DIR=/app/data/artifacts`
   - `HF_ARTIFACTS_REPO=tu-org/film-axes-artifacts`
   - `HF_TOKEN=` *(solo si el Dataset es privado)*
   - `AUTH_SECRET=<string largo aleatorio>`
   - `TURSO_DATABASE_URL=<tu url de Turso>`
   - `TURSO_AUTH_TOKEN=<tu token de Turso>`
   - `GEMINI_API_KEY=<tu key de Gemini>`
   - `CORS_ORIGINS=https://tu-app.vercel.app,http://localhost:3000`
3. Generá un Access Token de Hugging Face con permiso **Write** para que GitHub Actions pueda pushear al Space.
   - URL pública del backend: `https://<usuario>-<space>.hf.space` (probá `/health`).

### 4. Frontend en Vercel (sin conector Git de Vercel)
1. En tu PC, dentro de `frontend/`, corré una sola vez:
   ```bash
   npx vercel link
   ```
   Elegí crear el proyecto en Vercel (Root Directory: `frontend`). Eso crea `frontend/.vercel/project.json` (no se commitea) con tu `orgId` y `projectId`.
2. En el dashboard de Vercel → **Settings → Environment Variables** cargá:
   - `NEXT_PUBLIC_API_URL=https://<usuario>-<space>.hf.space`
   *(Si conectaste Git en Vercel, desconectalo o desactivá auto-deploy para que todo pase por GitHub Actions sin bloqueos de autor).*
3. Generá un token personal en [vercel.com/account/tokens](https://vercel.com/account/tokens).

### 5. Cargar los 5 Secrets en GitHub (para que los 3 deployen desde `main`)
En **GitHub → Settings → Secrets and variables → Actions → New repository secret**:

| Secret | De dónde sale |
| --- | --- |
| `VERCEL_TOKEN` | Token creado en Vercel (`vercel.com/account/tokens`) |
| `VERCEL_ORG_ID` | Campo `orgId` de `frontend/.vercel/project.json` |
| `VERCEL_PROJECT_ID` | Campo `projectId` de `frontend/.vercel/project.json` |
| `HF_SPACE_REPO` | `usuario/nombre-del-space` (ej. `film-axes/api`) |
| `HF_TOKEN` | Access Token de Hugging Face con permiso Write |

Con eso listo, cada merge a `main` de **cualquiera de los 3** actualiza automáticamente Vercel y Hugging Face Spaces. (Si todavía no cargaron los secrets, el workflow avisa y termina en verde sin romper `main`.)
