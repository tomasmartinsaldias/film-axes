# film-axes — contexto de producto

Archivo de contexto para Impeccable (`/impeccable init` lo lee y lo puede actualizar). Lo usan los agentes que trabajan en `frontend/`. El detalle de negocio está en el doc 1 y las pantallas en el doc 6.

## Platform

web

## Users

- **Quien compra (B2B):** equipos de producto de plataformas de streaming medianas y de VOD de cableoperadores (Qubit, Filmin, Flow, Claro Video). Evalúan si el motor les baja el *churn* y les mueve el catálogo de nicho.
- **Quien usa la app (B2C, bajo la marca del cliente):**
  - **Casual:** no sabe definir su gusto. Entra por los duelos de *Cold Start* (~30 s).
  - **Cinéfilo:** tiene Letterboxd, importa su `.zip` y espera que el perfil lo reconozca de inmediato.
- **Quien ve la demo:** el jurado de la defensa (17/12/2026). La demo se proyecta desde una laptop.

## Purpose

Que el espectador encuentre qué ver por **sensibilidad** y no por popularidad o género, y que **entienda por qué** se le recomienda cada película. Los momentos clave son:

1. **Onboarding:** 7–8 duelos "¿cuál preferís?" o el import del zip.
2. **Tarjeta de identidad:** barras divergentes de los 7 ejes, arquetipo y críticos afines (más el modo lúdico opcional *"¿A qué director / celebridad te parecés?"* en dos pools separados). Es el momento *Wrapped*: tiene que dar ganas de compartirla.
3. **Recomendaciones:** 3 carriles para todos ("En tu Zona Óptima", "Fuera de tu Radar", "Un Paso Afuera") y "Tu Watchlist" si se importó una, cada película con su explicación por ejes y anclas.
4. **Copiloto:** pedidos en lenguaje natural ("algo de acción y romance, como Drive pero más lento") y el botón "Sorprendeme" (*Algo para mí* o *Sacame de mi zona*).

## Constraints

- **White-label:** el producto se vende con la marca del cliente. El color de acento y el logo salen de tokens; nada de identidad propia hardcodeada en los componentes.
- **Explicabilidad siempre visible:** ninguna recomendación aparece sin su motivo (ejes que más aportan y películas ancla).
- **Ejes en `[-1, 1]`:** las barras nacen de un `0` central, con etiquetas en ambos polos. Los dos polos son igualmente válidos: ningún color debe sugerir que uno es "bueno" y el otro "malo". Nada de gráficos radar (doc 6 §6.2).
- **El LLM no inventa títulos:** la UI solo muestra películas que vienen del backend.
- **Invitado por defecto + cuenta opcional:** la app funciona sin login desde `localStorage`, y quien quiera puede crear una cuenta simple (usuario + contraseña) para guardar y sincronizar su perfil.
- **Idioma:** castellano rioplatense ("elegí", "mirá"), tuteo con voseo.
- **Proyector:** contraste alto y tipografía legible a distancia.

## Terminology

- **Ejes:** las etiquetas de los polos salen de `GET /meta/axes`; no se escriben a mano.
- **Carriles:** "En tu Zona Óptima", "Fuera de tu Radar", "Un Paso Afuera"; aparte, "Tu Watchlist".
- **Duelo:** el par de películas del *Cold Start*.
- **Arquetipo:** el perfil de espectador asignado por clustering.
- **Copiloto:** el chat. No le decimos "IA" ni "asistente" en la UI.

## Evidence on hand

- Docs `1.` a `8.` y `contracts.md` (modelos y endpoints).
- Mocks en `data/mocks/` para desarrollar sin backend real.
- Todavía no hay usuarios reales: el piloto es el Día 5 (doc 7 §7.4).

## Open questions

- La estética de la demo: hay una propuesta en `design/tema-demo-sugerido.md`, todavía sin elegir.
- Las dos marcas ficticias para mostrar el cambio de tema en vivo.
