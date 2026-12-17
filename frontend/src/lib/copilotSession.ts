import {
  AXES,
  type FilmCard,
  type Filters,
  type Lanes,
  type UserVector,
  type Vec7,
} from "./types";

export interface CopilotAppliedSession {
  uSession: Vec7;
  delta: Vec7;
  filters: Filters;
  references: FilmCard[];
  lanes: Lanes;
  narrative: string;
  fallback: boolean;
  prompt?: string;
}

export type HomeCopilotPresetId = "short" | "contemplative" | "tense" | "luminous";
export type FilmPivotPreset = "similar" | "lighter" | "intense" | "shorter";

export interface HomeCopilotPreset {
  id: HomeCopilotPresetId;
  label: string;
}

export const HOME_COPILOT_PRESETS: HomeCopilotPreset[] = [
  { id: "short", label: "Menos de 100 min" },
  { id: "contemplative", label: "Ritmo contemplativo" },
  { id: "tense", label: "Tensión sin respiro" },
  { id: "luminous", label: "Algo más luminoso" },
];

export const FILM_PIVOT_PRESETS: Array<{ id: FilmPivotPreset; label: string }> = [
  { id: "similar", label: "Parecidas a esta" },
  { id: "lighter", label: "Más luminosa" },
  { id: "intense", label: "Más intensa" },
  { id: "shorter", label: "Más corta" },
];

/**
 * Mirror ml/engine/copilot_session.py `session_vector` on client-side chip adjustments
 * so editing/removing chips stays deterministic with 0 LLM calls.
 */
export function computeSessionVector(userU: Vec7, delta: Vec7, refs: FilmCard[]): Vec7 {
  const base: Vec7 = refs.length
    ? (AXES.map(
        (_, k) => refs.reduce((acc, r) => acc + (r.m[k] ?? 0), 0) / refs.length,
      ) as Vec7)
    : userU;
  return AXES.map((_, k) =>
    Math.max(-1, Math.min(1, Number(((base[k] ?? 0) + (delta[k] ?? 0)).toFixed(4)))),
  ) as Vec7;
}

export function mergeWithBaseFilters(base: Filters, extra: Filters): Filters {
  const genresInclude = Array.from(
    new Set([...(base.genres_include ?? []), ...(extra.genres_include ?? [])]),
  );
  const genresExclude = Array.from(
    new Set([...(base.genres_exclude ?? []), ...(extra.genres_exclude ?? [])]),
  );
  const providers = Array.from(
    new Set([...(base.providers ?? []), ...(extra.providers ?? [])]),
  );
  const languages = Array.from(
    new Set([...(base.languages ?? []), ...(extra.languages ?? [])]),
  );
  const countries = Array.from(
    new Set([...(base.countries ?? []), ...(extra.countries ?? [])]),
  );
  const directors = Array.from(
    new Set([...(base.directors ?? []), ...(extra.directors ?? [])]),
  );
  const actors = Array.from(
    new Set([...(base.actors ?? []), ...(extra.actors ?? [])]),
  );
  return {
    runtime_min: extra.runtime_min ?? base.runtime_min ?? null,
    runtime_max: extra.runtime_max ?? base.runtime_max ?? null,
    year_min: extra.year_min ?? base.year_min ?? null,
    year_max: extra.year_max ?? base.year_max ?? null,
    genres_include: genresInclude,
    genres_exclude: genresExclude,
    providers,
    languages,
    countries,
    directors,
    actors,
    theme: extra.theme ?? base.theme ?? null,
  };
}

export function buildPresetPayload(
  presetId: HomeCopilotPresetId,
  baseFilters: Filters,
): {
  label: string;
  delta: Vec7;
  filters: Filters;
  references: FilmCard[];
  narrative: string;
} {
  // AXES order: [artifice, myth, traction, opacity, catharsis, ludic, epic]
  switch (presetId) {
    case "short":
      return {
        label: "Menos de 100 min",
        delta: [0, 0, 0.25, 0, 0, 0, -0.15],
        filters: mergeWithBaseFilters(baseFilters, { runtime_max: 100 }),
        references: [],
        narrative: "Recortamos la duración a 100 minutos manteniendo un pulso ágil dentro de tu perfil.",
      };
    case "contemplative":
      return {
        label: "Ritmo contemplativo",
        delta: [0.15, 0, -0.55, 0.35, 0, -0.1, 0],
        filters: mergeWithBaseFilters(baseFilters, {}),
        references: [],
        narrative: "Bajamos la tracción narrativa y abrimos espacio a la deriva y la sugerencia abierta.",
      };
    case "tense":
      return {
        label: "Tensión sin respiro",
        delta: [0, 0, 0.65, -0.1, 0.25, -0.35, 0],
        filters: mergeWithBaseFilters(baseFilters, {}),
        references: [],
        narrative: "Subimos al máximo la tracción y la intensidad dramática para una sesión al borde del asiento.",
      };
    case "luminous":
      return {
        label: "Algo más luminoso",
        delta: [0, 0, 0.1, -0.25, 0.2, 0.65, 0],
        filters: mergeWithBaseFilters(baseFilters, { genres_exclude: ["Horror"] }),
        references: [],
        narrative: "Corremos tu brújula hacia el polo lúdico e irónico, dejando afuera el terror pesado.",
      };
  }
}

export function buildFilmPivotPayload(
  film: FilmCard,
  preset: FilmPivotPreset,
  baseFilters: Filters,
): {
  label: string;
  delta: Vec7;
  filters: Filters;
  references: FilmCard[];
  narrative: string;
} {
  // AXES order: [artifice, myth, traction, opacity, catharsis, ludic, epic]
  switch (preset) {
    case "similar":
      return {
        label: `Parecidas a ${film.title}`,
        delta: [0, 0, 0, 0, 0, 0, 0],
        filters: mergeWithBaseFilters(baseFilters, {}),
        references: [film],
        narrative: `Tomamos «${film.title}» (${film.year}) como punto de partida para buscar afinidad directa por sensibilidad.`,
      };
    case "lighter":
      return {
        label: `Como ${film.title}, más luminosa`,
        delta: [0, 0, 0.05, -0.2, 0.15, 0.5, -0.1],
        filters: mergeWithBaseFilters(baseFilters, {}),
        references: [film],
        narrative: `Partimos de «${film.title}» suavizando la gravedad y sumando tono lúdico.`,
      };
    case "intense":
      return {
        label: `Como ${film.title}, más intensa`,
        delta: [0, 0.15, 0.45, 0, 0.35, -0.35, 0.2],
        filters: mergeWithBaseFilters(baseFilters, {}),
        references: [film],
        narrative: `Partimos de «${film.title}» empujando hacia mayor tracción dramática e intensidad emocional.`,
      };
    case "shorter":
      return {
        label: `Como ${film.title}, más corta`,
        delta: [0, 0, 0.15, 0, 0, 0, -0.15],
        filters: mergeWithBaseFilters(baseFilters, { runtime_max: 105 }),
        references: [film],
        narrative: `Buscamos el pulso de «${film.title}» concentrado en películas de hasta 105 minutos.`,
      };
  }
}

export const COPILOT_DELTA_OVERRIDE = 0.25;

/**
 * Mirror ml/engine/copilot_session.py `copilot_session_user` (D-169) so
 * historical SVD ratings never override reference-based or strong-delta sessions.
 */
export function buildSessionUser(
  user: UserVector,
  uSession: Vec7,
  refs: FilmCard[],
  delta: Vec7 = [0, 0, 0, 0, 0, 0, 0],
): UserVector {
  const refIds = refs.map((r) => r.tconst);
  const seen = Array.from(new Set([...user.seen, ...refIds]));
  const strongDelta = delta.some((x) => Math.abs(x) >= COPILOT_DELTA_OVERRIDE);

  if (refIds.length > 0 && strongDelta) {
    return {
      ...user,
      u: uSession,
      source: "coldstart",
      ratings: {},
      anchors_pool: refIds,
      seen,
    };
  }
  if (refIds.length > 0) {
    return {
      ...user,
      u: uSession,
      ratings: Object.fromEntries(refIds.map((t) => [t, 5.0])),
      anchors_pool: refIds,
      seen,
    };
  }
  if (strongDelta) {
    return {
      ...user,
      u: uSession,
      source: "coldstart",
      ratings: {},
      seen,
    };
  }
  return {
    ...user,
    u: uSession,
    seen,
  };
}
