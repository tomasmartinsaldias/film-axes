import type { BayesState, FilmCard, UserVector, Vec7 } from "./types";

export type FilmFeedbackKind = "like" | "dislike";

export interface FeedbackEntry {
  tconst: string;
  title: string;
  year: number;
  m: Vec7;
  status: "seen" | "like" | "dislike";
}

function clampAxis(value: number): number {
  return Math.max(-1, Math.min(1, Number(value.toFixed(4))));
}

/**
 * Sync BayesState with the user's current profile and cap posterior variance
 * so Descubrite acts as smooth refinement rather than high-variance cold start.
 */
export function calibrateBayesForDescubrite(
  state: BayesState,
  user: UserVector,
): BayesState {
  const trace = state.sigma.reduce(
    (sum, row, idx) => sum + Math.max(0, row?.[idx] ?? 0),
    0,
  );
  const scale = trace > 1.0 ? 1.0 / trace : 1.0;
  const calibratedSigma = state.sigma.map((row) =>
    row.map((val) => Number((val * scale).toFixed(6))),
  );
  return {
    ...state,
    mu: [...user.u],
    sigma: calibratedSigma,
    seen: Array.from(new Set([...state.seen, ...user.seen])),
  };
}

/**
 * Move each axis toward nextRawMu while capping per-duel delta to maxDelta
 * and preserving strict [-1, 1] bounds.
 */
export function capAxisStep(
  prevU: Vec7,
  nextRawMu: number[],
  maxDelta = 0.25,
): Vec7 {
  return prevU.map((prev, idx) => {
    const rawTarget = nextRawMu[idx] ?? prev;
    const clampedTarget = Math.max(-1, Math.min(1, rawTarget));
    const delta = Math.max(-maxDelta, Math.min(maxDelta, clampedTarget - prev));
    return clampAxis(prev + delta);
  }) as Vec7;
}

/**
 * Update a user's 7-axis vector, anchors_pool, ratings (SVD collaborative signal),
 * seen list, and watchlist in response to an explicit "Me gustó" or "No me interesa".
 */
export function applyFilmFeedback(
  user: UserVector,
  film: Pick<FilmCard, "tconst" | "m">,
  kind: FilmFeedbackKind,
  options?: { markSeen?: boolean },
): UserVector {
  const markSeen = options?.markSeen ?? true;
  const existingRatings = { ...(user.ratings ?? {}) };
  const nSignals = Object.keys(existingRatings).length + user.anchors_pool.length;
  const likeStep = Math.max(0.06, 0.22 / (1 + nSignals * 0.08));
  const dislikeStep = Math.max(0.05, 0.16 / (1 + nSignals * 0.08));

  const nextU = user.u.map((val, idx) => {
    const target = film.m[idx] ?? 0;
    if (kind === "like") {
      return clampAxis(val + likeStep * (target - val));
    }
    return clampAxis(val - dislikeStep * target);
  }) as Vec7;

  // Preserve prior cold-start anchors in SVD collaborative inputs when adding ratings.
  if (Object.keys(existingRatings).length === 0 && user.anchors_pool.length > 0) {
    for (const anchorId of user.anchors_pool) {
      existingRatings[anchorId] = 4.5;
    }
  }
  existingRatings[film.tconst] = kind === "like" ? 5.0 : 0.5;

  const nextAnchors =
    kind === "like"
      ? user.anchors_pool.includes(film.tconst)
        ? user.anchors_pool
        : [...user.anchors_pool, film.tconst]
      : user.anchors_pool.filter((id) => id !== film.tconst);

  const shouldMarkSeen = markSeen || kind === "dislike";
  const nextSeen = shouldMarkSeen
    ? user.seen.includes(film.tconst)
      ? user.seen
      : [...user.seen, film.tconst]
    : user.seen;

  const nextWatchlist = shouldMarkSeen
    ? user.watchlist.filter((item) => item.tconst !== film.tconst)
    : user.watchlist;

  return {
    ...user,
    u: nextU,
    anchors_pool: nextAnchors,
    seen: nextSeen,
    watchlist: nextWatchlist,
    ratings: existingRatings,
  };
}

/**
 * Merge optional cold-start favorite films into UserVector without altering the
 * 7-axis posterior u. Assigning 5.0 ratings turns on collaborative SVD64 signal
 * and places favorites first in anchors_pool and seen.
 */
export function applyColdStartFavorites(
  user: UserVector,
  favorites: Pick<FilmCard, "tconst">[],
  previous?: Pick<UserVector, "ratings" | "anchors_pool" | "seen" | "watchlist"> | null,
): UserVector {
  const favIds = Array.from(new Set(favorites.map((f) => f.tconst).filter(Boolean)));
  const mergedRatings: Record<string, number> = {
    ...(previous?.ratings ?? {}),
    ...(user.ratings ?? {}),
  };
  for (const id of favIds) {
    mergedRatings[id] = 5.0;
  }
  const hasRatings = Object.keys(mergedRatings).length > 0;
  const seenWatchlist = new Set<string>();
  const mergedWatchlist = [...user.watchlist, ...(previous?.watchlist ?? [])].filter((item) => {
    if (seenWatchlist.has(item.tconst)) return false;
    seenWatchlist.add(item.tconst);
    return true;
  });
  return {
    ...user,
    ratings: hasRatings ? mergedRatings : (user.ratings ?? {}),
    anchors_pool: Array.from(
      new Set([...favIds, ...(previous?.anchors_pool ?? []), ...user.anchors_pool]),
    ),
    seen: Array.from(
      new Set([...user.seen, ...(previous?.seen ?? []), ...favIds]),
    ),
    watchlist: mergedWatchlist,
  };
}
