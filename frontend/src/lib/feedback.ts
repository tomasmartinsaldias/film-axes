import type { BayesState, FilmCard, UserVector, Vec7 } from "./types";

export type FilmFeedbackKind = "like" | "dislike";

export interface FeedbackEntry {
  tconst: string;
  title: string;
  year: number;
  m: Vec7;
  status: "seen" | "like" | "dislike";
  deltaU?: Vec7;
  wasSeenBefore?: boolean;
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
 * Undo a prior "like" or "dislike" feedback entry on UserVector, restoring u,
 * ratings, anchors_pool, and seen (unless the film had been marked seen before).
 */
export function revertFilmFeedback(
  user: UserVector,
  film: Pick<FilmCard, "tconst" | "m">,
  entry: Pick<FeedbackEntry, "status" | "deltaU" | "wasSeenBefore">,
): UserVector {
  if (entry.status !== "like" && entry.status !== "dislike") {
    return user;
  }

  const nextRatings = { ...(user.ratings ?? {}) };
  delete nextRatings[film.tconst];

  let nextU: Vec7;
  if (entry.deltaU && entry.deltaU.length === 7) {
    nextU = user.u.map((val, idx) => clampAxis(val - (entry.deltaU![idx] ?? 0))) as Vec7;
  } else {
    const prevAnchorsCount = user.anchors_pool.filter((id) => id !== film.tconst).length;
    const prevSignals = Object.keys(nextRatings).length + prevAnchorsCount;
    const likeStep = Math.max(0.06, 0.22 / (1 + prevSignals * 0.08));
    const dislikeStep = Math.max(0.05, 0.16 / (1 + prevSignals * 0.08));
    nextU = user.u.map((val, idx) => {
      const target = film.m[idx] ?? 0;
      if (entry.status === "like") {
        return clampAxis((val - likeStep * target) / (1 - likeStep));
      }
      return clampAxis(val + dislikeStep * target);
    }) as Vec7;
  }

  const nextAnchors = user.anchors_pool.filter((id) => id !== film.tconst);
  const nextSeen = entry.wasSeenBefore
    ? user.seen
    : user.seen.filter((id) => id !== film.tconst);

  return {
    ...user,
    u: nextU,
    anchors_pool: nextAnchors,
    seen: nextSeen,
    ratings: nextRatings,
  };
}

/**
 * Toggle or switch a film's "like" / "dislike" feedback cleanly without drifting u.
 * Clicking an already-active kind with `allowToggleOff !== false` reverts it.
 */
export function toggleFilmFeedback(
  user: UserVector,
  history: FeedbackEntry[],
  film: Pick<FilmCard, "tconst" | "title" | "year" | "m">,
  kind: FilmFeedbackKind,
  options?: { markSeen?: boolean; allowToggleOff?: boolean },
): {
  user: UserVector;
  history: FeedbackEntry[];
  action: "applied" | "reverted";
  status: "seen" | "like" | "dislike" | null;
} {
  const markSeen = options?.markSeen ?? true;
  const allowToggleOff = options?.allowToggleOff ?? true;
  const existing = history.find((item) => item.tconst === film.tconst);

  if (existing && existing.status === kind && allowToggleOff) {
    const revertedUser = revertFilmFeedback(user, film, existing);
    const nextHistory: FeedbackEntry[] = existing.wasSeenBefore
      ? history.map((item) =>
          item.tconst === film.tconst
            ? {
                tconst: item.tconst,
                title: item.title,
                year: item.year,
                m: item.m,
                status: "seen",
                wasSeenBefore: true,
              }
            : item,
        )
      : history.filter((item) => item.tconst !== film.tconst);
    return {
      user: revertedUser,
      history: nextHistory,
      action: "reverted",
      status: existing.wasSeenBefore ? "seen" : null,
    };
  }

  const baseUser =
    existing && (existing.status === "like" || existing.status === "dislike")
      ? revertFilmFeedback(user, film, existing)
      : user;
  const wasSeenBefore =
    existing?.wasSeenBefore ??
    (existing?.status === "seen" || baseUser.seen.includes(film.tconst));

  const nextUser = applyFilmFeedback(baseUser, film, kind, { markSeen });
  const deltaU = nextUser.u.map((val, idx) =>
    Number((val - (baseUser.u[idx] ?? 0)).toFixed(4)),
  ) as Vec7;

  const entry: FeedbackEntry = {
    tconst: film.tconst,
    title: film.title,
    year: film.year,
    m: film.m,
    status: kind,
    deltaU,
    wasSeenBefore,
  };
  const nextHistory = [entry, ...history.filter((item) => item.tconst !== film.tconst)].slice(
    0,
    100,
  );
  return {
    user: nextUser,
    history: nextHistory,
    action: "applied",
    status: kind,
  };
}

/**
 * Merge optional cold-start favorite films into UserVector without altering the
 * 7-axis posterior u. The 5.0 ratings count as positive likes, so they partially
 * interpolate COLDSTART_WEIGHTS -> WEIGHTS (D-176) and feed SVD64; favorites go
 * first in anchors_pool and seen.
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
