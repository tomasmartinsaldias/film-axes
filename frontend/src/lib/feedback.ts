import type { FilmCard, UserVector, Vec7 } from "./types";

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
