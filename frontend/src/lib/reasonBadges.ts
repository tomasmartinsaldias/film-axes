import type { FilmCard, RecommendationCard } from "./types";

export interface ReasonBadge {
  id: string;
  label: string;
  kind: "anchor" | "social" | "discovery" | "consensus";
}

export function isLesserKnown(film: FilmCard, laneKey?: string): boolean {
  return film.num_votes < 50_000 || laneKey === "off_radar";
}

export function buildJustWatchUrl(title: string, year: number): string {
  const q = encodeURIComponent(`${title} ${year}`);
  return `https://www.justwatch.com/ar/buscar?q=${q}`;
}

export function buildReasonBadges(
  card: RecommendationCard,
  laneKey?: string,
): ReasonBadge[] {
  const { film, explanation } = card;
  const badges: ReasonBadge[] = [];

  if (explanation.anchors.length > 0) {
    badges.push({
      id: "anchor",
      label: `Porque te gustó ${explanation.anchors[0].title}`,
      kind: "anchor",
    });
  }

  if (laneKey === "optimal" && film.num_votes >= 100_000) {
    badges.push({
      id: "known-zone",
      label: "Conocida en tu zona",
      kind: "social",
    });
  } else if (explanation.anchors.length > 0) {
    badges.push({
      id: "similar-taste",
      label: "Gustos similares",
      kind: "social",
    });
  } else {
    badges.push({
      id: "others-liked",
      label: "A otras personas les gustó",
      kind: "social",
    });
  }

  if (isLesserKnown(film, laneKey)) {
    badges.push({
      id: "discovery",
      label: "Quizás no la conozcas",
      kind: "discovery",
    });
  }

  if (explanation.consensus_deviation) {
    badges.push({
      id: "consensus",
      label: "Desvío del consenso",
      kind: "consensus",
    });
  }

  return badges.slice(0, 4);
}
