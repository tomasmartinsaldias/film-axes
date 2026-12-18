import type { FilmCard } from "./types";

export function isLesserKnown(film: FilmCard, laneKey?: string): boolean {
  return film.num_votes < 50_000 || laneKey === "off_radar";
}

export function buildJustWatchUrl(title: string, year: number): string {
  const q = encodeURIComponent(`${title} ${year}`);
  return `https://www.justwatch.com/ar/buscar?q=${q}`;
}
