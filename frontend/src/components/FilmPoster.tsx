"use client";

import { Star } from "lucide-react";
import { useEffect, useState } from "react";
import type { FilmCard } from "@/lib/types";

interface FilmPosterProps {
  film: FilmCard;
  compact?: boolean;
}

export function FilmPoster({ film, compact = false }: FilmPosterProps) {
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    setImgFailed(false);
  }, [film.tconst, film.poster_url]);

  const showImage = Boolean(film.poster_url) && !imgFailed;

  if (showImage && film.poster_url) {
    return (
      <div
        className="relative aspect-[2/3] w-full overflow-hidden border"
        style={{
          backgroundColor: "var(--color-surface-raised)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-md)",
        }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={film.poster_url}
          alt={`Póster de ${film.title} (${film.year})`}
          className="h-full w-full object-cover"
          onError={() => setImgFailed(true)}
        />
      </div>
    );
  }

  return (
    <div
      className="flex aspect-[2/3] w-full flex-col justify-between border p-4 text-left sm:p-5"
      style={{
        backgroundColor: "var(--color-surface-raised)",
        borderColor: "var(--color-border)",
        borderRadius: "var(--radius-md)",
      }}
    >
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
          {film.year}
        </span>
        <span
          className="inline-flex items-center gap-1 tabular-nums"
          style={{ color: "var(--color-text)" }}
        >
          <Star className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
          {film.average_rating.toFixed(1)}
        </span>
      </div>

      <div className="space-y-2">
        <p
          className={compact ? "text-base leading-snug font-semibold" : "text-xl leading-snug font-semibold sm:text-2xl"}
          style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
        >
          {film.title}
        </p>
        {film.director_names.length > 0 && (
          <p className="text-xs sm:text-sm" style={{ color: "var(--color-text-muted)" }}>
            {film.director_names.join(", ")}
          </p>
        )}
      </div>

      <div className="flex flex-wrap gap-1.5">
        {film.genres.slice(0, 3).map((genre) => (
          <span
            key={genre}
            className="border px-2 py-0.5 text-[11px]"
            style={{
              backgroundColor: "var(--color-surface)",
              borderColor: "var(--color-border)",
              color: "var(--color-text-muted)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            {genre}
          </span>
        ))}
      </div>
    </div>
  );
}
