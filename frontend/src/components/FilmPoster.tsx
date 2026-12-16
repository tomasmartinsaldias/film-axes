"use client";

import { Star } from "lucide-react";
import { useEffect, useState } from "react";
import type { FilmCard } from "@/lib/types";

interface FilmPosterProps {
  film: FilmCard;
  compact?: boolean;
  resolution?: "w500" | "w780";
  fitHeight?: boolean;
  className?: string;
}

function resolvePosterUrl(url: string | null, resolution: "w500" | "w780"): string | null {
  if (!url) return null;
  if (resolution === "w780" && url.includes("/t/p/w500/")) {
    return url.replace("/t/p/w500/", "/t/p/w780/");
  }
  return url;
}

export function FilmPoster({
  film,
  compact = false,
  resolution = "w500",
  fitHeight = false,
  className = "",
}: FilmPosterProps) {
  const [imgFailed, setImgFailed] = useState(false);
  const [loaded, setLoaded] = useState(false);

  const imageUrl = resolvePosterUrl(film.poster_url, resolution);

  useEffect(() => {
    setImgFailed(false);
    setLoaded(false);
  }, [film.tconst, imageUrl]);

  const showImage = Boolean(imageUrl) && !imgFailed;
  const sizeClass = fitHeight ? "aspect-[2/3] h-full max-w-full" : "aspect-[2/3] w-full";

  if (showImage && imageUrl) {
    return (
      <div
        className={`relative ${sizeClass} overflow-hidden border ${className}`}
        style={{
          backgroundColor: "var(--color-surface-raised)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-md)",
        }}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={imageUrl}
          alt={`Póster de ${film.title} (${film.year})`}
          loading="lazy"
          referrerPolicy="no-referrer"
          className={`h-full w-full object-cover transition-all duration-300 motion-safe:group-hover:scale-[1.03] ${
            loaded ? "opacity-100" : "opacity-80"
          }`}
          onLoad={() => setLoaded(true)}
          onError={() => setImgFailed(true)}
        />
      </div>
    );
  }

  return (
    <div
      className={`flex ${sizeClass} flex-col justify-between border p-4 text-left sm:p-5 ${className}`}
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
          className={
            compact
              ? "text-base leading-snug font-semibold"
              : "text-xl leading-snug font-semibold sm:text-2xl"
          }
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
