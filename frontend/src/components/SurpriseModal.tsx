"use client";

import { Bookmark, BookmarkCheck, Compass, ExternalLink, Eye, Film, Heart, RefreshCw, Shuffle, ThumbsDown, Tv, X } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiClientError, getFilmDetail, getSurprise } from "@/lib/api";
import {
  AXES,
  type AxisKey,
  type AxisMeta,
  type FilmCard,
  type FilmDetail,
  type Filters,
  type RecommendationCard,
  type UserVector,
} from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

interface SurpriseModalProps {
  open: boolean;
  user: UserVector;
  filters: Filters;
  axesMeta: AxisMeta[];
  onClose: () => void;
  onMarkSeen: (tconst: string) => void;
  onOpenDetail: (card: RecommendationCard) => void;
  onLikeFilm?: (film: FilmCard) => void;
  onDislikeFilm?: (film: FilmCard) => void;
  isInWishlist?: (tconst: string) => boolean;
  onToggleWishlist?: (film: FilmCard) => void;
}

export function SurpriseModal({
  open,
  user,
  filters,
  axesMeta,
  onClose,
  onMarkSeen,
  onOpenDetail,
  onLikeFilm,
  onDislikeFilm,
  isInWishlist,
  onToggleWishlist,
}: SurpriseModalProps) {
  const [mode, setMode] = useState<"affine" | "stretch">("affine");
  const [card, setCard] = useState<RecommendationCard | null>(null);
  const [detail, setDetail] = useState<FilmDetail | null>(null);
  const [shownTconsts, setShownTconsts] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [emptyNotice, setEmptyNotice] = useState<string | null>(null);

  const metaMap = Object.fromEntries(axesMeta.map((a) => [a.key, a])) as Record<
    AxisKey,
    AxisMeta | undefined
  >;

  const fetchSurprise = async (targetMode: "affine" | "stretch", excludeIds: string[]) => {
    setBusy(true);
    setEmptyNotice(null);
    setMode(targetMode);
    const sessionUser: UserVector = {
      ...user,
      seen: Array.from(new Set([...user.seen, ...excludeIds])),
    };
    try {
      const res = await getSurprise(sessionUser, filters, null, targetMode);
      setCard(res);
      setShownTconsts((prev) =>
        prev.includes(res.film.tconst) ? prev : [...prev, res.film.tconst],
      );
    } catch (err) {
      setCard(null);
      if (err instanceof ApiClientError && err.code === "no_candidates") {
        setEmptyNotice(
          targetMode === "stretch"
            ? "Ninguna película disponible contradice un eje fuerte de tu perfil con los filtros actuales."
            : "Ya no quedan más películas nuevas para sorprenderte con estos filtros.",
        );
      } else {
        setEmptyNotice(
          err instanceof ApiClientError
            ? err.message
            : "No pudimos buscar una sorpresa ahora.",
        );
      }
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (!open) return;
    setShownTconsts([]);
    setCard(null);
    setDetail(null);
    setEmptyNotice(null);
    void fetchSurprise("affine", []);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  useEffect(() => {
    if (!open || !card) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setDetail(null);
    getFilmDetail(card.film.tconst)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch(() => {
        if (!cancelled) setDetail(null);
      });
    return () => {
      cancelled = true;
    };
  }, [open, card]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const topContributions = card
    ? AXES.map((key, idx) => ({
        key,
        pct: card.explanation.contributions[key] ?? 0,
        filmVal: card.film.m[idx] ?? 0,
      }))
        .filter((item) => item.pct >= 1)
        .sort((a, b) => b.pct - a.pct)
        .slice(0, 3)
    : [];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: "rgba(0, 0, 0, 0.72)" }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="surprise-modal-title"
        className="max-h-[90vh] w-full max-w-2xl overflow-y-auto border p-5 sm:p-6"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-lg)",
          color: "var(--color-text)",
        }}
      >
        <div
          className="flex items-start justify-between gap-4 border-b pb-4"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="space-y-1">
            <h2
              id="surprise-modal-title"
              className="inline-flex items-center gap-2 text-2xl font-semibold tracking-tight"
              style={{ fontFamily: "var(--font-display)" }}
            >
              <Shuffle className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              Sorprendeme
            </h2>
            <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
              Elegimos una sola película por azar controlado entre las mejores candidatas, sin repetir.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar Sorprendeme"
            className="border p-2 transition-colors hover:opacity-80"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-4 flex flex-wrap gap-2">
          <button
            type="button"
            disabled={busy}
            aria-pressed={mode === "affine"}
            onClick={() => void fetchSurprise("affine", shownTconsts)}
            className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-semibold transition-colors"
            style={{
              backgroundColor:
                mode === "affine" ? "var(--color-accent)" : "var(--color-surface-raised)",
              borderColor: mode === "affine" ? "var(--color-accent)" : "var(--color-border)",
              color: mode === "affine" ? "var(--color-accent-contrast)" : "var(--color-text)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <Compass className="h-3.5 w-3.5" />
            Algo para mí
          </button>

          <button
            type="button"
            disabled={busy}
            aria-pressed={mode === "stretch"}
            onClick={() => void fetchSurprise("stretch", shownTconsts)}
            className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-semibold transition-colors"
            style={{
              backgroundColor:
                mode === "stretch" ? "var(--color-accent)" : "var(--color-surface-raised)",
              borderColor: mode === "stretch" ? "var(--color-accent)" : "var(--color-border)",
              color: mode === "stretch" ? "var(--color-accent-contrast)" : "var(--color-text)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <Shuffle className="h-3.5 w-3.5" />
            Sacame de mi zona
          </button>
        </div>

        {busy && (
          <p className="mt-6 text-sm" style={{ color: "var(--color-text-muted)" }}>
            Buscando una película para vos...
          </p>
        )}

        {!busy && emptyNotice && (
          <div
            role="status"
            className="mt-5 border p-4 text-sm"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text-muted)",
              borderRadius: "var(--radius-md)",
            }}
          >
            {emptyNotice}
          </div>
        )}

        {!busy && card && (() => {
          const openCardDetail = () => {
            onClose();
            onOpenDetail(card);
          };
          const backdropUrl =
            detail?.image_urls?.[0] || detail?.backdrop_url || card.film.poster_url;
          const providers = detail?.providers ?? [];

          return (
            <div
              className="relative mt-5 overflow-hidden border"
              style={{
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-lg)",
                backgroundColor: "var(--color-background)",
              }}
            >
              {backdropUrl && (
                <div className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden="true">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={backdropUrl}
                    alt=""
                    referrerPolicy="no-referrer"
                    className="h-full w-full scale-105 object-cover opacity-35"
                  />
                  <div
                    className="absolute inset-0"
                    style={{
                      background:
                        "linear-gradient(120deg, var(--color-media-scrim) 24%, var(--color-media-scrim-mid) 72%, rgba(10,10,12,0.45) 100%)",
                    }}
                  />
                </div>
              )}

              <div className="relative z-10 grid gap-5 p-4 sm:grid-cols-[175px_1fr] sm:p-5">
                <button
                  type="button"
                  onClick={openCardDetail}
                  aria-label={`Abrir ficha de ${card.film.title}`}
                  className="group mx-auto w-40 cursor-pointer text-left transition-transform hover:scale-[1.02] sm:w-full"
                >
                  <FilmPoster film={card.film} resolution="w780" compact />
                </button>

                <div className="space-y-3.5" style={{ color: backdropUrl ? "var(--color-media-text)" : "var(--color-text)" }}>
                  <div>
                    <button
                      type="button"
                      onClick={openCardDetail}
                      className="cursor-pointer text-left transition-opacity hover:opacity-85"
                    >
                      <h3
                        className="text-2xl font-semibold tracking-tight"
                        style={{ fontFamily: "var(--font-display)" }}
                      >
                        {card.film.title}
                      </h3>
                    </button>
                    <p
                      className="mt-1 text-xs tabular-nums"
                      style={{ color: backdropUrl ? "var(--color-media-text-muted)" : "var(--color-text-muted)" }}
                    >
                      {card.film.year}
                      {card.film.runtime_minutes ? ` · ${card.film.runtime_minutes} min` : ""}
                      {card.film.director_names.length > 0
                        ? ` · ${card.film.director_names.join(", ")}`
                        : ""}
                      {` · IMDb ${card.film.average_rating.toFixed(1)}`}
                    </p>
                  </div>

                  {detail?.overview && (
                    <p
                      className="line-clamp-3 text-xs leading-relaxed sm:text-sm"
                      style={{ color: backdropUrl ? "var(--color-media-text)" : "var(--color-text)" }}
                    >
                      {detail.overview}
                    </p>
                  )}

                  {providers.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      <span
                        className="inline-flex items-center gap-1 font-medium"
                        style={{ color: backdropUrl ? "var(--color-media-text-muted)" : "var(--color-text-muted)" }}
                      >
                        <Tv className="h-3 w-3" style={{ color: "var(--color-accent)" }} />
                        Dónde verla:
                      </span>
                      {providers.slice(0, 3).map((provider) => (
                        <a
                          key={provider.name}
                          href={provider.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 border px-2 py-0.5 font-medium transition-opacity hover:opacity-85"
                          style={{
                            backgroundColor: "var(--color-media-pill-bg)",
                            borderColor: "var(--color-media-pill-border)",
                            color: "var(--color-media-text)",
                            borderRadius: "var(--radius-sm)",
                          }}
                        >
                          {provider.name}
                          <ExternalLink className="h-2.5 w-2.5" />
                        </a>
                      ))}
                    </div>
                  )}

                  {topContributions.length > 0 && (
                    <ul className="space-y-1.5 text-xs">
                      {topContributions.map((item) => {
                        const meta = metaMap[item.key];
                        const label = meta
                          ? item.filmVal >= 0
                            ? meta.pos_label
                            : meta.neg_label
                          : item.key;
                        const color =
                          item.filmVal >= 0
                            ? "var(--color-pole-positive)"
                            : "var(--color-pole-negative)";
                        return (
                          <li key={item.key} className="space-y-0.5">
                            <div className="flex justify-between">
                              <span>{label}</span>
                              <span className="font-semibold tabular-nums">{Math.round(item.pct)}%</span>
                            </div>
                            <div
                              className="h-1.5 w-full overflow-hidden"
                              style={{
                                backgroundColor: "var(--color-surface-raised)",
                                borderRadius: "var(--radius-sm)",
                              }}
                            >
                              <div
                                className="h-full"
                                style={{
                                  width: `${Math.min(100, Math.round(item.pct))}%`,
                                  backgroundColor: color,
                                }}
                              />
                            </div>
                          </li>
                        );
                      })}
                    </ul>
                  )}

                  {card.explanation.contrasts.length > 0 && (
                    <p
                      className="text-xs"
                      style={{ color: backdropUrl ? "var(--color-media-text-muted)" : "var(--color-text-muted)" }}
                    >
                      <strong style={{ color: backdropUrl ? "var(--color-media-text)" : "var(--color-text)" }}>
                        Rompe con tu perfil en:
                      </strong>{" "}
                      {card.explanation.contrasts
                        .map((k) => {
                          const idx = AXES.indexOf(k);
                          const meta = metaMap[k];
                          if (!meta || idx < 0) return k;
                          return (card.film.m[idx] ?? 0) >= 0 ? meta.pos_label : meta.neg_label;
                        })
                        .join(" · ")}
                    </p>
                  )}

                  {card.explanation.anchors.length > 0 && (
                    <p
                      className="text-xs"
                      style={{ color: backdropUrl ? "var(--color-media-text-muted)" : "var(--color-text-muted)" }}
                    >
                      <strong style={{ color: backdropUrl ? "var(--color-media-text)" : "var(--color-text)" }}>
                        Por:
                      </strong>{" "}
                      {card.explanation.anchors.map((a) => a.title).join(", ")}
                    </p>
                  )}

                  <div className="flex flex-wrap gap-2 pt-2">
                    <button
                      type="button"
                      onClick={openCardDetail}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                      style={{
                        backgroundColor: "var(--color-accent)",
                        color: "var(--color-accent-contrast)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      <Film className="h-3.5 w-3.5" />
                      Ver ficha
                    </button>

                    <button
                      type="button"
                      onClick={() => void fetchSurprise(mode, shownTconsts)}
                      className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                      style={{
                        backgroundColor: "var(--color-media-pill-bg)",
                        borderColor: "var(--color-media-pill-border)",
                        color: "var(--color-media-text)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      Otra sorpresa
                    </button>

                    {onToggleWishlist && (() => {
                      const saved = isInWishlist ? isInWishlist(card.film.tconst) : false;
                      return (
                        <button
                          type="button"
                          aria-pressed={saved}
                          onClick={() => onToggleWishlist(card.film)}
                          className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium transition-opacity hover:opacity-90"
                          style={{
                            backgroundColor: saved ? "var(--color-accent)" : "var(--color-media-pill-bg)",
                            borderColor: saved ? "var(--color-accent)" : "var(--color-media-pill-border)",
                            color: saved ? "var(--color-accent-contrast)" : "var(--color-media-text)",
                            borderRadius: "var(--radius-md)",
                          }}
                        >
                          {saved ? (
                            <BookmarkCheck className="h-3.5 w-3.5" />
                          ) : (
                            <Bookmark className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                          )}
                          {saved ? "En Mi lista" : "Quiero ver"}
                        </button>
                      );
                    })()}

                    <button
                      type="button"
                      onClick={() => {
                        onMarkSeen(card.film.tconst);
                        void fetchSurprise(mode, [...shownTconsts, card.film.tconst]);
                      }}
                      className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium transition-opacity hover:opacity-90"
                      style={{
                        backgroundColor: "var(--color-media-pill-bg)",
                        borderColor: "var(--color-media-pill-border)",
                        color: "var(--color-media-text)",
                        borderRadius: "var(--radius-md)",
                      }}
                    >
                      <Eye className="h-3.5 w-3.5" />
                      Ya la vi
                    </button>

                    {onLikeFilm && (
                      <button
                        type="button"
                        title="Ya la vi · Me gustó"
                        onClick={() => {
                          onLikeFilm(card.film);
                          void fetchSurprise(mode, [...shownTconsts, card.film.tconst]);
                        }}
                        className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium transition-opacity hover:opacity-90"
                        style={{
                          backgroundColor: "var(--color-media-pill-bg)",
                          borderColor: "var(--color-media-pill-border)",
                          color: "var(--color-media-text)",
                          borderRadius: "var(--radius-md)",
                        }}
                      >
                        <Heart className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                        Me gustó
                      </button>
                    )}

                    {onDislikeFilm && (
                      <button
                        type="button"
                        onClick={() => {
                          onDislikeFilm(card.film);
                          void fetchSurprise(mode, [...shownTconsts, card.film.tconst]);
                        }}
                        className="inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium transition-opacity hover:opacity-90"
                        style={{
                          backgroundColor: "var(--color-media-pill-bg)",
                          borderColor: "var(--color-media-pill-border)",
                          color: "var(--color-media-text)",
                          borderRadius: "var(--radius-md)",
                        }}
                      >
                        <ThumbsDown className="h-3.5 w-3.5" />
                        No me interesa
                      </button>
                    )}
                  </div>
                </div>
              </div>
            </div>
          );
        })()}
      </div>
    </div>
  );
}
