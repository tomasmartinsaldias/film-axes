"use client";

import { Bookmark, Eye, Film, Heart, Trash2, X } from "lucide-react";
import { useEffect } from "react";
import type { FilmCard } from "@/lib/types";
import { FilmPoster } from "./FilmPoster";

interface WishlistDrawerProps {
  open: boolean;
  items: FilmCard[];
  onClose: () => void;
  onOpenFilm: (film: FilmCard) => void;
  onRemove: (tconst: string) => void;
  onMarkSeen: (tconst: string) => void;
  onLikeFilm: (film: FilmCard) => void;
}

export function WishlistDrawer({
  open,
  items,
  onClose,
  onOpenFilm,
  onRemove,
  onMarkSeen,
  onLikeFilm,
}: WishlistDrawerProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end"
      style={{ backgroundColor: "rgba(0, 0, 0, 0.68)" }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <aside
        role="dialog"
        aria-modal="true"
        aria-labelledby="wishlist-drawer-title"
        className="flex h-full w-full max-w-lg flex-col border-l"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          color: "var(--color-text)",
        }}
      >
        <div
          className="flex items-start justify-between gap-3 border-b p-5"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <Bookmark className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              <h2
                id="wishlist-drawer-title"
                className="text-xl font-semibold tracking-tight"
                style={{ fontFamily: "var(--font-display)" }}
              >
                Mi lista
              </h2>
              <span
                className="border px-2 py-0.5 text-xs font-semibold tabular-nums"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text-muted)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                {items.length}
              </span>
            </div>
            <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
              Películas que guardaste para ver cuando no sabés qué elegir.
            </p>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar Mi lista"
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

        <div className="flex-1 space-y-3 overflow-y-auto p-5">
          {items.length === 0 ? (
            <div
              className="space-y-2 border p-5 text-center"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <p className="text-sm font-medium" style={{ color: "var(--color-text)" }}>
                Todavía no guardaste películas en Mi lista
              </p>
              <p className="text-xs leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
                Tocá «Quiero ver» en cualquier película de Explorar, Sorprendeme o Descubrite para tenerla siempre a mano.
              </p>
            </div>
          ) : (
            <ul className="space-y-3">
              {items.map((film) => (
                <li
                  key={film.tconst}
                  className="flex gap-3 border p-3"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <button
                    type="button"
                    onClick={() => onOpenFilm(film)}
                    aria-label={`Abrir ficha de ${film.title}`}
                    className="w-16 shrink-0 text-left transition-opacity hover:opacity-90"
                  >
                    <FilmPoster film={film} compact />
                  </button>

                  <div className="flex min-w-0 flex-1 flex-col justify-between gap-2">
                    <div>
                      <button
                        type="button"
                        onClick={() => onOpenFilm(film)}
                        className="line-clamp-1 text-left text-sm font-semibold hover:underline"
                        style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
                      >
                        {film.title}
                      </button>
                      <p className="text-[11px] tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                        {film.year}
                        {film.runtime_minutes ? ` · ${film.runtime_minutes} min` : ""}
                        {` · IMDb ${film.average_rating.toFixed(1)}`}
                        {film.genres.length > 0 ? ` · ${film.genres.slice(0, 2).join(", ")}` : ""}
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => onOpenFilm(film)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-semibold transition-opacity hover:opacity-90"
                        style={{
                          backgroundColor: "var(--color-accent)",
                          color: "var(--color-accent-contrast)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        <Film className="h-3 w-3" />
                        Ver ficha
                      </button>

                      <button
                        type="button"
                        onClick={() => onLikeFilm(film)}
                        aria-label={`Me gustó ${film.title}`}
                        className="inline-flex items-center gap-1 border px-2 py-1 text-[11px] font-medium transition-colors hover:opacity-90"
                        style={{
                          backgroundColor: "var(--color-surface)",
                          borderColor: "var(--color-border)",
                          color: "var(--color-text)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        <Heart className="h-3 w-3" style={{ color: "var(--color-accent)" }} />
                        Me gustó
                      </button>

                      <button
                        type="button"
                        onClick={() => onMarkSeen(film.tconst)}
                        className="inline-flex items-center gap-1 border px-2 py-1 text-[11px] font-medium transition-colors hover:opacity-90"
                        style={{
                          backgroundColor: "var(--color-surface)",
                          borderColor: "var(--color-border)",
                          color: "var(--color-text-muted)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        <Eye className="h-3 w-3" />
                        Ya la vi
                      </button>

                      <button
                        type="button"
                        onClick={() => onRemove(film.tconst)}
                        aria-label={`Quitar ${film.title} de Mi lista`}
                        className="inline-flex items-center gap-1 border px-2 py-1 text-[11px] font-medium transition-colors hover:opacity-90"
                        style={{
                          backgroundColor: "transparent",
                          borderColor: "var(--color-border)",
                          color: "var(--color-text-muted)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        <Trash2 className="h-3 w-3" />
                        Quitar
                      </button>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </aside>
    </div>
  );
}
