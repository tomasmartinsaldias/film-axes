"use client";

import { ExternalLink, X } from "lucide-react";
import { useEffect } from "react";
import { createPortal } from "react-dom";

interface MobileTrailerModalProps {
  trailerKey: string;
  title: string;
  year?: number;
  onClose: () => void;
}

export function MobileTrailerModal({
  trailerKey,
  title,
  year,
  onClose,
}: MobileTrailerModalProps) {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopImmediatePropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [onClose]);

  const content = (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Tráiler de ${title}`}
      onTouchStart={(event) => event.stopPropagation()}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      className="fixed inset-0 z-[100] flex flex-col justify-center gap-3"
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 100,
        width: "100vw",
        maxWidth: "100vw",
        height: "100dvh",
        backgroundColor: "var(--color-background)",
      }}
    >
      <div className="flex w-full items-center justify-between gap-2 px-4 py-1">
        <a
          href={`https://www.youtube.com/watch?v=${trailerKey}`}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 border px-2.5 py-1.5 text-xs font-medium"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            color: "var(--color-text)",
            borderRadius: "var(--radius-sm)",
          }}
        >
          <ExternalLink className="h-3 w-3" />
          Abrir en YouTube
        </a>

        <button
          type="button"
          aria-label="Cerrar tráiler"
          onClick={onClose}
          className="inline-flex items-center gap-1 border px-3 py-1.5 text-xs font-semibold"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            color: "var(--color-text)",
            borderRadius: "var(--radius-sm)",
          }}
        >
          <X className="h-3.5 w-3.5" />
          Cerrar tráiler
        </button>
      </div>

      <div
        className="relative aspect-video w-screen shrink-0 overflow-hidden border-y"
        style={{
          position: "relative",
          width: "100vw",
          maxWidth: "100vw",
          height: "56.25vw",
          minHeight: "230px",
          maxHeight: "75dvh",
          backgroundColor: "var(--color-background)",
          borderColor: "var(--color-border)",
        }}
      >
        <iframe
          key={trailerKey}
          title={`Tráiler de ${title}`}
          src={`https://www.youtube-nocookie.com/embed/${trailerKey}?autoplay=1&playsinline=1&rel=0&modestbranding=1`}
          allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
          allowFullScreen
          className="absolute inset-0 block h-full w-full border-0"
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            width: "100vw",
            maxWidth: "100vw",
            height: "100%",
            border: 0,
            display: "block",
          }}
        />
      </div>

      <p className="px-4 text-xs font-medium" style={{ color: "var(--color-text-muted)" }}>
        {title}
        {year ? ` (${year})` : ""}
      </p>
    </div>
  );

  if (typeof document === "undefined") {
    return null;
  }

  return createPortal(content, document.body);
}
