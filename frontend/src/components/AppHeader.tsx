"use client";

import { Film, Palette } from "lucide-react";
import { THEME_LIST } from "@/themes/registry";
import { useTheme } from "./ThemeProvider";

export function AppHeader() {
  const { theme, setThemeId } = useTheme();

  return (
    <header
      className="border-b"
      style={{
        backgroundColor: "var(--color-surface)",
        borderColor: "var(--color-border)",
      }}
    >
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
        <div className="flex items-center gap-3">
          <div
            className="flex h-10 w-10 items-center justify-center border"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
              color: "var(--color-accent)",
            }}
            aria-hidden="true"
          >
            <Film className="h-5 w-5" />
          </div>
          <div>
            <span
              className="block text-xl font-semibold tracking-tight"
              style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
            >
              {theme.brand}
            </span>
            <span className="block text-xs" style={{ color: "var(--color-text-muted)" }}>
              {theme.tagline} · motor de 7 ejes
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2" role="group" aria-label="Marca white-label">
          <span
            className="hidden items-center gap-1.5 text-xs sm:inline-flex"
            style={{ color: "var(--color-text-muted)" }}
          >
            <Palette className="h-3.5 w-3.5" />
            Tema cliente
          </span>
          <div
            className="inline-flex border p-0.5"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
            }}
          >
            {THEME_LIST.map((item) => {
              const active = item.id === theme.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setThemeId(item.id)}
                  aria-pressed={active}
                  className="px-3 py-1.5 text-xs font-medium transition-colors"
                  style={{
                    borderRadius: "var(--radius-sm)",
                    backgroundColor: active ? "var(--color-accent)" : "transparent",
                    color: active ? "var(--color-accent-contrast)" : "var(--color-text-muted)",
                  }}
                >
                  {item.brand}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </header>
  );
}
