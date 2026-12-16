"use client";

import { Film, Palette } from "lucide-react";
import Link from "next/link";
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
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        <Link href="/" className="flex items-center gap-2.5 transition-opacity hover:opacity-85">
          <div
            className="flex h-9 w-9 items-center justify-center border"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
              color: "var(--color-accent)",
            }}
            aria-hidden="true"
          >
            <Film className="h-4 w-4" />
          </div>
          <div>
            <span
              className="block text-lg leading-none font-semibold tracking-tight"
              style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
            >
              {theme.brand}
            </span>
            <span className="mt-0.5 block text-[11px]" style={{ color: "var(--color-text-muted)" }}>
              {theme.tagline} · 7 ejes
            </span>
          </div>
        </Link>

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
                  className="px-2.5 py-1 text-xs font-medium transition-colors"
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
