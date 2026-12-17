"use client";

import { Film } from "lucide-react";
import { useTheme } from "./ThemeProvider";

export function AppHeader() {
  const { theme } = useTheme();

  return (
    <header
      className="sticky top-0 z-30 block h-16 w-full border-b backdrop-blur-md"
      style={{
        backgroundColor: "color-mix(in srgb, var(--color-background) 84%, transparent)",
        borderColor: "color-mix(in srgb, var(--color-border) 65%, transparent)",
      }}
    >
      <div className="mx-auto flex h-full w-full max-w-[1600px] items-center gap-2.5 px-4 sm:px-8 lg:px-10">
        <div
          className="flex h-8 w-8 items-center justify-center border"
          style={{
            backgroundColor: "var(--color-surface-raised)",
            borderColor: "var(--color-border)",
            borderRadius: "var(--radius-sm)",
            color: "var(--color-accent)",
          }}
          aria-hidden="true"
        >
          <Film className="h-4 w-4" />
        </div>
        <span
          className="text-lg leading-none font-semibold tracking-tight"
          style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
        >
          {theme.brand}
        </span>
      </div>
    </header>
  );
}
