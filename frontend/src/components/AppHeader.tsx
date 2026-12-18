"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useSyncExternalStore } from "react";
import {
  getUserLibraryState,
  hydrateUserLibrary,
  subscribeUserLibrary,
} from "@/lib/userLibraryStore";
import { LetteLogo } from "./LetteLogo";

const NAV_ITEMS = [
  { href: "/explorar", label: "Explorar" },
  { href: "/copiloto", label: "Copiloto" },
  { href: "/retrato", label: "Retrato" },
  { href: "/perfil", label: "Tu perfil" },
] as const;

export function AppHeader() {
  const pathname = usePathname() || "/explorar";
  const library = useSyncExternalStore(
    subscribeUserLibrary,
    getUserLibraryState,
    getUserLibraryState,
  );

  useEffect(() => {
    hydrateUserLibrary();
  }, []);

  const savedCount = library.saved.length;

  return (
    <header
      className="sticky top-0 z-30 block h-16 w-full border-b backdrop-blur-md"
      style={{
        backgroundColor: "color-mix(in srgb, var(--color-background) 88%, transparent)",
        borderColor: "var(--color-border)",
      }}
    >
      <div className="mx-auto flex h-full w-full max-w-[1600px] items-center justify-between gap-2 px-3 sm:gap-4 sm:px-8 lg:px-10">
        <Link
          href="/explorar"
          aria-label="Lette, ir a Explorar"
          className="inline-flex items-center gap-2.5 rounded-full py-1 transition-opacity hover:opacity-85"
        >
          <LetteLogo className="h-6 w-11 shrink-0" />
          <span
            className="hidden text-xl leading-none sm:inline font-semibold tracking-tight"
            style={{ fontFamily: "var(--font-display)", color: "var(--color-text)" }}
          >
            Lette
          </span>
        </Link>

        <nav aria-label="Navegación principal" className="flex items-center gap-0.5 sm:gap-3">
          {NAV_ITEMS.map((item) => {
            const active =
              item.href === "/explorar"
                ? pathname === "/" || pathname.startsWith("/explorar")
                : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-1.5 sm:px-3.5 text-xs font-semibold transition-colors sm:text-sm"
                style={{
                  backgroundColor: active
                    ? "var(--color-accent)"
                    : "transparent",
                  color: active
                    ? "var(--color-accent-contrast)"
                    : "var(--color-text-muted)",
                }}
              >
                <span>{item.label}</span>
                {item.href === "/perfil" && savedCount > 0 && (
                  <span
                    className="tabular-nums rounded-full px-1.5 py-0.5 text-[10px] leading-none font-bold"
                    style={{
                      backgroundColor: active
                        ? "var(--color-lette-orange)"
                        : "var(--color-surface-raised)",
                      color: active
                        ? "var(--color-accent-contrast)"
                        : "var(--color-text)",
                    }}
                  >
                    {savedCount}
                  </span>
                )}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
