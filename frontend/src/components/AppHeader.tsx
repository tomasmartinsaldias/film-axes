"use client";

import {
  Bookmark,
  Compass,
  Film,
  Filter,
  MessageSquare,
  Shuffle,
  User,
} from "lucide-react";
import Link from "next/link";
import { THEME_LIST } from "@/themes/registry";
import { useTheme } from "./ThemeProvider";

export type HeaderRoute =
  | "landing"
  | "onboarding"
  | "import"
  | "explore"
  | "descubrite"
  | "profile";

interface AppHeaderProps {
  activeRoute?: HeaderRoute;
  hasProfile?: boolean;
  archetypeName?: string | null;
  onNavigate?: (route: "landing" | "explore" | "descubrite" | "profile") => void;
  filtersOpen?: boolean;
  hasActiveFilters?: boolean;
  onToggleFilters?: () => void;
  onOpenCopilot?: () => void;
  onOpenSurprise?: () => void;
  wishlistCount?: number;
  onOpenWishlist?: () => void;
  hideOnMobile?: boolean;
}

export function AppHeader({
  activeRoute,
  hasProfile = false,
  archetypeName = null,
  onNavigate,
  filtersOpen = false,
  hasActiveFilters = false,
  onToggleFilters,
  onOpenCopilot,
  onOpenSurprise,
  wishlistCount = 0,
  onOpenWishlist,
  hideOnMobile = false,
}: AppHeaderProps) {
  const { theme, setThemeId } = useTheme();

  const brandContent = (
    <>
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
    </>
  );

  const navItems: Array<{
    route: "explore" | "descubrite" | "profile";
    label: string;
    icon: typeof Film;
  }> = [
    { route: "explore", label: "Explorar", icon: Film },
    { route: "descubrite", label: "Descubrite", icon: Compass },
    { route: "profile", label: "Tu Perfil", icon: User },
  ];

  return (
    <header
      className={`${hideOnMobile ? "hidden md:block" : "block"} sticky top-0 z-30 h-16 w-full border-b backdrop-blur-md`}
      style={{
        backgroundColor: "color-mix(in srgb, var(--color-background) 84%, transparent)",
        borderColor: "color-mix(in srgb, var(--color-border) 65%, transparent)",
      }}
    >
      <div className="mx-auto flex h-full w-full max-w-[1600px] items-center justify-between gap-4 px-4 sm:px-8 lg:px-10">
        <div className="flex min-w-0 items-center gap-6">
          {onNavigate ? (
            <button
              type="button"
              onClick={() => onNavigate(hasProfile ? "explore" : "landing")}
              className="flex shrink-0 items-center gap-2.5 text-left transition-opacity hover:opacity-85"
            >
              {brandContent}
            </button>
          ) : (
            <Link href="/" className="flex shrink-0 items-center gap-2.5 transition-opacity hover:opacity-85">
              {brandContent}
            </Link>
          )}

          {hasProfile && onNavigate && (
            <nav
              role="tablist"
              aria-label="Vistas del recomendador"
              className="hidden h-16 items-center gap-5 md:flex"
            >
              {navItems.map((item) => {
                const active = activeRoute === item.route;
                const Icon = item.icon;
                return (
                  <button
                    key={item.route}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => onNavigate(item.route)}
                    className="inline-flex h-full items-center gap-1.5 border-b-2 px-1 text-sm font-medium transition-colors"
                    style={{
                      borderColor: active ? "var(--color-accent)" : "transparent",
                      color: active ? "var(--color-text)" : "var(--color-text-muted)",
                    }}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {item.label}
                  </button>
                );
              })}
            </nav>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2 sm:gap-2.5">
          {hasProfile && (
            <>
              <div className="flex items-center gap-1.5 md:hidden">
                {activeRoute === "explore" && onToggleFilters && (
                  <button
                    type="button"
                    aria-expanded={filtersOpen}
                    aria-label="Filtros"
                    onClick={onToggleFilters}
                    className="inline-flex items-center gap-1 border px-2.5 py-1.5 text-xs font-medium"
                    style={{
                      backgroundColor:
                        filtersOpen || hasActiveFilters ? "var(--color-surface-raised)" : "transparent",
                      borderColor: hasActiveFilters ? "var(--color-accent)" : "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    <Filter className="h-3.5 w-3.5" />
                    <span className="sr-only sm:not-sr-only">Filtros</span>
                  </button>
                )}
                {onOpenWishlist && (
                  <button
                    type="button"
                    onClick={onOpenWishlist}
                    aria-label="Abrir Mi lista"
                    className="inline-flex items-center gap-1 border px-2.5 py-1.5 text-xs font-medium"
                    style={{
                      backgroundColor: "transparent",
                      borderColor: wishlistCount > 0 ? "var(--color-accent)" : "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    <Bookmark className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                    {wishlistCount > 0 && (
                      <span className="tabular-nums text-[11px] font-semibold">{wishlistCount}</span>
                    )}
                  </button>
                )}
              </div>

              <div className="hidden items-center gap-2 md:flex">
                {activeRoute === "explore" && onToggleFilters && (
                  <button
                    type="button"
                    aria-expanded={filtersOpen}
                    onClick={onToggleFilters}
                    className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors hover:opacity-90"
                    style={{
                      backgroundColor:
                        filtersOpen || hasActiveFilters ? "var(--color-surface-raised)" : "transparent",
                      borderColor: hasActiveFilters ? "var(--color-accent)" : "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    <Filter className="h-3.5 w-3.5" />
                    Filtros
                  </button>
                )}

                {onOpenWishlist && (
                  <button
                    type="button"
                    onClick={onOpenWishlist}
                    className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors hover:opacity-90"
                    style={{
                      backgroundColor: "transparent",
                      borderColor: wishlistCount > 0 ? "var(--color-accent)" : "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    <Bookmark className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                    Mi lista
                    {wishlistCount > 0 && (
                      <span
                        className="px-1.5 py-0.25 text-[10px] font-semibold tabular-nums"
                        style={{
                          backgroundColor: "var(--color-accent)",
                          color: "var(--color-accent-contrast)",
                          borderRadius: "var(--radius-sm)",
                        }}
                      >
                        {wishlistCount}
                      </span>
                    )}
                  </button>
                )}

                {onOpenSurprise && (
                  <button
                    type="button"
                    onClick={onOpenSurprise}
                    className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors hover:opacity-90"
                    style={{
                      backgroundColor: "transparent",
                      borderColor: "var(--color-border)",
                      color: "var(--color-text)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    <Shuffle className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
                    Sorprendeme
                  </button>
                )}

                {onOpenCopilot && (
                  <button
                    type="button"
                    onClick={onOpenCopilot}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
                    style={{
                      backgroundColor: "var(--color-accent)",
                      color: "var(--color-accent-contrast)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    <MessageSquare className="h-3.5 w-3.5" />
                    Copiloto
                  </button>
                )}

                {archetypeName && onNavigate && (
                  <button
                    type="button"
                    onClick={() => onNavigate("profile")}
                    title="Ver tu perfil estético"
                    className="hidden border-l pl-3 text-xs font-medium transition-opacity hover:opacity-80 xl:inline-flex"
                    style={{
                      borderColor: "var(--color-border)",
                      color: "var(--color-text-muted)",
                    }}
                  >
                    {archetypeName}
                  </button>
                )}
              </div>
            </>
          )}

          <div
            className="inline-flex border p-0.5"
            role="group"
            aria-label="Marca white-label"
            style={{
              backgroundColor: "var(--color-surface)",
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
