"use client";

import {
  Bookmark,
  Compass,
  Film,
  Filter,
  Loader2,
  MessageSquare,
  Search,
  Shuffle,
  User,
  UserCheck,
  X,
} from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { searchFilms } from "@/lib/api";
import type { FilmCard, FilmSearchResult } from "@/lib/types";
import { THEME_LIST } from "@/themes/registry";
import { useTheme } from "./ThemeProvider";

const NAVBAR_AI_EXAMPLES = [
  "Algo como Drive pero más contemplativo",
  "Un robo planeado con ritmo ágil, sin terror",
  "Menos de 100 minutos, drama lúcido",
  "Suspenso psicológico de los últimos diez años",
];

export type HeaderRoute =
  | "landing"
  | "onboarding"
  | "import"
  | "explore"
  | "descubrite"
  | "profile"
  | "copilot";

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
  copilotQuery?: string;
  copilotBusy?: boolean;
  copilotActive?: boolean;
  onCopilotQueryChange?: (value: string) => void;
  onCopilotSubmit?: (prompt: string) => void;
  onCopilotClear?: () => void;
  onSelectSearchFilm?: (film: FilmCard) => void;
  onFindSimilarFromSearch?: (film: FilmCard) => void;
  username?: string | null;
  onOpenAccount?: () => void;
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
  copilotQuery = "",
  copilotBusy = false,
  copilotActive = false,
  onCopilotQueryChange,
  onCopilotSubmit,
  onCopilotClear,
  onSelectSearchFilm,
  onFindSimilarFromSearch,
  username = null,
  onOpenAccount,
}: AppHeaderProps) {
  const { theme, setThemeId } = useTheme();
  const [copilotFocused, setCopilotFocused] = useState(false);
  const [searchResults, setSearchResults] = useState<FilmSearchResult[]>([]);
  const [searching, setSearching] = useState(false);
  const searchReqIdRef = useRef(0);

  useEffect(() => {
    const trimmed = copilotQuery.trim();
    if (!hasProfile || !onCopilotSubmit || trimmed.length < 2) {
      setSearchResults([]);
      setSearching(false);
      return;
    }
    const reqId = ++searchReqIdRef.current;
    setSearching(true);
    const timer = window.setTimeout(() => {
      searchFilms(trimmed, 5)
        .then((res) => {
          if (searchReqIdRef.current === reqId) {
            setSearchResults(Array.isArray(res) ? res : []);
          }
        })
        .catch(() => {
          if (searchReqIdRef.current === reqId) {
            setSearchResults([]);
          }
        })
        .finally(() => {
          if (searchReqIdRef.current === reqId) {
            setSearching(false);
          }
        });
    }, 180);
    return () => window.clearTimeout(timer);
  }, [copilotQuery, hasProfile, onCopilotSubmit]);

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
        <div className="flex shrink-0 items-center gap-4 lg:gap-6">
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
              className="hidden h-16 items-center gap-4 lg:gap-5 md:flex"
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

        {/* Slim Copilot AI bar integrated directly into top desktop navbar */}
        {hasProfile && onCopilotSubmit && (
          <div className="relative hidden max-w-lg flex-1 md:block">
            <form
              onSubmit={(event) => {
                event.preventDefault();
                if (!copilotQuery.trim() || copilotBusy) return;
                setCopilotFocused(false);
                onCopilotSubmit(copilotQuery);
              }}
              className="flex h-10 items-center gap-1.5 border px-3 transition-colors"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor:
                  copilotFocused || copilotActive
                    ? "var(--color-accent)"
                    : "color-mix(in srgb, var(--color-accent) 45%, var(--color-border))",
                borderRadius: "var(--radius-md)",
              }}
            >
              <Search
                className="h-3.5 w-3.5 shrink-0"
                style={{ color: "var(--color-accent)" }}
              />
              <input
                type="text"
                value={copilotQuery}
                onFocus={() => setCopilotFocused(true)}
                onBlur={() => window.setTimeout(() => setCopilotFocused(false), 140)}
                onChange={(e) => onCopilotQueryChange?.(e.target.value)}
                aria-label="Pedir al Copiloto"
                placeholder="Buscá película, actor o pedile al Copiloto..."
                className="min-w-0 flex-1 bg-transparent text-xs outline-none"
                style={{ color: "var(--color-text)" }}
              />
              {(copilotQuery || copilotActive) && onCopilotClear && (
                <button
                  type="button"
                  aria-label="Limpiar pedido del Copiloto"
                  onClick={onCopilotClear}
                  className="p-0.5 transition-opacity hover:opacity-80"
                  style={{ color: "var(--color-text-muted)" }}
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
              <button
                type="submit"
                disabled={copilotBusy || !copilotQuery.trim()}
                aria-label="Enviar pedido al Copiloto"
                title="Consultar al Copiloto"
                className="inline-flex h-7 shrink-0 items-center gap-1 px-2.5 text-[11px] font-semibold transition-opacity hover:opacity-90 disabled:opacity-40"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                {copilotBusy ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <MessageSquare className="h-3 w-3" />
                )}
                <span>Pedir</span>
              </button>
            </form>

            {copilotFocused && !copilotBusy && (
              <div
                className="absolute top-11 right-0 left-0 z-50 border p-2 shadow-lg backdrop-blur-md"
                style={{
                  backgroundColor: "var(--color-surface)",
                  borderColor: "var(--color-border)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                {copilotQuery.trim().length >= 2 ? (
                  <div className="space-y-2">
                    <div>
                      <p
                        className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-wide"
                        style={{ color: "var(--color-text-muted)" }}
                      >
                        Películas en el catálogo
                      </p>
                      {searching && searchResults.length === 0 ? (
                        <p className="px-2 py-1 text-xs" style={{ color: "var(--color-text-muted)" }}>
                          Buscando en el catálogo...
                        </p>
                      ) : searchResults.length > 0 ? (
                        <div className="space-y-1">
                          {searchResults.slice(0, 5).map((item) => (
                            <div
                              key={item.film.tconst}
                              className="flex items-center justify-between gap-2 px-1.5 py-1"
                              style={{
                                backgroundColor: "var(--color-surface-raised)",
                                borderRadius: "var(--radius-sm)",
                              }}
                            >
                              <button
                                type="button"
                                onMouseDown={(e) => {
                                  e.preventDefault();
                                  setCopilotFocused(false);
                                  onSelectSearchFilm?.(item.film);
                                }}
                                aria-label={`Abrir película buscada: ${item.film.title} (${item.film.year})`}
                                className="flex min-w-0 flex-1 items-center gap-2 text-left text-xs hover:opacity-85"
                                style={{ color: "var(--color-text)" }}
                              >
                                <Film className="h-3.5 w-3.5 shrink-0" style={{ color: "var(--color-accent)" }} />
                                <span className="min-w-0 flex-1 truncate font-medium">
                                  {item.film.title}{" "}
                                  <span className="tabular-nums" style={{ color: "var(--color-text-muted)" }}>
                                    ({item.film.year})
                                  </span>
                                  {item.matched_alias && (
                                    <span
                                      className="ml-1.5 text-[11px]"
                                      style={{ color: "var(--color-text-muted)" }}
                                    >
                                      {item.matched_alias === "Por similitud" ||
                                      item.matched_alias.startsWith("Con ")
                                        ? `· ${item.matched_alias}`
                                        : `· «${item.matched_alias}»`}
                                    </span>
                                  )}
                                </span>
                              </button>
                              {onFindSimilarFromSearch && (
                                <button
                                  type="button"
                                  onMouseDown={(e) => {
                                    e.preventDefault();
                                    setCopilotFocused(false);
                                    onFindSimilarFromSearch(item.film);
                                  }}
                                  aria-label={`Ver similares a ${item.film.title}`}
                                  className="shrink-0 border px-2 py-0.5 text-[11px] font-medium hover:opacity-85"
                                  style={{
                                    backgroundColor: "var(--color-background)",
                                    borderColor: "var(--color-border)",
                                    color: "var(--color-accent)",
                                    borderRadius: "var(--radius-sm)",
                                  }}
                                >
                                  Similares
                                </button>
                              )}
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="px-2 py-1 text-xs" style={{ color: "var(--color-text-muted)" }}>
                          Sin coincidencias exactas de título.
                        </p>
                      )}
                    </div>

                    <button
                      type="button"
                      onMouseDown={(e) => {
                        e.preventDefault();
                        setCopilotFocused(false);
                        onCopilotSubmit(copilotQuery);
                      }}
                      className="flex w-full items-center gap-2 border-t px-2 pt-2 pb-1 text-left text-xs font-medium hover:opacity-85"
                      style={{
                        borderColor: "var(--color-border)",
                        color: "var(--color-accent)",
                      }}
                    >
                      <MessageSquare className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate">Pedirle al Copiloto: «{copilotQuery.trim()}»</span>
                    </button>
                  </div>
                ) : (
                  <>
                    <p
                      className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-wide"
                      style={{ color: "var(--color-text-muted)" }}
                    >
                      Probar con el Copiloto
                    </p>
                    <div className="space-y-1">
                      {NAVBAR_AI_EXAMPLES.map((example) => (
                        <button
                          key={example}
                          type="button"
                          onMouseDown={(e) => {
                            e.preventDefault();
                            onCopilotQueryChange?.(example);
                            setCopilotFocused(false);
                            onCopilotSubmit(example);
                          }}
                          className="block w-full px-2 py-1.5 text-left text-xs transition-colors hover:opacity-85"
                          style={{
                            backgroundColor: "var(--color-surface-raised)",
                            color: "var(--color-text)",
                            borderRadius: "var(--radius-sm)",
                          }}
                        >
                          {example}
                        </button>
                      ))}
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        )}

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
                    aria-label="Abrir Copiloto"
                    title="Abrir Copiloto"
                    className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90"
                    style={{
                      backgroundColor: copilotActive ? "var(--color-accent)" : "var(--color-surface-raised)",
                      borderColor: "var(--color-accent)",
                      color: copilotActive ? "var(--color-accent-contrast)" : "var(--color-text)",
                      borderRadius: "var(--radius-md)",
                    }}
                  >
                    <MessageSquare
                      className="h-3.5 w-3.5"
                      style={{ color: copilotActive ? "var(--color-accent-contrast)" : "var(--color-accent)" }}
                    />
                    <span>Copiloto</span>
                  </button>
                )}

                {archetypeName && onNavigate && (
                  <button
                    type="button"
                    onClick={() => onNavigate("profile")}
                    title="Ver tu perfil estético"
                    className="hidden border-l pl-3 text-xs font-medium transition-opacity hover:opacity-80 2xl:inline-flex"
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

          {onOpenAccount && (
            <button
              type="button"
              onClick={onOpenAccount}
              aria-label={username ? `Cuenta de ${username}` : "Abrir cuenta o iniciar sesión"}
              title={username ? `Sesión iniciada como @${username}` : "Guardar tu perfil con una cuenta"}
              className="inline-flex items-center gap-1.5 border px-2.5 py-1.5 text-xs font-medium transition-colors hover:opacity-90"
              style={{
                backgroundColor: username ? "var(--color-surface-raised)" : "transparent",
                borderColor: username ? "var(--color-accent)" : "var(--color-border)",
                color: "var(--color-text)",
                borderRadius: "var(--radius-md)",
              }}
            >
              {username ? (
                <UserCheck className="h-3.5 w-3.5" style={{ color: "var(--color-accent)" }} />
              ) : (
                <User className="h-3.5 w-3.5" style={{ color: "var(--color-text-muted)" }} />
              )}
              <span className="max-w-[96px] truncate">{username ? `@${username}` : "Cuenta"}</span>
            </button>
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
