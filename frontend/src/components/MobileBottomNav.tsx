"use client";

import {
  Compass,
  Film,
  Home,
  MessageSquare,
  Palette,
  Play,
  Shuffle,
  Upload,
  User,
} from "lucide-react";
import { useTheme } from "./ThemeProvider";

export type AppNavTab = "explore" | "feed" | "identity";

type MobileBottomNavProps =
  | {
      variant: "duel";
      onGoHome?: () => void;
      onOpenImport?: () => void;
    }
  | {
      variant: "app";
      activeTab: AppNavTab;
      onSelectTab: (tab: AppNavTab) => void;
      onOpenCopilot: () => void;
      onOpenSurprise: () => void;
    };

export function MobileBottomNav(props: MobileBottomNavProps) {
  const { theme, setThemeId } = useTheme();

  if (props.variant === "duel") {
    const nextTheme = theme.id === "sala-sur" ? "cinedoc" : "sala-sur";
    return (
      <nav
        aria-label="Navegación rápida"
        className="grid h-16 shrink-0 grid-cols-4 border-t"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
        }}
      >
        <button
          type="button"
          onClick={props.onGoHome}
          className="flex flex-col items-center justify-center gap-1 text-[11px] font-medium"
          style={{ color: "var(--color-text-muted)" }}
        >
          <Home className="h-4 w-4" />
          Inicio
        </button>

        <button
          type="button"
          aria-current="page"
          className="flex flex-col items-center justify-center gap-1 text-[11px] font-semibold"
          style={{ color: "var(--color-accent)" }}
        >
          <Compass className="h-4 w-4" />
          Descubrir
        </button>

        <button
          type="button"
          onClick={props.onOpenImport}
          className="flex flex-col items-center justify-center gap-1 text-[11px] font-medium"
          style={{ color: "var(--color-text-muted)" }}
        >
          <Upload className="h-4 w-4" />
          Importar
        </button>

        <button
          type="button"
          onClick={() => setThemeId(nextTheme)}
          className="flex flex-col items-center justify-center gap-1 text-[11px] font-medium"
          style={{ color: "var(--color-text-muted)" }}
        >
          <Palette className="h-4 w-4" />
          {theme.brand}
        </button>
      </nav>
    );
  }

  return (
    <nav
      aria-label="Navegación principal móvil"
      className="fixed right-0 bottom-0 left-0 z-50 grid h-16 grid-cols-5 border-t md:hidden"
      style={{
        backgroundColor: "var(--color-surface)",
        borderColor: "var(--color-border)",
      }}
    >
      <button
        type="button"
        onClick={() => props.onSelectTab("explore")}
        aria-current={props.activeTab === "explore" ? "page" : undefined}
        className="flex flex-col items-center justify-center gap-1 text-[11px] font-medium"
        style={{
          color: props.activeTab === "explore" ? "var(--color-accent)" : "var(--color-text-muted)",
        }}
      >
        <Film className="h-4 w-4" />
        Explorar
      </button>

      <button
        type="button"
        onClick={() => props.onSelectTab("feed")}
        aria-current={props.activeTab === "feed" ? "page" : undefined}
        className="flex flex-col items-center justify-center gap-1 text-[11px] font-medium"
        style={{
          color: props.activeTab === "feed" ? "var(--color-accent)" : "var(--color-text-muted)",
        }}
      >
        <Play className="h-4 w-4" />
        Descubrite
      </button>

      <button
        type="button"
        onClick={props.onOpenCopilot}
        className="flex flex-col items-center justify-center gap-1 text-[11px] font-medium"
        style={{ color: "var(--color-text-muted)" }}
      >
        <MessageSquare className="h-4 w-4" />
        Copiloto
      </button>

      <button
        type="button"
        onClick={props.onOpenSurprise}
        className="flex flex-col items-center justify-center gap-1 text-[11px] font-medium"
        style={{ color: "var(--color-text-muted)" }}
      >
        <Shuffle className="h-4 w-4" />
        Sorpresa
      </button>

      <button
        type="button"
        onClick={() => props.onSelectTab("identity")}
        aria-current={props.activeTab === "identity" ? "page" : undefined}
        className="flex flex-col items-center justify-center gap-1 text-[11px] font-medium"
        style={{
          color: props.activeTab === "identity" ? "var(--color-accent)" : "var(--color-text-muted)",
        }}
      >
        <User className="h-4 w-4" />
        Perfil
      </button>
    </nav>
  );
}
