export type ThemeId = "sala-sur" | "cinedoc";

export interface ThemeMeta {
  id: ThemeId;
  brand: string;
  tagline: string;
  colorScheme: "dark" | "light";
}

export const DEFAULT_THEME: ThemeId = "sala-sur";

export const THEMES: Record<ThemeId, ThemeMeta> = {
  "sala-sur": {
    id: "sala-sur",
    brand: "Sala Sur",
    tagline: "Cinemateca & Streaming",
    colorScheme: "dark",
  },
  cinedoc: {
    id: "cinedoc",
    brand: "Cinedoc",
    tagline: "Catálogo de Autor",
    colorScheme: "light",
  },
};

export const THEME_LIST: ThemeMeta[] = Object.values(THEMES);
