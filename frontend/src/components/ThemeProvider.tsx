"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { loadStoredTheme, saveStoredTheme } from "@/lib/storage";
import { DEFAULT_THEME, THEMES, type ThemeId, type ThemeMeta } from "@/themes/registry";

interface ThemeContextValue {
  theme: ThemeMeta;
  setThemeId: (id: ThemeId) => void;
}

const ThemeContext = createContext<ThemeContextValue>({
  theme: THEMES[DEFAULT_THEME],
  setThemeId: () => undefined,
});

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [themeId, setThemeIdState] = useState<ThemeId>(DEFAULT_THEME);

  useEffect(() => {
    const stored = loadStoredTheme();
    setThemeIdState(stored);
    document.documentElement.dataset.theme = stored;
    document.documentElement.dataset.colorScheme = THEMES[stored].colorScheme;
  }, []);

  const setThemeId = (nextId: ThemeId) => {
    setThemeIdState(nextId);
    saveStoredTheme(nextId);
    document.documentElement.dataset.theme = nextId;
    document.documentElement.dataset.colorScheme = THEMES[nextId].colorScheme;
  };

  return (
    <ThemeContext.Provider value={{ theme: THEMES[themeId], setThemeId }}>
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  return useContext(ThemeContext);
}
