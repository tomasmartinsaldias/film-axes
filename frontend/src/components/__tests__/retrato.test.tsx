import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import history from "../../../../data/mocks/viewer_history_view.json";
import viewer from "../../../../data/mocks/viewer_context.json";
import { RetratoView } from "@/components/RetratoView";
import { loadHistoryView, loadViewerProfile, saveOnboardingResult } from "@/lib/storage";
import type { OnboardingConsolidateResponse, ViewerHistoryView } from "@/lib/types";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));

const base = { selected_categories: [], selected_anchors: [], topics: [] };
const imported: OnboardingConsolidateResponse = {
  ...base,
  source: "letterboxd",
  viewer,
  seen_tconsts: ["tt0023969"],
  history_view: history as unknown as ViewerHistoryView,
};

describe("retrato", () => {
  beforeEach(() => window.localStorage.clear());

  it("shows the empty state without a profile", () => {
    render(<RetratoView />);
    expect(screen.getByRole("link", { name: "Importar Letterboxd" })).toBeTruthy();
  });

  it("keeps the imported profile after a guided onboarding", () => {
    saveOnboardingResult(imported);
    saveOnboardingResult({ ...base, source: "guided" });
    expect(loadViewerProfile()?.viewer).toBeTruthy();
    expect(loadHistoryView()?.cut_date).toBe("2023-10-01");
    saveOnboardingResult(null);
    expect(loadViewerProfile()).toBeNull();
    expect(loadHistoryView()).toBeNull();
  });

  it("draws one section per measurement and confirms a tentative watchlist type", () => {
    const fact = {
      id: "E10.type.c1",
      kind: "watchlist",
      values: { tier: "probable", terms_toward: ["slow"], terms_away: [], label_mismatch: false },
      n: 40,
      films: [],
    };
    const evidence = { ...viewer.evidence, facts: [...viewer.evidence.facts, fact] };
    saveOnboardingResult({ ...imported, viewer: { ...viewer, evidence } });
    render(<RetratoView />);
    for (const name of [
      "Calibración", "Corte", "Extremos", "Deriva", "Qué te gusta", "Sorpresas",
      "Desviación del consenso", "Obsesiones", "Palabras", "Watchlist",
    ]) {
      expect(screen.getByRole("region", { name })).toBeTruthy();
    }
    fireEvent.click(screen.getByRole("button", { name: "Sí: Agregás más: slow" }));
    expect(loadViewerProfile()?.viewer?.corrections).toEqual(["Confirmo: agregás más películas del tipo slow que antes."]);
    expect(screen.getByText("Confirmado.")).toBeTruthy();
  });

  it("switches epochs and stores a rejection in the viewer", () => {
    saveOnboardingResult(imported);
    render(<RetratoView />);
    fireEvent.click(screen.getByRole("button", { name: "Antes" }));
    expect(screen.getByRole("region", { name: "Qué te gustaba" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "No: Andrei Tarkovsky" }));
    expect(loadViewerProfile()?.viewer?.rejected).toEqual(["E11.crew.nm0001789"]);
    expect(screen.queryByText("A confirmar")).toBeNull();
  });

  it("toggles calibration view mode and collapses pending confirmations", () => {
    const prevCal = {
      id: "E1.calibration.previous",
      kind: "calibration",
      values: { n_rated: 20, mean: 3.2, share_liked: 0.2, counts: { "3.0": 8, "4.0": 12 } },
      n: 20,
      films: [],
    };
    const curCal = {
      id: "E1.calibration.current",
      kind: "calibration",
      values: { n_rated: 30, mean: 3.8, share_liked: 0.4, counts: { "3.5": 10, "4.5": 20 } },
      n: 30,
      films: [],
    };
    const evidence = {
      ...viewer.evidence,
      facts: [...viewer.evidence.facts.filter((f) => f.id !== "E1.calibration.current"), prevCal, curCal],
    };
    saveOnboardingResult({ ...imported, viewer: { ...viewer, evidence } });
    render(<RetratoView />);
    expect(screen.getByRole("list", { name: "Comparación de distribución de notas" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Por etapa" }));
    expect(screen.getByRole("list", { name: "Distribución de notas: Antes" })).toBeTruthy();
    expect(screen.getByRole("list", { name: "Distribución de notas: Ahora" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Ocultar" }));
    expect(screen.queryByRole("button", { name: "No: Andrei Tarkovsky" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Revisar" }));
    expect(screen.getByRole("button", { name: "No: Andrei Tarkovsky" })).toBeTruthy();

    const details2021 = screen.getByText("2021").closest("details")!;
    details2021.open = true;
    fireEvent(details2021, new Event("toggle"));
    const [filmButton] = screen.getAllByRole("button", { name: /Ver ficha de/ });
    fireEvent.click(filmButton);
    expect(screen.getByRole("dialog")).toBeTruthy();
  });
});
