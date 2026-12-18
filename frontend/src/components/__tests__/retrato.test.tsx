import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import history from "../../../../data/mocks/viewer_history_view.json";
import viewer from "../../../../data/mocks/viewer_context.json";
import { RetratoView } from "@/components/RetratoView";
import { loadHistoryView, loadViewerProfile, saveOnboardingResult } from "@/lib/storage";
import type { OnboardingConsolidateResponse, ViewerHistoryView } from "@/lib/types";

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

  it("switches epochs and stores a rejection in the viewer", () => {
    saveOnboardingResult(imported);
    render(<RetratoView />);
    fireEvent.click(screen.getByRole("button", { name: "Antes" }));
    expect(screen.getByText("Qué te gustaba")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "No: Andrei Tarkovsky" }));
    expect(loadViewerProfile()?.viewer?.rejected).toEqual(["E11.crew.nm0001789"]);
    expect(screen.queryByText("A confirmar")).toBeNull();
  });
});
