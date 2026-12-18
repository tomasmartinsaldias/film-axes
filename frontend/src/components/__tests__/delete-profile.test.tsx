import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import history from "../../../../data/mocks/viewer_history_view.json";
import viewer from "../../../../data/mocks/viewer_context.json";
import { DeleteProfile } from "@/components/DeleteProfile";
import { uploadLetterboxdOnboarding } from "@/lib/api";
import {
  getCopilotStoreState,
  resetCopilotStoreForTests,
  runLetterboxdOnboardingInCopilot,
} from "@/lib/copilotStore";
import {
  loadHistoryView,
  loadOnboardingResult,
  loadViewerProfile,
  saveCopilotMemorySession,
  saveOnboardingResult,
  saveUserLibrary,
} from "@/lib/storage";
import type { OnboardingConsolidateResponse, UserLibraryState, ViewerHistoryView } from "@/lib/types";

const push = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ push }) }));
vi.mock("@/lib/api", async (original) => ({
  ...(await original<typeof import("@/lib/api")>()),
  uploadLetterboxdOnboarding: vi.fn(),
}));

const imported: OnboardingConsolidateResponse = {
  selected_categories: [],
  selected_anchors: [],
  topics: [],
  source: "letterboxd",
  viewer,
  seen_tconsts: ["tt0023969"],
  history_view: history as unknown as ViewerHistoryView,
};
const library = { saved: [{ tconst: "tt1" }], watched: {} } as unknown as UserLibraryState;

describe("delete profile", () => {
  beforeEach(() => {
    window.localStorage.clear();
    window.sessionStorage.clear();
    resetCopilotStoreForTests();
  });

  it("deletes the import after confirming and keeps what the user saved", () => {
    saveOnboardingResult(imported);
    saveUserLibrary(library);
    saveCopilotMemorySession({ bootId: null, items: [{ id: "x", text: "del anterior" }] });
    render(<DeleteProfile />);
    fireEvent.click(screen.getByRole("button", { name: "Borrar mi perfil" }));
    expect(loadViewerProfile()).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Sí, borrar" }));
    expect(loadViewerProfile()).toBeNull();
    expect(loadHistoryView()).toBeNull();
    expect(Object.keys(window.localStorage)).toEqual(["film-axes:user-library"]);
    expect(window.sessionStorage.length).toBe(0);
    expect(push).toHaveBeenCalledWith("/onboarding");
  });

  it("deletes a guided profile so the onboarding starts over", () => {
    saveOnboardingResult({ selected_categories: ["Drama"], selected_anchors: [], topics: [], source: "guided" });
    saveUserLibrary(library);
    render(<DeleteProfile />);
    fireEvent.click(screen.getByRole("button", { name: "Borrar mi perfil" }));
    fireEvent.click(screen.getByRole("button", { name: "Sí, borrar" }));
    expect(loadOnboardingResult()).toBeNull();
    expect(getCopilotStoreState().memory).toEqual([]);
    expect(Object.keys(window.localStorage)).toEqual(["film-axes:user-library"]);
  });

  it("importing another export leaves no trace of the previous one", async () => {
    vi.mocked(uploadLetterboxdOnboarding)
      .mockResolvedValueOnce(imported)
      .mockResolvedValueOnce({ ...imported, seen_tconsts: ["tt2"], history_view: undefined });
    await runLetterboxdOnboardingInCopilot(new File([""], "a.zip"));
    saveCopilotMemorySession({ bootId: null, items: [{ id: "x", text: "del anterior" }] });
    resetCopilotStoreForTests();
    const { hydrateCopilotStore } = await import("@/lib/copilotStore");
    hydrateCopilotStore();
    await runLetterboxdOnboardingInCopilot(new File([""], "b.zip"));
    expect(loadViewerProfile()?.seenTconsts).toEqual(["tt2"]);
    expect(loadHistoryView()).toBeNull();
    expect(getCopilotStoreState().memory.some((item) => item.id === "x")).toBe(false);
    expect(JSON.stringify(getCopilotStoreState().messages)).not.toContain("a.zip");
  });
});
