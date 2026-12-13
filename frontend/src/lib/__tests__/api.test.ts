import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiClientError, getAxesMeta, getSurprise } from "../api";
import {
  loadColdStartSession,
  loadProfileView,
  loadStoredTheme,
  saveColdStartSession,
  saveProfileView,
  saveStoredTheme,
} from "../storage";
import { AXES, type ProfileView } from "../types";

describe("contracts & api client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("keeps the exact 7 AXES order from contracts.md", () => {
    expect(AXES).toEqual([
      "artifice",
      "myth",
      "traction",
      "opacity",
      "catharsis",
      "ludic",
      "epic",
    ]);
  });

  it("parses JSON responses and domain errors uniformly", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify([
            { key: "artifice", pos_label: "Artificio Estético", neg_label: "Naturalismo Observacional" },
          ]),
          { status: 200 },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ error: "no_candidates", detail: "Sin candidatas para esos filtros." }),
          { status: 404 },
        ),
      );

    vi.stubGlobal("fetch", fetchMock);

    const axes = await getAxesMeta();
    expect(axes).toHaveLength(1);
    expect(axes[0].key).toBe("artifice");

    await expect(
      getSurprise({
        u: [0, 0, 0, 0, 0, 0, 0],
        source: "coldstart",
        anchors_pool: [],
        seen: [],
        watchlist: [],
      }),
    ).rejects.toEqual(
      expect.objectContaining({
        name: "ApiClientError",
        status: 404,
        code: "no_candidates",
        message: "Sin candidatas para esos filtros.",
      }),
    );
    expect(new ApiClientError(422, "invalid_zip", "No es zip")).toBeInstanceOf(Error);
  });

  it("persists theme, cold start session, and profile in localStorage", () => {
    expect(loadStoredTheme()).toBe("sala-sur");
    saveStoredTheme("cinedoc");
    expect(loadStoredTheme()).toBe("cinedoc");

    const sampleProfile: ProfileView = {
      user: {
        u: [0.2, -0.1, 0.3, 0, 0.4, -0.5, 0.1],
        source: "coldstart",
        anchors_pool: ["tt0060959"],
        seen: [],
        watchlist: [],
      },
      archetype: {
        id: "a1",
        name: "Formalista de Laberintos",
        description: "Test",
        membership: { a1: 1 },
      },
      critics: [],
    };
    saveProfileView(sampleProfile);
    expect(loadProfileView()?.archetype.id).toBe("a1");

    saveColdStartSession({
      state: {
        mu: [0, 0, 0, 0, 0, 0, 0],
        sigma: Array.from({ length: 7 }, () => Array(7).fill(0)),
        asked: ["cs_001"],
        skipped: [],
        liked: [],
        seen: [],
      },
      duel: null,
    });
    expect(loadColdStartSession()?.state.asked).toEqual(["cs_001"]);
  });
});
