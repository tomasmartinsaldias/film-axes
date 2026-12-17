import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiClientError, getFilmDetail } from "../api";
import { loadStoredTheme, saveStoredTheme } from "../storage";
import { AXES } from "../types";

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

  it("parses domain errors uniformly", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ error: "not_found", detail: "Película inexistente." }), {
            status: 404,
          }),
        ),
    );

    await expect(getFilmDetail("tt0000000")).rejects.toEqual(
      expect.objectContaining({
        name: "ApiClientError",
        status: 404,
        code: "not_found",
        message: "Película inexistente.",
      }),
    );
    expect(new ApiClientError(422, "invalid", "x")).toBeInstanceOf(Error);
  });

  it("persists the theme in localStorage", () => {
    expect(loadStoredTheme()).toBe("sala-sur");
    saveStoredTheme("cinedoc");
    expect(loadStoredTheme()).toBe("cinedoc");
  });
});
