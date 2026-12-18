import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { WhyThisFilm } from "@/components/WhyThisFilm";
import type { FilmCard } from "@/lib/types";

const film = { tconst: "tt0048021", title: "Rififi", year: 1955 } as FilmCard;

describe("¿Por qué esta?", () => {
  it("asks the agent only on tap and caches the answer", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ reply: "Por el **atraco**.", fallback: false, films: {} }), {
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const first = render(<WhyThisFilm film={film} why="Por heist." />);
    expect(fetchMock).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "¿Por qué esta?" }));
    expect(await screen.findByText("Por el atraco.")).toBeTruthy();
    first.unmount();
    render(<WhyThisFilm film={film} why="Por heist." />);
    fireEvent.click(screen.getByRole("button", { name: "¿Por qué esta?" }));
    expect(await screen.findByText("Por el atraco.")).toBeTruthy();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    vi.unstubAllGlobals();
  });
});
