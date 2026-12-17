import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import HomePage from "@/app/page";
import * as api from "@/lib/api";
import { loadAuthSession, saveFeedbackHistory, saveProfileView, saveWishlistFilms } from "@/lib/storage";
import type { AxisMeta, FilmCard, Lanes, ProfileView } from "@/lib/types";
import { IdentityCard } from "../IdentityCard";

const AXES_META: AxisMeta[] = [
  { key: "artifice", neg_label: "Naturalismo", pos_label: "Artificio" },
  { key: "myth", neg_label: "Materialismo", pos_label: "Mito" },
  { key: "traction", neg_label: "Deriva", pos_label: "Tracción" },
  { key: "opacity", neg_label: "Claridad", pos_label: "Opacidad" },
  { key: "catharsis", neg_label: "Lucidez", pos_label: "Catarsis" },
  { key: "ludic", neg_label: "Solemnidad", pos_label: "Lúdico" },
  { key: "epic", neg_label: "Íntima", pos_label: "Épica" },
];

const SAMPLE_FILM: FilmCard = {
  tconst: "tt0060959",
  title: "Daisies",
  year: 1966,
  runtime_minutes: 74,
  genres: ["Comedy", "Drama"],
  director_names: ["Věra Chytilová"],
  poster_url: null,
  average_rating: 7.3,
  num_votes: 28000,
  m: [0.8, 0.2, -0.5, 0.6, 0.1, 0.7, -0.4],
};

const SAMPLE_PROFILE: ProfileView = {
  user: {
    u: [0.5, 0.1, -0.3, 0.4, 0.0, 0.2, -0.2],
    source: "coldstart",
    anchors_pool: ["tt0060959"],
    seen: ["tt0060959"],
    watchlist: [],
    ratings: { tt0060959: 5.0 },
  },
  archetype: {
    id: "a1",
    name: "Arquetipo Test",
    description: "Descripción test",
    membership: { a1: 1.0 },
  },
  critics: [],
};

const EMPTY_LANES: Lanes = {
  optimal: [
    {
      film: SAMPLE_FILM,
      score: 0.9,
      explanation: {
        contributions: { artifice: 60, opacity: 40 },
        anchors: [],
        consensus_deviation: false,
        contrasts: [],
        release: null,
      },
    },
  ],
  off_radar: [],
  stretch: [],
  watchlist: [],
  new_releases: [],
};

describe("Optional user accounts & sync", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("allows guest mode, validates password checklist, registers carrying full state, logs out, and logs back in", async () => {
    saveProfileView(SAMPLE_PROFILE);
    saveWishlistFilms([SAMPLE_FILM]);
    saveFeedbackHistory([
      {
        tconst: SAMPLE_FILM.tconst,
        title: SAMPLE_FILM.title,
        year: SAMPLE_FILM.year,
        m: SAMPLE_FILM.m,
        status: "like",
      },
    ]);
    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["MUBI"] });
    vi.spyOn(api, "getRecommendations").mockResolvedValue(EMPTY_LANES);
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...SAMPLE_FILM,
      overview: "Sinopsis",
      providers: [],
      similar_films: [],
    });

    const registerSpy = vi.spyOn(api, "authRegister").mockResolvedValue({
      token: "tok-123",
      username: "ian_cine",
      state: { profile: SAMPLE_PROFILE },
      updated_at: "2026-12-17T00:00:00+00:00",
    });
    const loginSpy = vi.spyOn(api, "authLogin").mockResolvedValue({
      token: "tok-456",
      username: "ian_cine",
      state: { profile: SAMPLE_PROFILE },
      updated_at: "2026-12-17T00:05:00+00:00",
    });

    render(<HomePage />);

    // 1. Opens AccountModal from header button "Cuenta"
    const accountBtn = await screen.findByRole("button", { name: /abrir cuenta o iniciar sesión/i });
    fireEvent.click(accountBtn);
    expect(screen.getByRole("dialog", { name: /tu cuenta/i })).toBeInTheDocument();

    // 2. Switches to "Crear cuenta", checks live password checklist, and submits full state
    fireEvent.click(screen.getByRole("tab", { name: /crear cuenta/i }));
    expect(screen.getByRole("list", { name: /requisitos de contraseña/i })).toBeInTheDocument();
    const submitBtn = screen.getByRole("button", { name: /crear y guardar/i });
    expect(submitBtn).toBeDisabled();

    fireEvent.change(screen.getByLabelText(/^usuario$/i), { target: { value: "ian_cine" } });
    fireEvent.change(screen.getByLabelText(/^contraseña$/i), { target: { value: "secret" } });
    expect(submitBtn).toBeDisabled();

    fireEvent.change(screen.getByLabelText(/^contraseña$/i), { target: { value: "Secret12" } });
    expect(submitBtn).not.toBeDisabled();
    fireEvent.click(submitBtn);

    await waitFor(() => expect(registerSpy).toHaveBeenCalledTimes(1));
    expect(registerSpy.mock.calls[0]?.[0]).toBe("ian_cine");
    const sentState = registerSpy.mock.calls[0]?.[2];
    expect(sentState?.profile?.user.u).toEqual(SAMPLE_PROFILE.user.u);
    expect(sentState?.wishlistTconsts).toEqual([SAMPLE_FILM.tconst]);
    expect(sentState?.likedTconsts).toEqual([SAMPLE_FILM.tconst]);
    expect(sentState?.seenTconsts).toEqual([SAMPLE_FILM.tconst]);
    expect(sentState?.metrics?.likedCount).toBe(1);
    expect(sentState?.metrics?.wishlistCount).toBe(1);
    expect(loadAuthSession()).toEqual({ token: "tok-123", username: "ian_cine" });

    // 3. Header shows @ian_cine; open modal and logout
    const loggedBtn = await screen.findByRole("button", { name: /cuenta de ian_cine/i });
    fireEvent.click(loggedBtn);
    fireEvent.click(screen.getByRole("button", { name: /cerrar sesión/i }));

    await waitFor(() =>
      expect(screen.getByRole("button", { name: /abrir cuenta o iniciar sesión/i })).toBeInTheDocument(),
    );
    expect(loadAuthSession()).toBeNull();

    // 4. Log back in -> calls authLogin and stores new token
    fireEvent.click(screen.getByRole("button", { name: /abrir cuenta o iniciar sesión/i }));
    fireEvent.change(screen.getByLabelText(/^usuario$/i), { target: { value: "ian_cine" } });
    fireEvent.change(screen.getByLabelText(/^contraseña$/i), { target: { value: "Secret12" } });
    fireEvent.click(screen.getByRole("button", { name: /^entrar$/i }));

    await waitFor(() => expect(loginSpy).toHaveBeenCalledWith("ian_cine", "Secret12"));
    expect(loadAuthSession()).toEqual({ token: "tok-456", username: "ian_cine" });
  });

  it("renders profile metrics, Para ver luego wishlist, and feedback filters in IdentityCard", () => {
    const onOpenFilm = vi.fn();
    const onRemoveWishlist = vi.fn();
    const onFeedbackFilm = vi.fn();
    const wishFilm: FilmCard = { ...SAMPLE_FILM, tconst: "tt1305806", title: "El secreto de sus ojos", year: 2009 };
    const dislikedFilm: FilmCard = { ...SAMPLE_FILM, tconst: "tt0000002", title: "Descartada", year: 2020 };

    render(
      <IdentityCard
        profile={SAMPLE_PROFILE}
        axesMeta={AXES_META}
        onRestart={vi.fn()}
        metrics={{
          likedCount: 3,
          dislikedCount: 1,
          seenCount: 5,
          wishlistCount: 1,
          duelsAnswered: 7,
          descubriteReviewed: 2,
          copilotQueries: 4,
          surprisesOpened: 1,
          filmDetailsOpened: 6,
          lastActiveAt: "2026-12-17T00:00:00.000Z",
        }}
        wishlistFilms={[wishFilm]}
        onOpenFilm={onOpenFilm}
        onRemoveWishlist={onRemoveWishlist}
        feedbackHistory={[
          { tconst: SAMPLE_FILM.tconst, title: SAMPLE_FILM.title, year: SAMPLE_FILM.year, m: SAMPLE_FILM.m, status: "like" },
          { tconst: dislikedFilm.tconst, title: dislikedFilm.title, year: dislikedFilm.year, m: dislikedFilm.m, status: "dislike" },
        ]}
        onFeedbackFilm={onFeedbackFilm}
      />,
    );

    expect(screen.getByText(/tu actividad y métricas/i)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /para ver luego/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^el secreto de sus ojos/i }));
    expect(onOpenFilm).toHaveBeenCalledWith(wishFilm);

    fireEvent.click(screen.getByRole("button", { name: /quitar el secreto de sus ojos de para ver luego/i }));
    expect(onRemoveWishlist).toHaveBeenCalledWith("tt1305806");

    // Filter feedback list to "No me interesa"
    const filterGroup = screen.getByRole("group", { name: /filtrar historial/i });
    const dislikeFilter = Array.from(filterGroup.querySelectorAll("button")).find((b) =>
      /no me interesa/i.test(b.textContent ?? ""),
    )!;
    fireEvent.click(dislikeFilter);
    expect(screen.getByText("Descartada")).toBeInTheDocument();
    expect(screen.queryByText("Daisies")).not.toBeInTheDocument();
  });
});
