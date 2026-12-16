import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "@/lib/api";
import {
  applyFilmFeedback,
  calibrateBayesForDescubrite,
  capAxisStep,
  type FeedbackEntry,
} from "@/lib/feedback";
import { buildReasonBadges } from "@/lib/reasonBadges";
import type {
  AxisMeta,
  BayesState,
  DuelPair,
  FilmCard,
  Lanes,
  ProfileView,
  RecommendationCard as RecommendationCardData,
  UserVector,
} from "@/lib/types";
import { loadProfileView, saveProfileView } from "@/lib/storage";
import { BinaryDuelCard } from "../BinaryDuelCard";
import { AppShell } from "../AppShell";
import { FilmDetailModal } from "../FilmDetailModal";
import { IdentityCard } from "../IdentityCard";
import { LandingView } from "../LandingView";
import { RecommendationCard } from "../RecommendationCard";
import { StreamingHero } from "../StreamingHero";
import { SurpriseModal } from "../SurpriseModal";
import { TrailerFeed } from "../TrailerFeed";

const AXES_META: AxisMeta[] = [
  { key: "artifice", neg_label: "Naturalismo", pos_label: "Artificio" },
  { key: "myth", neg_label: "Materialismo", pos_label: "Mito" },
  { key: "traction", neg_label: "Deriva", pos_label: "Tracción" },
  { key: "opacity", neg_label: "Claridad", pos_label: "Opacidad" },
  { key: "catharsis", neg_label: "Lucidez", pos_label: "Catarsis" },
  { key: "ludic", neg_label: "Solemnidad", pos_label: "Lúdico" },
  { key: "epic", neg_label: "Íntima", pos_label: "Épica" },
];

const makeFilm = (tconst: string, title: string, votes = 35_000): FilmCard => ({
  tconst,
  title,
  year: 2019,
  runtime_minutes: 108,
  genres: ["Drama", "Mystery"],
  director_names: ["Céline Sciamma"],
  poster_url: "https://image.tmdb.org/t/p/w500/sample.jpg",
  average_rating: 8.1,
  num_votes: votes,
  m: [0.55, 0.2, -0.35, 0.65, 0.4, -0.2, -0.5],
});

const makeRec = (tconst: string, title: string, votes = 35_000): RecommendationCardData => ({
  film: makeFilm(tconst, title, votes),
  score: 0.85,
  explanation: {
    contributions: {
      artifice: 48,
      opacity: 36,
      myth: 16,
      traction: 0,
      catharsis: 0,
      ludic: 0,
      epic: 0,
    },
    anchors: [makeFilm("tt0060959", "Daisies", 150_000)],
    consensus_deviation: false,
    contrasts: [],
    release: null,
  },
});

describe("Streaming UI, trailers, where-to-watch & mobile Tinder swipe", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("builds short marketable reason badges including discovery and known-zone cues", () => {
    const lesserKnown = makeRec("tt1000001", "Película Íntima", 22_000);
    const badgesOffRadar = buildReasonBadges(lesserKnown, "off_radar").map((b) => b.label);
    expect(badgesOffRadar).toContain("Porque te gustó Daisies");
    expect(badgesOffRadar).toContain("Gustos similares");
    expect(badgesOffRadar).toContain("Quizás no la conozcas");

    const popularOptimal = makeRec("tt1000002", "Clásico Popular", 250_000);
    const badgesOpt = buildReasonBadges(popularOptimal, "optimal").map((b) => b.label);
    expect(badgesOpt).toContain("Conocida en tu zona");
  });

  it("renders StreamingHero in fixed order with real poster, overview, clickable providers, and compact actions", async () => {
    const card = makeRec("tt8613070", "Portrait of a Lady on Fire", 25_000);
    const onOpenDetail = vi.fn();
    const onLikeFilm = vi.fn();
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...card.film,
      overview: "Bretaña, 1770: una pintora retrata en secreto a una joven comprometida.",
      backdrop_url: "https://image.tmdb.org/t/p/w1280/backdrop.jpg",
      trailer_key: "R-fQPTwma9o",
      trailer_search_url: "https://www.youtube.com/results?search_query=portrait",
      watch_link: null,
      providers: [
        { name: "MUBI", url: "https://mubi.com/es/search/films?query=Portrait" },
        { name: "Amazon Prime Video", url: "https://www.primevideo.com/search/ref=atv_nb_sr?phrase=Portrait" },
      ],
    });

    render(
      <StreamingHero
        card={card}
        axesMeta={AXES_META}
        onOpenDetail={onOpenDetail}
        onLikeFilm={onLikeFilm}
      />,
    );

    expect(await screen.findByText(/bretaña, 1770/i)).toBeInTheDocument();
    const mubiLink = screen.getByRole("link", { name: /mubi/i });
    expect(mubiLink).toHaveAttribute("href", "https://mubi.com/es/search/films?query=Portrait");
    expect(screen.getByText("Quizás no la conozcas")).toBeInTheDocument();
    expect(screen.getByText("Porque te gustó Daisies")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^ver ficha$/i }));
    expect(onOpenDetail).toHaveBeenCalledWith(card);

    fireEvent.click(screen.getByRole("button", { name: /me gustó portrait of a lady on fire/i }));
    expect(onLikeFilm).toHaveBeenCalledWith(card.film);
  });

  it("renders TrailerFeed with YouTube trailer, fallback, and Tinder swipe like/dislike", async () => {
    const first = makeRec("tt8613070", "Portrait of a Lady on Fire", 28_000);
    const second = makeRec("tt0110000", "La Ciénaga", 18_000);
    const lanes: Lanes = {
      optimal: [first],
      off_radar: [second],
      stretch: [],
      watchlist: [],
      new_releases: [],
    };
    const onLike = vi.fn();
    const onDismiss = vi.fn();
    const onMarkSeen = vi.fn();

    vi.spyOn(api, "getFilmDetail")
      .mockResolvedValueOnce({
        ...first.film,
        overview: "Historia de un retrato en la costa francesa.",
        trailer_key: "R-fQPTwma9o",
        trailer_search_url: "https://www.youtube.com/results?search_query=portrait",
        providers: [{ name: "Netflix", url: "https://www.netflix.com/search?q=Portrait" }],
      })
      .mockResolvedValueOnce({
        ...second.film,
        overview: "Verano en Salta.",
        trailer_key: null,
        trailer_search_url: "https://www.youtube.com/results?search_query=la+cienaga",
        providers: [],
      });

    render(
      <TrailerFeed
        lanes={lanes}
        axesMeta={AXES_META}
        onLikeFilm={onLike}
        onDismissFilm={onDismiss}
        onMarkSeen={onMarkSeen}
        onOpenDetail={vi.fn()}
      />,
    );

    const iframe = await screen.findByTitle("Tráiler de Portrait of a Lady on Fire");
    expect(iframe.getAttribute("src")).toContain("R-fQPTwma9o");
    expect(screen.getByRole("link", { name: /netflix/i })).toHaveAttribute(
      "href",
      "https://www.netflix.com/search?q=Portrait",
    );

    // Tinder swipe right = Me gusta
    const stage = screen.getByTestId("trailer-feed-stage");
    fireEvent.touchStart(stage, { touches: [{ clientX: 50, clientY: 200 }] });
    fireEvent.touchEnd(stage, { changedTouches: [{ clientX: 160, clientY: 205 }] });
    expect(onLike).toHaveBeenCalledWith("tt8613070");

    // Second card falls back cleanly to YouTube search + JustWatch link
    expect(await screen.findByRole("link", { name: /ver tráiler en youtube/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /justwatch/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /no me interesa/i }));
    expect(onDismiss).toHaveBeenCalledWith("tt0110000");
  });

  it("renders FilmDetailModal trailer only on demand and opens clickable anchor films with back navigation", async () => {
    const card = makeRec("tt8613070", "Portrait of a Lady on Fire");
    const detailSpy = vi
      .spyOn(api, "getFilmDetail")
      .mockResolvedValueOnce({
        ...card.film,
        overview: "Descripción verificada.",
        trailer_key: "R-fQPTwma9o",
        providers: [{ name: "Apple TV", url: "https://tv.apple.com/search?term=Portrait" }],
      })
      .mockResolvedValueOnce({
        ...card.explanation.anchors[0],
        overview: "Sátira checoslovaca de 1966.",
        trailer_key: "xyz987",
        providers: [],
      })
      .mockResolvedValueOnce({
        ...card.film,
        overview: "Descripción verificada.",
        trailer_key: "R-fQPTwma9o",
        providers: [{ name: "Apple TV", url: "https://tv.apple.com/search?term=Portrait" }],
      });

    render(
      <FilmDetailModal
        card={card}
        userVector={[0.5, 0, 0, 0.5, 0, 0, 0]}
        axesMeta={AXES_META}
        onClose={vi.fn()}
        onMarkSeen={vi.fn()}
      />,
    );

    expect(await screen.findByText("Descripción verificada.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /apple tv/i })).toHaveAttribute(
      "href",
      "https://tv.apple.com/search?term=Portrait",
    );
    // Trailer is NOT rendered until the user clicks "Ver tráiler"
    expect(screen.queryByTitle("Tráiler de Portrait of a Lady on Fire")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^ver tráiler$/i }));
    expect(screen.getByTitle("Tráiler de Portrait of a Lady on Fire")).toBeInTheDocument();

    // Clicking an anchor film opens it cleanly and provides Back navigation
    fireEvent.click(screen.getByRole("button", { name: /abrir ficha de daisies/i }));
    expect(await screen.findByText("Sátira checoslovaca de 1966.")).toBeInTheDocument();
    expect(detailSpy).toHaveBeenCalledWith("tt0060959");
    expect(screen.queryByTitle("Tráiler de Daisies")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /volver a «portrait of a lady on fire»/i }));
    expect(await screen.findByText("Descripción verificada.")).toBeInTheDocument();
  });

  it("locks desktop BinaryDuelCard height to viewport with zero scroll", () => {
    const onAnswer = vi.fn();
    const duel: DuelPair = {
      pair_id: "cs_001",
      target_axis: "artifice",
      a: makeFilm("tt0060959", "Daisies"),
      b: makeFilm("tt0073486", "Cuckoo's Nest"),
      step: 1,
      total: 10,
    };

    render(<BinaryDuelCard duel={duel} axesMeta={AXES_META} onAnswer={onAnswer} />);
    const stage = screen.getByTestId("duel-stage");
    expect(stage.className).toContain("overflow-hidden");
    expect(stage.className).toContain("max-h-[calc(100dvh-6.25rem)]");
    expect(screen.getByText("Daisies")).toBeInTheDocument();
    expect(screen.getByText("Cuckoo's Nest")).toBeInTheDocument();
  });
});

describe("Mobile Tinder BinaryDuelCard", () => {
  const originalMatchMedia = window.matchMedia;

  const mockMobileViewport = () => {
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: query.includes("max-width: 767px"),
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })) as unknown as typeof window.matchMedia;
  };

  afterEach(() => {
    window.matchMedia = originalMatchMedia;
    vi.restoreAllMocks();
  });

  it("shows single full-screen film without duel header or Las dos / Ninguna buttons", () => {
    mockMobileViewport();
    const duel: DuelPair = {
      pair_id: "cs_001",
      target_axis: "artifice",
      a: makeFilm("tt0060959", "Daisies", 35_000),
      b: makeFilm("tt0073486", "Cuckoo's Nest", 900_000),
      step: 1,
      total: 10,
    };

    render(
      <BinaryDuelCard
        duel={duel}
        axesMeta={AXES_META}
        onAnswer={vi.fn()}
        onGoHome={vi.fn()}
        onOpenImport={vi.fn()}
      />,
    );

    const screenEl = screen.getByTestId("mobile-duel-screen");
    expect(screenEl.className).toContain("max-h-[100dvh]");
    expect(screen.getByText("Daisies")).toBeInTheDocument();
    expect(screen.queryByText("Cuckoo's Nest")).not.toBeInTheDocument();
    expect(screen.queryByText(/duelo 1 de 10/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/las dos/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/ninguna/i)).not.toBeInTheDocument();
    expect(screen.getByText(/explora tu gusto: artificio/i)).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: /navegación rápida/i })).toBeInTheDocument();
  });

  it("lets mobile user mark Ya la vi without skipping, then maps 2 Tinder votes cleanly", () => {
    mockMobileViewport();
    const onAnswer = vi.fn();
    const duel: DuelPair = {
      pair_id: "cs_001",
      target_axis: "artifice",
      a: makeFilm("tt0060959", "Daisies"),
      b: makeFilm("tt0073486", "Cuckoo's Nest"),
      step: 1,
      total: 10,
    };

    const { rerender } = render(
      <BinaryDuelCard duel={duel} axesMeta={AXES_META} onAnswer={onAnswer} />,
    );

    // Toggle "Ya la vi" on film A: marks seen and stays on film A
    const seenBtn = screen.getByRole("button", { name: /ya la vi/i });
    fireEvent.click(seenBtn);
    expect(screen.getByRole("button", { name: /vista/i })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("Daisies")).toBeInTheDocument();
    expect(onAnswer).not.toHaveBeenCalled();

    // Swipe right on A (Me gusta) -> advances to B
    const stage = screen.getByTestId("mobile-duel-stage");
    fireEvent.touchStart(stage, { touches: [{ clientX: 50, clientY: 200 }] });
    fireEvent.touchEnd(stage, { changedTouches: [{ clientX: 170, clientY: 205 }] });

    expect(screen.getByText("Cuckoo's Nest")).toBeInTheDocument();
    expect(onAnswer).not.toHaveBeenCalled();

    // Swipe left on B (No) -> submits "a" with seen=[tt0060959]
    fireEvent.touchStart(stage, { touches: [{ clientX: 170, clientY: 200 }] });
    fireEvent.touchEnd(stage, { changedTouches: [{ clientX: 50, clientY: 200 }] });
    expect(onAnswer).toHaveBeenCalledWith("a", ["tt0060959"]);

    // Verify (like, like) -> "both" on next duel
    onAnswer.mockClear();
    rerender(
      <BinaryDuelCard
        duel={{ ...duel, pair_id: "cs_002", step: 2 }}
        axesMeta={AXES_META}
        onAnswer={onAnswer}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /^me gusta daisies$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^me gusta cuckoo's nest$/i }));
    expect(onAnswer).toHaveBeenCalledWith("both", []);

    // Verify (dislike, dislike) -> "neither" on next duel
    onAnswer.mockClear();
    rerender(
      <BinaryDuelCard
        duel={{ ...duel, pair_id: "cs_003", step: 3 }}
        axesMeta={AXES_META}
        onAnswer={onAnswer}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /^no me gusta daisies$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^no me gusta cuckoo's nest$/i }));
    expect(onAnswer).toHaveBeenCalledWith("neither", []);
  });

  it("renders single-screen animated LandingView without AI/star icons", () => {
    const onStartCold = vi.fn();
    const onStartImport = vi.fn();
    const { container } = render(
      <LandingView
        axesMeta={AXES_META}
        hasSavedProfile={false}
        onStartColdStart={onStartCold}
        onOpenImport={onStartImport}
        onContinueExplore={vi.fn()}
      />,
    );

    expect(
      screen.getByText("Elegí películas por cómo se sienten, no por lo que está de moda."),
    ).toBeInTheDocument();
    expect(screen.getByLabelText("Vista previa animada de los 7 ejes")).toBeInTheDocument();
    expect(container.textContent).not.toContain("★");

    fireEvent.click(screen.getByRole("button", { name: /test rápido de 30 segundos/i }));
    expect(onStartCold).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: /importar exportación de letterboxd/i }));
    expect(onStartImport).toHaveBeenCalledTimes(1);
  });

  it("renders Descubrite reel with viewport lock, Afinar algoritmo action, and no star glyphs", async () => {
    const onRefine = vi.fn();
    const lanes: Lanes = {
      optimal: [makeRec("tt8613070", "Portrait of a Lady on Fire")],
      off_radar: [],
      stretch: [],
      watchlist: [],
      new_releases: [],
    };
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...lanes.optimal[0].film,
      overview: "Historia de amor en una isla.",
      trailer_key: "R-fQPTwma9o",
      providers: [],
    });

    const { container } = render(
      <TrailerFeed
        lanes={lanes}
        axesMeta={AXES_META}
        onLikeFilm={vi.fn()}
        onDismissFilm={vi.fn()}
        onMarkSeen={vi.fn()}
        onOpenDetail={vi.fn()}
        onRefineProfile={onRefine}
      />,
    );

    const stage = screen.getByTestId("trailer-feed-stage");
    expect(stage.className).toContain("overflow-hidden");
    expect(container.textContent).not.toContain("★");
    expect(await screen.findByTitle("Tráiler de Portrait of a Lady on Fire")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /afinar algoritmo/i }));
    expect(onRefine).toHaveBeenCalledTimes(1);
  });

  it("renders /descubrite with BinaryDuelCard (same aesthetics/actions as the test) without Afinar algoritmo", async () => {
    const baseState: BayesState = {
      mu: [0.4, -0.2, 0.3, 0.1, 0, -0.1, 0.2],
      sigma: Array.from({ length: 7 }, (_, i) => Array.from({ length: 7 }, (__, j) => (i === j ? 0.5 : 0))),
      asked: [],
      liked: [],
      skipped: [],
      seen: [],
    };
    const savedProfile: ProfileView = {
      user: {
        u: [0.4, -0.2, 0.3, 0.1, 0, -0.1, 0.2],
        source: "coldstart",
        anchors_pool: ["tt0060959"],
        seen: [],
        watchlist: [],
      },
      archetype: {
        id: "arch_1",
        name: "Formalista de Laberintos",
        description: "Buscás forma precisa.",
        membership: { arch_1: 1 },
      },
      critics: [],
      review_voice: null,
    };
    saveProfileView(savedProfile);

    const duel1: DuelPair = {
      pair_id: "cs_011",
      target_axis: "artifice",
      a: makeFilm("tt0060959", "Daisies"),
      b: makeFilm("tt0073486", "Cuckoo's Nest"),
      step: 1,
      total: 60,
    };
    const duel2: DuelPair = {
      pair_id: "cs_012",
      target_axis: "myth",
      a: makeFilm("tt0110000", "Stalker"),
      b: makeFilm("tt0120000", "Jeanne Dielman"),
      step: 2,
      total: 60,
    };

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["MUBI"] });
    vi.spyOn(api, "getRecommendations").mockResolvedValue({
      optimal: [],
      off_radar: [],
      stretch: [],
      watchlist: [],
      new_releases: [],
    });
    const csSpy = vi
      .spyOn(api, "coldStartStep")
      .mockResolvedValueOnce({ state: baseState, duel: duel1, result: null })
      .mockResolvedValueOnce({
        state: { ...baseState, asked: ["cs_011"], liked: ["tt0060959"], mu: [0.6, -0.2, 0.3, 0.1, 0, -0.1, 0.2] },
        duel: duel2,
        result: null,
      });
    const profSpy = vi.spyOn(api, "getProfileView").mockResolvedValue({
      ...savedProfile,
      user: { ...savedProfile.user, u: [0.6, -0.2, 0.3, 0.1, 0, -0.1, 0.2] },
    });

    render(<AppShell initialRoute="descubrite" />);

    expect(await screen.findByRole("button", { name: /^elegir daisies$/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /las dos/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /ninguna/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /saltar duelo/i })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /afinar algoritmo/i })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^elegir daisies$/i }));
    expect(await screen.findByRole("button", { name: /^elegir stalker$/i })).toBeInTheDocument();
    expect(csSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ asked: [] }),
      { pair_id: "cs_011", choice: "a", seen: [] },
      60,
    );
    expect(profSpy).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(loadProfileView()?.user.u[0]).toBe(0.6));
  });

  it("lets SurpriseModal preview film overview/providers and open FilmDetailModal directly", async () => {
    const rec = makeRec("tt8613070", "Portrait of a Lady on Fire");
    vi.spyOn(api, "getSurprise").mockResolvedValue(rec);
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...rec.film,
      overview: "Pintora en Bretaña en el siglo XVIII.",
      trailer_key: "R-fQPTwma9o",
      providers: [{ name: "MUBI", url: "https://mubi.com/es/search/films?query=Portrait" }],
    });

    const onClose = vi.fn();
    const onOpenDetail = vi.fn();

    render(
      <SurpriseModal
        open
        user={{ u: [0.5, 0, 0, 0, 0, 0, 0], source: "coldstart", anchors_pool: [], seen: [], watchlist: [] }}
        filters={{}}
        axesMeta={AXES_META}
        onClose={onClose}
        onMarkSeen={vi.fn()}
        onOpenDetail={onOpenDetail}
      />,
    );

    expect(await screen.findByText("Pintora en Bretaña en el siglo XVIII.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /mubi/i })).toHaveAttribute(
      "href",
      "https://mubi.com/es/search/films?query=Portrait",
    );

    fireEvent.click(screen.getByRole("button", { name: /^ver ficha$/i }));
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(onOpenDetail).toHaveBeenCalledWith(rec);
  });

  it("renders balanced streaming overlay RecommendationCard with top-right bookmark, icon-only mobile actions, and no redundant buttons", () => {
    const rec = makeRec("tt8613070", "Portrait of a Lady on Fire");
    const onSelect = vi.fn();
    const onLikeFilm = vi.fn();
    const onDislikeFilm = vi.fn();
    const onToggleWishlist = vi.fn();

    const { container } = render(
      <RecommendationCard
        card={rec}
        axesMeta={AXES_META}
        onSelect={onSelect}
        laneKey="optimal"
        onLikeFilm={onLikeFilm}
        onDislikeFilm={onDislikeFilm}
        onToggleWishlist={onToggleWishlist}
      />,
    );

    const article = container.querySelector("article");
    expect(article?.className).toContain("aspect-[4/5]");
    expect(container.textContent).not.toContain("★");
    expect(screen.getByText("IMDb 8.1")).toBeInTheDocument();

    // Redundant buttons are omitted from cards
    expect(screen.queryByRole("button", { name: /^ver ficha$/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^ya la vi$/i })).not.toBeInTheDocument();

    // Top-right bookmark button
    const wishlistBtn = screen.getByRole("button", {
      name: /quiero ver portrait of a lady on fire/i,
    });
    expect(wishlistBtn.className).toContain("top-3");
    expect(wishlistBtn.className).toContain("right-3");
    fireEvent.click(wishlistBtn);
    expect(onToggleWishlist).toHaveBeenCalledWith(rec.film);

    // Card surface opens FilmDetailModal
    fireEvent.click(
      screen.getByRole("button", { name: /ver explicación de portrait of a lady on fire/i }),
    );
    expect(onSelect).toHaveBeenCalledWith(rec);

    // Bottom buttons: icon-only on mobile (text hidden below sm)
    const likeBtn = screen.getByRole("button", { name: /me gustó portrait of a lady on fire/i });
    const dislikeBtn = screen.getByRole("button", { name: /no me interesa portrait of a lady on fire/i });
    expect(likeBtn.querySelector("span")?.className).toContain("hidden sm:inline");
    expect(dislikeBtn.querySelector("span")?.className).toContain("hidden sm:inline");

    fireEvent.click(likeBtn);
    expect(onLikeFilm).toHaveBeenCalledWith(rec.film);
    fireEvent.click(dislikeBtn);
    expect(onDislikeFilm).toHaveBeenCalledWith(rec.film);
  });

  it("syncs AppShell route changes to URL pathname and responds to browser Back (popstate)", async () => {
    window.localStorage.clear();
    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["Netflix"] });

    window.history.replaceState({}, "", "/");
    render(<AppShell initialRoute="landing" />);

    fireEvent.click(await screen.findByRole("button", { name: /importar exportación de letterboxd/i }));
    expect(window.location.pathname).toBe("/importar");
    expect(screen.getByRole("heading", { name: /importá tu historial de letterboxd/i })).toBeInTheDocument();

    window.history.replaceState({}, "", "/");
    fireEvent(window, new PopStateEvent("popstate"));
    expect(
      await screen.findByText("Elegí películas por cómo se sienten, no por lo que está de moda."),
    ).toBeInTheDocument();
  });

  it("falls back cleanly from max_duels=60 to 20 on 422 and stops without looping on 500 error in Descubrite", async () => {
    window.localStorage.clear();
    const baseState: BayesState = {
      mu: [0.4, -0.2, 0.3, 0.1, 0, -0.1, 0.2],
      sigma: Array.from({ length: 7 }, (_, i) => Array.from({ length: 7 }, (__, j) => (i === j ? 0.5 : 0))),
      asked: [],
      liked: [],
      skipped: [],
      seen: [],
    };
    saveProfileView({
      user: {
        u: [0.4, -0.2, 0.3, 0.1, 0, -0.1, 0.2],
        source: "coldstart",
        anchors_pool: ["tt0060959"],
        seen: [],
        watchlist: [],
      },
      archetype: {
        id: "arch_1",
        name: "Formalista de Laberintos",
        description: "Buscás forma precisa.",
        membership: { arch_1: 1 },
      },
      critics: [],
      review_voice: null,
    });

    const duel1: DuelPair = {
      pair_id: "cs_021",
      target_axis: "artifice",
      a: makeFilm("tt0060959", "Daisies"),
      b: makeFilm("tt0073486", "Cuckoo's Nest"),
      step: 1,
      total: 20,
    };

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["MUBI"] });
    vi.spyOn(api, "getRecommendations").mockResolvedValue({
      optimal: [],
      off_radar: [],
      stretch: [],
      watchlist: [],
      new_releases: [],
    });

    const csSpy = vi
      .spyOn(api, "coldStartStep")
      .mockRejectedValueOnce(
        new api.ApiClientError(422, "validation_error", "body.max_duels: Input should be less than or equal to 20"),
      )
      .mockResolvedValueOnce({ state: baseState, duel: duel1, result: null });

    const { unmount } = render(<AppShell initialRoute="descubrite" />);
    expect(await screen.findByRole("button", { name: /^elegir daisies$/i })).toBeInTheDocument();
    expect(csSpy).toHaveBeenCalledTimes(2);
    expect(csSpy).toHaveBeenNthCalledWith(1, null, null, 60);
    expect(csSpy).toHaveBeenNthCalledWith(2, null, null, 20);
    unmount();

    const errSpy = vi
      .spyOn(api, "coldStartStep")
      .mockRejectedValue(new api.ApiClientError(500, "server_error", "Error interno en el servidor."));

    render(<AppShell initialRoute="descubrite" />);
    const retryButtons = await screen.findAllByRole("button", { name: /reintentar/i });
    expect(retryButtons.length).toBeGreaterThanOrEqual(1);
    expect(errSpy).toHaveBeenCalledTimes(1);
  });

  it("applyFilmFeedback pulls/pushes axes within [-1, 1], preserves prior anchors, and updates ratings", () => {
    const baseUser: UserVector = {
      u: [0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
      source: "coldstart",
      anchors_pool: ["tt0060959"],
      seen: ["tt0060959"],
      watchlist: [{ tconst: "tt8613070", added: "2026-12-16" }],
    };
    const targetFilm = {
      tconst: "tt8613070",
      m: [0.8, 1.0, -0.6, 0.4, 0.2, -0.5, -0.4] as [number, number, number, number, number, number, number],
    };

    const liked = applyFilmFeedback(baseUser, targetFilm, "like", { markSeen: true });
    expect(liked.u[0]).toBeGreaterThan(0);
    expect(liked.u.every((v) => v >= -1 && v <= 1)).toBe(true);
    expect(liked.anchors_pool).toContain("tt8613070");
    expect(liked.seen).toContain("tt8613070");
    expect(liked.watchlist).toHaveLength(0);
    expect(liked.ratings?.tt0060959).toBe(4.5);
    expect(liked.ratings?.tt8613070).toBe(5.0);

    const disliked = applyFilmFeedback(liked, targetFilm, "dislike", { markSeen: true });
    expect(disliked.u[0]).toBeLessThan(liked.u[0]);
    expect(disliked.u.every((v) => v >= -1 && v <= 1)).toBe(true);
    expect(disliked.anchors_pool).not.toContain("tt8613070");
    expect(disliked.ratings?.tt8613070).toBe(0.5);
  });

  it("triggers Me gustó and No me interesa on RecommendationCard and IdentityCard watched history", () => {
    const rec = makeRec("tt8613070", "Portrait of a Lady on Fire");
    const onLike = vi.fn();
    const onDislike = vi.fn();

    render(
      <RecommendationCard
        card={rec}
        axesMeta={AXES_META}
        onSelect={vi.fn()}
        laneKey="optimal"
        onLikeFilm={onLike}
        onDislikeFilm={onDislike}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /^me gustó portrait of a lady on fire$/i }));
    expect(onLike).toHaveBeenCalledWith(rec.film);

    fireEvent.click(screen.getByRole("button", { name: /^no me interesa portrait of a lady on fire$/i }));
    expect(onDislike).toHaveBeenCalledWith(rec.film);

    const history: FeedbackEntry[] = [
      {
        tconst: "tt0060959",
        title: "Daisies",
        year: 1966,
        m: [0.8, 0.2, -0.3, 0.5, 0.1, 0.7, -0.4],
        status: "seen",
      },
    ];
    const onFeedback = vi.fn();
    render(
      <IdentityCard
        profile={{
          user: { u: [0.4, 0, 0, 0.2, 0, 0, 0], source: "coldstart", anchors_pool: [], seen: ["tt0060959"], watchlist: [] },
          archetype: { id: "arch_1", name: "Formalista", description: "Forma.", membership: { arch_1: 1 } },
          critics: [],
          review_voice: null,
        }}
        axesMeta={AXES_META}
        onRestart={vi.fn()}
        feedbackHistory={history}
        onFeedbackFilm={onFeedback}
      />,
    );

    expect(screen.getByText("Películas vistas y feedback")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^me gustó daisies$/i }));
    expect(onFeedback).toHaveBeenCalledWith(history[0], "like");

    fireEvent.click(screen.getByRole("button", { name: /^no me interesa daisies$/i }));
    expect(onFeedback).toHaveBeenCalledWith(history[0], "dislike");
  });

  it("calibrateBayesForDescubrite and capAxisStep keep Descubrite smooth and prevent draw collapse on mobile", async () => {
    const rawState: BayesState = {
      mu: [0, 0, 0, 0, 0, 0, 0],
      sigma: Array.from({ length: 7 }, (_, i) => Array.from({ length: 7 }, (__, j) => (i === j ? 0.5 : 0))),
      asked: ["cs_001"],
      liked: [],
      skipped: [],
      seen: [],
    };
    const strongUser: UserVector = {
      u: [-0.85, -0.5, -0.7, -0.6, 0.2, -0.1, -0.4],
      source: "coldstart",
      anchors_pool: ["tt0060959"],
      seen: ["tt0060959"],
      watchlist: [],
    };

    const calibrated = calibrateBayesForDescubrite(rawState, strongUser);
    const trace = calibrated.sigma.reduce((acc, row, idx) => acc + row[idx], 0);
    expect(trace).toBeCloseTo(1.0, 2);
    expect(calibrated.mu).toEqual(strongUser.u);
    expect(calibrated.seen).toContain("tt0060959");

    const capped = capAxisStep([-0.85, 0, 0, 0, 0, 0, 0], [0.9, -0.9, 1.5, 0, 0, 0, 0], 0.25);
    expect(capped[0]).toBeCloseTo(-0.6, 3);
    expect(capped[1]).toBeCloseTo(-0.25, 3);
    expect(capped[2]).toBeCloseTo(0.25, 3);

    // Integration: submitting "neither" (mobile No + No) and "both" sends "skip" to backend and preserves u[0]
    window.localStorage.clear();
    mockMobileViewport();
    saveProfileView({
      user: strongUser,
      archetype: { id: "arch_1", name: "Realista", description: "Crudo.", membership: { arch_1: 1 } },
      critics: [],
      review_voice: null,
    });

    const duel1: DuelPair = {
      pair_id: "cs_011",
      target_axis: "artifice",
      a: { ...makeFilm("tt1000010", "Film A"), m: [-0.8, 0, 0, 0, 0, 0, 0] },
      b: { ...makeFilm("tt1000011", "Film B"), m: [0.8, 0, 0, 0, 0, 0, 0] },
      step: 2,
      total: 60,
    };
    const duel2: DuelPair = {
      pair_id: "cs_012",
      target_axis: "artifice",
      a: { ...makeFilm("tt1000012", "Film C"), m: [-0.7, 0, 0, 0, 0, 0, 0] },
      b: { ...makeFilm("tt1000013", "Film D"), m: [0.7, 0, 0, 0, 0, 0, 0] },
      step: 3,
      total: 60,
    };
    const duel3: DuelPair = {
      pair_id: "cs_013",
      target_axis: "myth",
      a: makeFilm("tt1000014", "Film E"),
      b: makeFilm("tt1000015", "Film F"),
      step: 4,
      total: 60,
    };

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["MUBI"] });
    vi.spyOn(api, "getRecommendations").mockResolvedValue({
      optimal: [],
      off_radar: [],
      stretch: [],
      watchlist: [],
      new_releases: [],
    });
    vi.spyOn(api, "getFilmDetail").mockRejectedValue(new Error("offline"));
    const csSpy = vi
      .spyOn(api, "coldStartStep")
      .mockResolvedValueOnce({ state: rawState, duel: duel1, result: null })
      .mockResolvedValueOnce({ state: { ...rawState, skipped: ["cs_011"] }, duel: duel2, result: null })
      .mockResolvedValueOnce({ state: { ...rawState, skipped: ["cs_011", "cs_012"] }, duel: duel3, result: null });
    const profSpy = vi.spyOn(api, "getProfileView").mockImplementation(async (u) => ({
      user: u,
      archetype: { id: "arch_1", name: "Realista", description: "Crudo.", membership: { arch_1: 1 } },
      critics: [],
      review_voice: null,
    }));

    render(<AppShell initialRoute="descubrite" />);
    // Mobile (No, No) -> "neither"
    fireEvent.click(await screen.findByRole("button", { name: /^no me gusta film a$/i }));
    fireEvent.click(await screen.findByRole("button", { name: /^no me gusta film b$/i }));

    expect(await screen.findByText("Film C")).toBeInTheDocument();
    expect(csSpy).toHaveBeenNthCalledWith(
      2,
      expect.any(Object),
      { pair_id: "cs_011", choice: "skip", seen: [] },
      60,
    );
    await waitFor(() => expect(profSpy).toHaveBeenCalledTimes(1));
    const afterNeither = loadProfileView()!.user;
    expect(Math.abs(afterNeither.u[0])).toBeGreaterThan(0.75);
    expect(afterNeither.seen).toEqual(expect.arrayContaining(["tt1000010", "tt1000011"]));
    expect(afterNeither.ratings?.tt1000010).toBe(0.5);

    // Mobile (Me gusta, Me gusta) -> "both"
    fireEvent.click(screen.getByRole("button", { name: /^me gusta film c$/i }));
    fireEvent.click(await screen.findByRole("button", { name: /^me gusta film d$/i }));

    expect(await screen.findByText("Film E")).toBeInTheDocument();
    expect(csSpy).toHaveBeenNthCalledWith(
      3,
      expect.any(Object),
      { pair_id: "cs_012", choice: "skip", seen: [] },
      60,
    );
    await waitFor(() => expect(profSpy).toHaveBeenCalledTimes(2));
    const afterBoth = loadProfileView()!.user;
    expect(afterBoth.anchors_pool).toEqual(expect.arrayContaining(["tt1000012", "tt1000013"]));
    expect(afterBoth.ratings?.tt1000012).toBe(5.0);
    expect(afterBoth.ratings?.tt1000013).toBe(5.0);
  });

  it("renders borderless 100vw StreamingHero and single unified desktop navbar in AppShell", async () => {
    window.localStorage.clear();
    const rec = makeRec("tt8613070", "Portrait of a Lady on Fire", 25_000);
    const savedProfile: ProfileView = {
      user: {
        u: [0.6, 0.2, -0.3, 0.5, 0.1, -0.2, 0.0],
        source: "coldstart",
        anchors_pool: ["tt0060959"],
        seen: [],
        watchlist: [],
      },
      archetype: {
        id: "arch_1",
        name: "Formalista de Laberintos",
        description: "Buscás forma precisa.",
        membership: { arch_1: 1 },
      },
      critics: [],
      review_voice: null,
    };
    saveProfileView(savedProfile);

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["MUBI"] });
    vi.spyOn(api, "getRecommendations").mockResolvedValue({
      optimal: [rec],
      off_radar: [],
      stretch: [],
      watchlist: [],
      new_releases: [],
    });
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...rec.film,
      overview: "Bretaña, 1770.",
      backdrop_url: "https://image.tmdb.org/t/p/w1280/backdrop.jpg",
      providers: [{ name: "MUBI", url: "https://mubi.com/es/search/films?query=Portrait" }],
    });

    const { container } = render(<AppShell initialRoute="explore" />);

    const hero = await screen.findByLabelText("Destacado en tu Zona Óptima");
    expect(hero.className).toContain("w-full");
    expect(hero.className).not.toContain("border ");

    expect(container.querySelectorAll("header")).toHaveLength(1);
    expect(screen.getAllByRole("tablist", { name: "Vistas del recomendador" })).toHaveLength(1);
    expect(screen.getByRole("tab", { name: /explorar/i })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: /descubrite/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /tu perfil/i })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /copiloto/i }).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByRole("button", { name: /sorprendeme/i }).length).toBeGreaterThanOrEqual(1);
  });

  it("keeps rails stable during inline feedback, docks sticky filters, supports Mi lista drawer, and renders large mobile trailer", async () => {
    window.localStorage.clear();
    const heroRec = makeRec("tt8613070", "Portrait of a Lady on Fire", 25_000);
    const railRec = makeRec("tt0110000", "La Ciénaga", 18_000);
    const savedProfile: ProfileView = {
      user: {
        u: [0.6, 0.2, -0.3, 0.5, 0.1, -0.2, 0.0],
        source: "coldstart",
        anchors_pool: ["tt0060959"],
        seen: [],
        watchlist: [],
      },
      archetype: {
        id: "arch_1",
        name: "Formalista de Laberintos",
        description: "Buscás forma precisa.",
        membership: { arch_1: 1 },
      },
      critics: [],
      review_voice: null,
    };
    saveProfileView(savedProfile);

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["MUBI"] });
    const recSpy = vi.spyOn(api, "getRecommendations").mockResolvedValue({
      optimal: [heroRec, railRec],
      off_radar: [],
      stretch: [],
      watchlist: [],
      new_releases: [],
    });
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...railRec.film,
      overview: "Verano en Salta.",
      trailer_key: "R-fQPTwma9o",
      providers: [],
    });
    vi.spyOn(api, "getProfileView").mockImplementation(async (u) => ({
      ...savedProfile,
      user: u,
    }));

    render(<AppShell initialRoute="explore" />);

    expect(await screen.findByText("La Ciénaga")).toBeInTheDocument();
    expect(recSpy).toHaveBeenCalledTimes(1);

    // Sticky filter bar docked directly below AppHeader
    fireEvent.click(screen.getAllByRole("button", { name: /filtros/i })[0]);
    const filterBar = screen.getByLabelText("Barra de filtros");
    expect(filterBar.className).toContain("sticky");
    expect(filterBar.className).toContain("top-16");

    // Feedback ("Me gustó") updates profile silently WITHOUT calling getRecommendations again
    fireEvent.click(screen.getByRole("button", { name: /^me gustó la ciénaga$/i }));
    await waitFor(() => expect(loadProfileView()!.user.anchors_pool).toContain("tt0110000"));
    expect(recSpy).toHaveBeenCalledTimes(1);

    // Explicitly clicking "Actualizar filas" triggers recomputation on demand
    fireEvent.click(screen.getByRole("button", { name: /actualizar filas/i }));
    await waitFor(() => expect(recSpy).toHaveBeenCalledTimes(2));

    // Wishlist ("Quiero ver" -> Mi lista drawer)
    fireEvent.click(screen.getAllByRole("button", { name: /quiero ver portrait of a lady on fire/i })[0]);
    expect(loadProfileView()!.user.watchlist.map((w) => w.tconst)).toContain("tt8613070");

    fireEvent.click(screen.getByRole("button", { name: /^abrir mi lista$/i }));
    expect(await screen.findByRole("heading", { name: /^mi lista$/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /cerrar mi lista/i }));

    // Open FilmDetailModal for railRec by tapping its card surface
    fireEvent.click(screen.getByRole("button", { name: /ver explicación de la ciénaga/i }));
    expect(await screen.findByText("Verano en Salta.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^ver tráiler$/i }));
    const iframe = screen.getByTitle("Tráiler de La Ciénaga");
    expect(iframe.parentElement?.className).toContain("h-[38dvh]");
    expect(screen.getByRole("link", { name: /youtube/i })).toHaveAttribute(
      "href",
      "https://www.youtube.com/watch?v=R-fQPTwma9o",
    );
  });

  it("transitions /descubrite seamlessly into continuous DiscoveryCardDeck when duels finish", async () => {
    window.localStorage.clear();
    const baseState: BayesState = {
      mu: [0.4, -0.2, 0.3, 0.1, 0, -0.1, 0.2],
      sigma: Array.from({ length: 7 }, (_, i) => Array.from({ length: 7 }, (__, j) => (i === j ? 0.1 : 0))),
      asked: ["cs_001"],
      liked: [],
      skipped: [],
      seen: [],
    };
    const savedProfile: ProfileView = {
      user: {
        u: [0.4, -0.2, 0.3, 0.1, 0, -0.1, 0.2],
        source: "coldstart",
        anchors_pool: ["tt0060959"],
        seen: [],
        watchlist: [],
      },
      archetype: {
        id: "arch_1",
        name: "Formalista de Laberintos",
        description: "Buscás forma precisa.",
        membership: { arch_1: 1 },
      },
      critics: [],
      review_voice: null,
    };
    saveProfileView(savedProfile);

    const offRec = makeRec("tt1000099", "Zama", 28_000);
    const stretchRec = makeRec("tt1000100", "El Aura", 35_000);

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["MUBI"] });
    vi.spyOn(api, "coldStartStep").mockResolvedValueOnce({ state: baseState, duel: null, result: null });
    vi.spyOn(api, "getRecommendations").mockResolvedValue({
      optimal: [],
      off_radar: [offRec],
      stretch: [stretchRec],
      watchlist: [],
      new_releases: [],
    });
    vi.spyOn(api, "getFilmDetail").mockRejectedValue(new Error("offline"));
    vi.spyOn(api, "getProfileView").mockImplementation(async (u) => ({
      ...savedProfile,
      user: u,
    }));

    render(<AppShell initialRoute="descubrite" />);

    expect(await screen.findByText("¡Terminaste!")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /ir a explorar/i })).toBeInTheDocument();
    expect(screen.queryByText(/ajustamos tu algoritmo/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /ir a explorar/i }));
    expect(window.location.pathname).toBe("/explorar");
  });

  it("provides non-intrusive Conocer preview with overview, vibe tags, and No la conozco skip in desktop and mobile duels", async () => {
    const filmA = makeFilm("tt0060959", "Daisies", 65_000);
    const filmB = makeFilm("tt0050976", "The Seventh Seal", 210_000);
    const duel: DuelPair = {
      pair_id: "pair_conocer",
      target_axis: "artifice",
      a: filmA,
      b: filmB,
      step: 1,
      total: 10,
    };

    vi.spyOn(api, "getFilmDetail").mockImplementation(async (tconst) => ({
      ...(tconst === "tt0060959" ? filmA : filmB),
      overview: tconst === "tt0060959" ? "Dos jóvenes deciden desafiar las convenciones sociales." : "Un caballero juega al ajedrez con la Muerte.",
      providers: [{ name: "MUBI", url: "https://mubi.com" }],
    }));

    // 1. Desktop mode
    const onAnswerDesktop = vi.fn();
    const { unmount } = render(
      <BinaryDuelCard duel={duel} onAnswer={onAnswerDesktop} axesMeta={AXES_META} />,
    );

    fireEvent.click(screen.getByRole("button", { name: /^conocer daisies$/i }));
    expect(await screen.findByText("Dos jóvenes deciden desafiar las convenciones sociales.")).toBeInTheDocument();
    expect(screen.getByText("¿No la conocés?")).toBeInTheDocument();

    // Clicking "No la conozco" skips the duel cleanly
    fireEvent.click(screen.getByRole("button", { name: /^no la conozco$/i }));
    expect(onAnswerDesktop).toHaveBeenCalledWith("skip", []);
    unmount();

    // 2. Mobile mode
    mockMobileViewport();
    const onAnswerMobile = vi.fn();
    render(<BinaryDuelCard duel={duel} onAnswer={onAnswerMobile} axesMeta={AXES_META} />);

    fireEvent.click(screen.getByRole("button", { name: /^conocer daisies$/i }));
    expect(await screen.findByText("Cómo se siente")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /no la conozco · saltar/i }));
    expect(onAnswerMobile).toHaveBeenCalledWith("skip", []);
  });

  it("integrates AI Copilot bar in AppHeader without blocking Hero, opens FilmDetailModal over Copilot, and supports live chips + pivots", async () => {
    window.localStorage.clear();
    const heroRec = makeRec("tt8613070", "Portrait of a Lady on Fire", 180_000);
    const pivotFilmRec = makeRec("tt6751668", "Parasite", 900_000);
    const recomputedLanes: Lanes = {
      optimal: [pivotFilmRec],
      off_radar: [],
      stretch: [],
      watchlist: [],
      new_releases: [],
    };
    const chatLanes: Lanes = {
      optimal: [heroRec, pivotFilmRec],
      off_radar: [],
      stretch: [],
      watchlist: [],
      new_releases: [],
    };
    const savedProfile: ProfileView = {
      user: {
        u: [0.4, -0.2, 0.3, 0.1, 0, -0.1, 0.2],
        source: "coldstart",
        anchors_pool: ["tt0060959"],
        seen: [],
        watchlist: [],
      },
      archetype: {
        id: "arch_1",
        name: "Formalista de Laberintos",
        description: "Buscás forma precisa.",
        membership: { arch_1: 1 },
      },
      critics: [],
      review_voice: null,
    };
    saveProfileView(savedProfile);

    vi.spyOn(api, "getAxesMeta").mockResolvedValue(AXES_META);
    vi.spyOn(api, "getFilterOptions").mockResolvedValue({ genres: ["Drama"], providers: ["MUBI"] });
    const recSpy = vi.spyOn(api, "getRecommendations")
      .mockResolvedValueOnce({
        optimal: [heroRec],
        off_radar: [],
        stretch: [],
        watchlist: [],
        new_releases: [],
      })
      .mockResolvedValueOnce(recomputedLanes);
    const chatSpy = vi.spyOn(api, "copilotChat").mockResolvedValue({
      copilot: {
        delta: [0, 0, -0.5, 0.4, 0, 0, 0],
        filters: { genres_include: [], genres_exclude: [], providers: [], theme: "robo planeado" },
        reference_titles: [],
      },
      references: [],
      u_session: [0.4, -0.2, -0.2, 0.5, 0, -0.1, 0.2],
      lanes: chatLanes,
      narrative: "Sesión armada alrededor de un robo planeado.",
      fallback: false,
    });
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
      ...pivotFilmRec.film,
      overview: "Tensión social y humor negro.",
      providers: [],
    });

    render(<AppShell initialRoute="explore" />);

    // Top navbar has the AI Copilot input while Hero stays unobstructed
    const navInput = (await screen.findByLabelText("Pedir al Copiloto")) as HTMLInputElement;
    expect(navInput.closest("header")).not.toBeNull();
    expect(screen.queryByRole("status", { name: /sesión del copiloto activa/i })).not.toBeInTheDocument();

    // 1. Submitting in top navbar calls AI copilotChat and mounts SessionPanel below Hero
    fireEvent.change(navInput, { target: { value: "un robo planeado" } });
    fireEvent.click(screen.getByRole("button", { name: /^enviar pedido al copiloto$/i }));
    expect(await screen.findByText(/sesión armada alrededor de un robo planeado/i)).toBeInTheDocument();
    expect(chatSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/tema: «robo planeado»/i)).toBeInTheDocument();

    // Toggle 7-axis diff chart
    fireEvent.click(screen.getByRole("button", { name: /ver impacto en tus 7 ejes/i }));
    expect(screen.getByText("Sesión actual")).toBeInTheDocument();

    // Remove editable chip deterministically without calling copilotChat again
    fireEvent.click(screen.getByRole("button", { name: /tema: «robo planeado»/i }));
    await waitFor(() => expect(recSpy).toHaveBeenCalledTimes(2));
    expect(chatSpy).toHaveBeenCalledTimes(1);

    // 2. Clicking a recommended film in the Copilot strip opens FilmDetailModal with z-[60]
    fireEvent.click(screen.getByRole("button", { name: /abrir película recomendada: parasite/i }));
    const modal = await screen.findByRole("dialog", { name: /parasite/i });
    expect(modal.parentElement?.className).toContain("z-[60]");
    expect((await screen.findAllByText("Tensión social y humor negro.")).length).toBeGreaterThanOrEqual(1);
    fireEvent.click(screen.getByRole("button", { name: /^cerrar detalle$/i }));

    // 3. Opening CopilotDrawer and clicking a recommended film opens FilmDetailModal cleanly on top (z-[60] > z-50)
    fireEvent.click(screen.getByRole("button", { name: /abrir panel del copiloto/i }));
    const drawerInput = screen.getByPlaceholderText(/ej: hoy quiero algo corto/i);
    fireEvent.change(drawerInput, { target: { value: "un robo planeado" } });
    fireEvent.click(screen.getByRole("button", { name: /buscar en el catálogo/i }));
    fireEvent.click(await screen.findByRole("button", { name: /ver ficha de parasite \(2019\)/i }));
    const overDrawerModal = await screen.findByRole("dialog", { name: /parasite/i });
    expect(overDrawerModal.parentElement?.className).toContain("z-[60]");
    fireEvent.click(screen.getByRole("button", { name: /^cerrar detalle$/i }));
    fireEvent.click(screen.getByRole("button", { name: /cerrar copiloto/i }));

    // 4. FilmDetailModal contextual pivot works cleanly
    const onPivot = vi.fn();
    render(
      <FilmDetailModal
        card={pivotFilmRec}
        userVector={savedProfile.user.u}
        axesMeta={AXES_META}
        onClose={vi.fn()}
        onMarkSeen={vi.fn()}
        onPivotFromFilm={onPivot}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /^parecidas a esta$/i }));
    expect(onPivot).toHaveBeenCalledWith(pivotFilmRec.film, "similar");
  });
});
