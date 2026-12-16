import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "@/lib/api";
import { buildReasonBadges } from "@/lib/reasonBadges";
import type { AxisMeta, DuelPair, FilmCard, Lanes, RecommendationCard } from "@/lib/types";
import { BinaryDuelCard } from "../BinaryDuelCard";
import { FilmDetailModal } from "../FilmDetailModal";
import { StreamingHero } from "../StreamingHero";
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

const makeRec = (tconst: string, title: string, votes = 35_000): RecommendationCard => ({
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

  it("renders StreamingHero in fixed order with real poster, overview, clickable providers, and Ya la vi", async () => {
    const card = makeRec("tt8613070", "Portrait of a Lady on Fire", 25_000);
    const onMarkSeen = vi.fn();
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
        onOpenDetail={vi.fn()}
        onOpenTrailerFeed={vi.fn()}
        onMarkSeen={onMarkSeen}
      />,
    );

    expect(await screen.findByText(/bretaña, 1770/i)).toBeInTheDocument();
    const mubiLink = screen.getByRole("link", { name: /mubi/i });
    expect(mubiLink).toHaveAttribute("href", "https://mubi.com/es/search/films?query=Portrait");
    expect(screen.getByText("Quizás no la conozcas")).toBeInTheDocument();
    expect(screen.getByText("Porque te gustó Daisies")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /ya la vi/i }));
    expect(onMarkSeen).toHaveBeenCalledWith("tt8613070");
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

  it("renders FilmDetailModal trailer iframe and clickable providers in fixed order", async () => {
    const card = makeRec("tt8613070", "Portrait of a Lady on Fire");
    vi.spyOn(api, "getFilmDetail").mockResolvedValue({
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

    expect(await screen.findByTitle("Tráiler de Portrait of a Lady on Fire")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /apple tv/i })).toHaveAttribute(
      "href",
      "https://tv.apple.com/search?term=Portrait",
    );
    expect(screen.getByText("Descripción verificada.")).toBeInTheDocument();
  });

  it("supports mobile Tinder-style left/right swipe in BinaryDuelCard", () => {
    const onAnswer = vi.fn();
    const duel: DuelPair = {
      pair_id: "cs_001",
      target_axis: "artifice",
      a: makeFilm("tt0060959", "Daisies"),
      b: makeFilm("tt0073486", "Cuckoo's Nest"),
      step: 1,
      total: 10,
    };

    render(<BinaryDuelCard duel={duel} onAnswer={onAnswer} />);
    const stage = screen.getByTestId("duel-stage");

    fireEvent.touchStart(stage, { touches: [{ clientX: 200, clientY: 200 }] });
    fireEvent.touchEnd(stage, { changedTouches: [{ clientX: 100, clientY: 200 }] });
    expect(onAnswer).toHaveBeenCalledWith("a", []);

    fireEvent.touchStart(stage, { touches: [{ clientX: 100, clientY: 200 }] });
    fireEvent.touchEnd(stage, { changedTouches: [{ clientX: 200, clientY: 200 }] });
    expect(onAnswer).toHaveBeenCalledWith("b", []);
  });
});
