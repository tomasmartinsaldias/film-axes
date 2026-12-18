import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "@/lib/api";
import { resetCopilotStoreForTests } from "@/lib/copilotStore";
import type { CopilotAgentResponse } from "@/lib/types";
import {
  CopilotChatView,
  parseMarkdownBlocks,
  getStreamCharDelayMs,
  STREAM_CHAR_INTERVAL_MS,
} from "../CopilotChatView";

describe("CopilotChatView", () => {
  afterEach(() => {
    resetCopilotStoreForTests();
    window.sessionStorage.clear();
    window.localStorage.clear();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("renders starter prompts, sends multi-turn messages to /copilot/agent/stream, and resets cleanly", async () => {
    vi.useFakeTimers();
    const firstReply = "Te recomiendo Star Wars: Episode IV - A New Hope (1977) o Rogue One (2016).";
    const secondReply = "Si preferís algo más oscuro de esa saga, The Empire Strikes Back (1980) es ideal.";
    const spy = vi
      .spyOn(api, "copilotAgentStream")
      .mockImplementationOnce(async (_msgs, onStatus) => {
        onStatus?.("Hurgando en la base de datos...");
        return {
          reply: firstReply,
          fallback: false,
        };
      })
      .mockResolvedValueOnce({
        reply: secondReply,
        fallback: false,
      });

    render(<CopilotChatView />);

    expect(screen.getByRole("heading", { name: /^copiloto$/i })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /qué veo hoy/i })).not.toBeInTheDocument();
    expect(screen.getByText(/¿qué tenés ganas de ver hoy\?/i)).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: /sobre dobles, perseguir lo ilusorio/i }),
    );

    await act(async () => {
      await Promise.resolve();
    });
    for (let i = 0; i < firstReply.length; i += 1) {
      await act(async () => {
        vi.advanceTimersByTime(getStreamCharDelayMs(i));
      });
    }
    expect(
      screen.getByText(/Star Wars: Episode IV - A New Hope \(1977\) o Rogue One \(2016\)\./i),
    ).toBeInTheDocument();
    expect(spy).toHaveBeenNthCalledWith(
      1,
      [{ role: "user", content: "Sobre dobles, perseguir lo ilusorio, ficción y realidad" }],
      expect.any(Function),
    );

    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Algo más oscuro de esa saga" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await act(async () => {
      await Promise.resolve();
    });
    for (let i = 0; i < secondReply.length; i += 1) {
      await act(async () => {
        vi.advanceTimersByTime(getStreamCharDelayMs(i));
      });
    }
    expect(
      screen.getByText(/The Empire Strikes Back \(1980\) es ideal\./i),
    ).toBeInTheDocument();
    expect(spy).toHaveBeenNthCalledWith(
      2,
      [
        { role: "user", content: "Sobre dobles, perseguir lo ilusorio, ficción y realidad" },
        {
          role: "assistant",
          content: "Te recomiendo Star Wars: Episode IV - A New Hope (1977) o Rogue One (2016).",
        },
        { role: "user", content: "Algo más oscuro de esa saga" },
      ],
      expect.any(Function),
    );

    fireEvent.click(screen.getByRole("button", { name: /nueva charla/i }));
    expect(screen.getByText(/¿qué tenés ganas de ver hoy\?/i)).toBeInTheDocument();
  });

  it("shows fallback status when model is unavailable and surfaces API errors", async () => {
    vi.spyOn(api, "copilotAgentStream")
      .mockResolvedValueOnce({
        reply: "En este momento no puedo conectarme al modelo de lenguaje del Copiloto.",
        fallback: true,
      })
      .mockRejectedValueOnce(new api.ApiClientError(429, "rate_limited", "Esperá 30 segundos."));

    render(<CopilotChatView />);

    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Hola" } });
    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: false });

    await waitFor(() =>
      expect(
        screen.getByText(/el copiloto no pudo conectarse al modelo en este turno/i),
      ).toBeInTheDocument(),
    );

    fireEvent.change(textarea, { target: { value: "Otra" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Esperá 30 segundos."));
  });

  it("streams assistant text linearly at constant fast speed", async () => {
    expect(STREAM_CHAR_INTERVAL_MS).toBe(5);
    expect(getStreamCharDelayMs(0)).toBe(STREAM_CHAR_INTERVAL_MS);
    expect(getStreamCharDelayMs(9)).toBe(STREAM_CHAR_INTERVAL_MS);
    expect(getStreamCharDelayMs(100)).toBe(STREAM_CHAR_INTERVAL_MS);

    vi.useFakeTimers();
    const reply = "Blade Runner 2049 es una obra maestra visual";
    vi.spyOn(api, "copilotAgentStream").mockResolvedValueOnce({
      reply,
      fallback: false,
    });

    render(<CopilotChatView />);

    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Recomendame sci-fi" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await act(async () => {
      await Promise.resolve();
    });

    // Starts with cursor visible and full text not yet revealed
    expect(screen.getByTestId("copilot-stream-cursor")).toBeInTheDocument();
    expect(screen.queryByText(reply)).not.toBeInTheDocument();

    // Advance 5 chars linearly at STREAM_CHAR_INTERVAL_MS
    for (let i = 0; i < 5; i += 1) {
      await act(async () => {
        vi.advanceTimersByTime(getStreamCharDelayMs(i));
      });
    }
    expect(screen.getByText("Blade")).toBeInTheDocument();
    expect(screen.queryByText(reply)).not.toBeInTheDocument();

    // Finish remaining characters
    for (let i = 5; i < reply.length; i += 1) {
      await act(async () => {
        vi.advanceTimersByTime(getStreamCharDelayMs(i));
      });
    }

    expect(screen.getByText(reply)).toBeInTheDocument();
    expect(screen.queryByTestId("copilot-stream-cursor")).not.toBeInTheDocument();
  });

  it("reveals cited film posters progressively, renders inline links, and opens right-side detail drawer", async () => {
    vi.useFakeTimers();
    const mockFilm = {
      tconst: "tt0133093",
      title: "The Matrix",
      year: 1999,
      genres: ["Action", "Sci-Fi"],
      director_names: ["Lana Wachowski"],
      average_rating: 8.7,
      num_votes: 2000000,
      runtime_minutes: 136,
      poster_url: "https://image.tmdb.org/t/p/w500/matrix.jpg",
      m: [0.5, 0.2, 0.6, 0.1, 0.3, -0.4, 0.7] as [
        number,
        number,
        number,
        number,
        number,
        number,
        number,
      ],
    };

    vi.spyOn(api, "copilotAgentStream").mockResolvedValueOnce({
      reply: "Mirá [[film:tt0133093|The Matrix]] hoy.",
      fallback: false,
      films: { tt0133093: mockFilm },
    });
    vi.spyOn(api, "getFilmDetail").mockResolvedValueOnce({
      ...mockFilm,
      overview: "Un hacker descubre la realidad.",
      backdrop_url: null,
      image_urls: [],
      trailer_key: null,
      trailer_search_url: null,
      watch_link: null,
      providers: [],
      similar_films: [],
    });

    render(<CopilotChatView />);

    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Recomendame algo" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await act(async () => {
      await Promise.resolve();
    });

    // Before the typewriter reaches the end of "The Matrix", poster is not revealed yet
    expect(screen.queryByRole("button", { name: /ver ficha de the matrix/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/\[\[film:/)).not.toBeInTheDocument();

    // Advance through "Mirá " (5 chars) + "The Matrix" (10 chars) = 15 visible chars
    for (let i = 0; i < 15; i += 1) {
      await act(async () => {
        vi.advanceTimersByTime(getStreamCharDelayMs(i));
      });
    }

    // Inline link and right-side poster should both be present now
    const inlineLink = screen.getByRole("button", { name: "The Matrix" });
    const posterCard = screen.getByRole("button", { name: /ver ficha de the matrix \(1999\)/i });
    expect(inlineLink).toBeInTheDocument();
    expect(posterCard).toBeInTheDocument();

    // Finish remaining chars (" hoy." = 5 chars)
    for (let i = 15; i < 20; i += 1) {
      await act(async () => {
        vi.advanceTimersByTime(getStreamCharDelayMs(i));
      });
    }

    fireEvent.click(posterCard);
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByRole("dialog").parentElement?.className).toContain("justify-end");
  });

  it("mounts zero heavy blur-2xl/3xl GPU layers and isolates streaming renders from the header/form", async () => {
    vi.useFakeTimers();
    const reply = "Un texto largo para probar el aislamiento del typewriter.";
    vi.spyOn(api, "copilotAgentStream").mockResolvedValueOnce({
      reply,
      fallback: false,
    });

    const { container } = render(<CopilotChatView />);

    // Zero heavy blur-2xl / blur-3xl GPU layers in CopilotChatView
    expect(container.querySelectorAll(".blur-2xl, .blur-3xl")).toHaveLength(0);

    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Hola" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await act(async () => {
      await Promise.resolve();
    });

    const header = screen.getByRole("heading", { name: /^copiloto$/i });
    expect(header).toBeInTheDocument();

    for (let i = 0; i < reply.length; i += 1) {
      await act(async () => {
        vi.advanceTimersByTime(getStreamCharDelayMs(i));
      });
    }

    expect(screen.getByText(reply)).toBeInTheDocument();
    expect(container.querySelectorAll(".blur-2xl, .blur-3xl")).toHaveLength(0);
  });

  it("renders markdown bold, italic, and lists cleanly without stray asterisks even around film citations", async () => {
    vi.useFakeTimers();
    const mockFilm = {
      tconst: "tt0133093",
      title: "The Matrix",
      year: 1999,
      genres: ["Action", "Sci-Fi"],
      director_names: ["Lana Wachowski"],
      average_rating: 8.7,
      num_votes: 2000000,
      runtime_minutes: 136,
      poster_url: "https://image.tmdb.org/t/p/w500/matrix.jpg",
      m: [0.5, 0.2, 0.6, 0.1, 0.3, -0.4, 0.7] as [
        number,
        number,
        number,
        number,
        number,
        number,
        number,
      ],
    };

    vi.spyOn(api, "copilotAgentStream").mockResolvedValueOnce({
      reply:
        "### Opciones clave\n\n- **[[film:tt0133093|The Matrix]]**: ciencia ficción *ciberpunk*.",
      fallback: false,
      films: { tt0133093: mockFilm },
    });

    render(<CopilotChatView />);

    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Dame opciones" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await act(async () => {
      await Promise.resolve();
    });

    // Advance enough ticks for all visible characters ("Opciones clave" + "The Matrix: ciencia ficción ciberpunk.")
    for (let i = 0; i < 65; i += 1) {
      await act(async () => {
        vi.advanceTimersByTime(getStreamCharDelayMs(i));
      });
    }

    expect(screen.getByRole("heading", { name: "Opciones clave" })).toBeInTheDocument();
    const filmBtn = screen.getByRole("button", { name: "The Matrix" });
    expect(filmBtn.className).toContain("font-bold");
    expect(filmBtn.className).toContain("decoration-dotted");
    expect(screen.getByText("ciberpunk")).toHaveClass("italic");
    expect(screen.queryByText(/\*\*/)).not.toBeInTheDocument();
    expect(screen.queryByText(/###/)).not.toBeInTheDocument();
    // Leading list-item citation renders left poster and does not create a duplicate right-side gallery
    expect(screen.getAllByRole("button", { name: /ver ficha de the matrix/i })).toHaveLength(1);
    expect(screen.queryByLabelText("Películas citadas")).not.toBeInTheDocument();
  });

  it("puts list items and paragraph recommendations in one film row, each with its reason", async () => {
    vi.useFakeTimers();
    const matrix = {
      tconst: "tt0133093",
      title: "The Matrix",
      year: 1999,
      genres: ["Action", "Sci-Fi"],
      director_names: ["Lana Wachowski"],
      average_rating: 8.7,
      num_votes: 2000000,
      runtime_minutes: 136,
      poster_url: "https://image.tmdb.org/t/p/w500/matrix.jpg",
      m: [0.5, 0.2, 0.6, 0.1, 0.3, -0.4, 0.7] as [number, number, number, number, number, number, number],
    };
    const darkCity = {
      ...matrix,
      tconst: "tt0118929",
      title: "Dark City",
      year: 1998,
      poster_url: "https://image.tmdb.org/t/p/w500/darkcity.jpg",
    };

    vi.spyOn(api, "copilotAgentStream").mockResolvedValueOnce({
      reply:
        "- [[film:tt0133093|The Matrix]] — Clásico ciberpunk.\n\nSi querés algo más noir, mirá [[film:tt0118929|Dark City]].",
      fallback: false,
      films: { tt0133093: matrix, tt0118929: darkCity },
    });

    render(<CopilotChatView />);

    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Recomendame algo" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await act(async () => {
      await Promise.resolve();
    });

    for (let i = 0; i < 80; i += 1) {
      await act(async () => {
        vi.advanceTimersByTime(getStreamCharDelayMs(i));
      });
    }

    const row = screen.getByRole("list");
    const sheets = within(row).getAllByRole("listitem");
    expect(sheets).toHaveLength(2);
    expect(sheets[0]).toHaveTextContent("Clásico ciberpunk");
    expect(sheets[1]).toHaveTextContent("Si querés algo más noir");
  });


  it("persists messages in sessionStorage across reloads when boot_id matches and clears on restart", async () => {
    vi.spyOn(api, "getHealth").mockResolvedValue({
      status: "ok",
      catalog_size: 250,
      boot_id: "boot-1",
    });
    vi.spyOn(api, "copilotAgentStream").mockResolvedValueOnce({
      reply: "Probá Stalker (1979).",
      fallback: false,
    });

    const { unmount } = render(<CopilotChatView />);
    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Algo contemplativo" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await waitFor(() => {
      expect(screen.getByText(/Probá Stalker \(1979\)\./i)).toBeInTheDocument();
    });
    expect(window.sessionStorage.getItem("film-axes:copilot-chat")).toContain("boot-1");

    unmount();

    // Same boot_id -> restores conversation immediately
    render(<CopilotChatView />);
    expect(screen.getByText("Algo contemplativo")).toBeInTheDocument();
    expect(screen.getByText(/Probá Stalker \(1979\)\./i)).toBeInTheDocument();

    // Different boot_id (backend restarted) -> clears conversation
    vi.restoreAllMocks();
    vi.spyOn(api, "getHealth").mockResolvedValue({
      status: "ok",
      catalog_size: 250,
      boot_id: "boot-2",
    });
    const secondMount = render(<CopilotChatView />);
    await waitFor(() => {
      expect(window.sessionStorage.getItem("film-axes:copilot-chat")).toBeNull();
    });
    secondMount.unmount();
  });

  it("persists logged films and opens review modal from banner", async () => {
    vi.spyOn(api, "copilotAgentStream").mockResolvedValueOnce({
      reply: "Listo, anoté que la viste.",
      fallback: false,
      logged_films: [
        {
          tconst: "tt0133093",
          title: "The Matrix",
          year: 1999,
          rating: null,
          review: "Le voló la cabeza.",
          film: {
            tconst: "tt0133093",
            title: "The Matrix",
            year: 1999,
            runtime_minutes: 136,
            genres: ["Sci-Fi", "Action"],
            director_names: ["Lana Wachowski"],
            poster_url: null,
            average_rating: 8.7,
            num_votes: 2000000,
            m: [0, 0, 0, 0, 0, 0, 0],
          },
        },
      ],
    });

    render(<CopilotChatView />);
    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Ya vi The Matrix y me voló la cabeza" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await waitFor(() => {
      expect(screen.getByText(/El agente persistió que viste/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: "Ver nota" })).toBeInTheDocument();

    const storedReviews = JSON.parse(window.localStorage.getItem("film-axes:film-reviews") || "{}");
    expect(storedReviews.tt0133093[0].review).toBe("Le voló la cabeza.");

    fireEvent.click(screen.getByRole("button", { name: "Ver nota" }));
    expect(screen.getByRole("dialog", { name: /Registro de The Matrix/i })).toBeInTheDocument();
    expect(screen.getByText(/Le voló la cabeza/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Cerrar reseña" }));
    fireEvent.click(screen.getByRole("button", { name: "Deshacer" }));

    expect(screen.queryByText(/El agente persistió que viste/i)).not.toBeInTheDocument();
    expect(window.localStorage.getItem("film-axes:film-reviews")).toBeNull();
  });

  it("completes in-flight request while unmounted and shows response when returning", async () => {
    let resolveStream!: (value: CopilotAgentResponse) => void;
    const streamPromise = new Promise<CopilotAgentResponse>((resolve) => {
      resolveStream = resolve;
    });
    vi.spyOn(api, "copilotAgentStream").mockReturnValueOnce(streamPromise);

    const { unmount } = render(<CopilotChatView />);
    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Recomendame algo noir" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    expect(screen.getByText(/escribiendo\.\.\./i)).toBeInTheDocument();

    // Simulate navigating away to another page while request is in flight
    unmount();

    await act(async () => {
      resolveStream({
        reply: "Te recomiendo Chinatown (1974) para ese clima noir.",
        fallback: false,
      });
      await streamPromise;
    });

    const stored = JSON.parse(window.sessionStorage.getItem("film-axes:copilot-chat") || "{}");
    expect(stored.messages).toHaveLength(2);
    expect(stored.messages[1].content).toContain("Chinatown (1974)");

    // Simulate returning to /copiloto
    render(<CopilotChatView />);
    expect(
      screen.getByText(/Te recomiendo Chinatown \(1974\) para ese clima noir\./i),
    ).toBeInTheDocument();
  });

  it("preserves live in-flight status when returning before completion and updates on resolve", async () => {
    let resolveStream!: (value: CopilotAgentResponse) => void;
    let capturedOnStatus: ((msg: string) => void) | undefined;
    const streamPromise = new Promise<CopilotAgentResponse>((resolve) => {
      resolveStream = resolve;
    });
    vi.spyOn(api, "copilotAgentStream").mockImplementationOnce(async (_msgs, onStatus) => {
      capturedOnStatus = onStatus;
      return streamPromise;
    });

    const { unmount } = render(<CopilotChatView />);
    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Algo de sci-fi" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    unmount();
    capturedOnStatus?.("Buscando en el catálogo...");

    // Return to /copiloto while request is still in flight
    render(<CopilotChatView />);
    expect(screen.getByText("Buscando en el catálogo...")).toBeInTheDocument();

    await act(async () => {
      resolveStream({
        reply: "Probá con Blade Runner 2049.",
        fallback: false,
      });
      await streamPromise;
    });

    await waitFor(() =>
      expect(screen.getByText(/Probá con Blade Runner 2049\./i)).toBeInTheDocument(),
    );
  });

  it("shows centered Lette metamorphosis loader (worm eating data -> butterfly) while busy and hides on resolve", async () => {
    let resolveStream!: (value: CopilotAgentResponse) => void;
    const streamPromise = new Promise<CopilotAgentResponse>((resolve) => {
      resolveStream = resolve;
    });
    vi.spyOn(api, "copilotAgentStream").mockImplementationOnce(async () => streamPromise);

    render(<CopilotChatView />);
    const textarea = screen.getByLabelText("Mensaje para el Copiloto");
    fireEvent.change(textarea, { target: { value: "Busco algo de suspenso" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    const loader = screen.getByTestId("lette-metamorphosis-loader");
    expect(loader).toBeInTheDocument();
    expect(loader).toHaveClass("fixed", "inset-0");
    expect(loader.querySelector(".lette-loader-worm")).toBeInTheDocument();
    expect(loader.querySelector(".lette-loader-bit-1")).toBeInTheDocument();
    expect(loader.querySelector(".lette-loader-butterfly")).toBeInTheDocument();

    await act(async () => {
      resolveStream({
        reply: "Probá con Zodiac (2007).",
        fallback: false,
      });
      await streamPromise;
    });

    await waitFor(() =>
      expect(screen.queryByTestId("lette-metamorphosis-loader")).not.toBeInTheDocument(),
    );
  });

  it("keeps list items without a film when the list has a film carousel", async () => {
    vi.spyOn(api, "copilotAgentStream").mockResolvedValueOnce({
      reply: "- [[film:tt0133093|The Matrix]] — Clásico ciberpunk.\n- Si querés algo corto, avisame.",
      fallback: false,
      films: {
        tt0133093: {
          tconst: "tt0133093",
          title: "The Matrix",
          year: 1999,
          genres: ["Action"],
          director_names: ["Lana Wachowski"],
          average_rating: 8.7,
          num_votes: 2000000,
          runtime_minutes: 136,
          poster_url: null,
          m: [0, 0, 0, 0, 0, 0, 0],
        },
      },
    });

    render(<CopilotChatView />);
    fireEvent.change(screen.getByLabelText("Mensaje para el Copiloto"), {
      target: { value: "Recomendame algo" },
    });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    expect(await screen.findByText(/Si querés algo corto, avisame\./, {}, { timeout: 4000 })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /ver ficha de the matrix \(1999\)/i })).toBeInTheDocument();
  });

  it("keeps one list across blank lines and indented reasons", () => {
    const blocks = parseMarkdownBlocks("- Her\n\n  Un porqué.\n\n- Moon\n\n¿Seguimos?");
    expect(blocks.map((b) => b.kind)).toEqual(["ul", "paragraph"]);
    expect(blocks[0].kind === "ul" && blocks[0].items.length).toBe(2);
    expect(JSON.stringify(blocks[0])).toContain("Un porqué.");
  });

  it.each([
    ["a film cited only in a heading", "### [[film:tt0133093|The Matrix]]\n\nClásico ciberpunk.", "Clásico ciberpunk"],
    ["a paragraph naming a reference", "[[film:tt0133093|The Matrix]] va en la línea de [[film:tt0118929|Dark City]].", "va en la línea de Dark City"],
    ["an intro naming a reference", "Como te gustó [[film:tt0118929|Dark City]], va esta:\n\n[[film:tt0133093|The Matrix]] es ciberpunk.", "es ciberpunk"],
  ])("builds one sheet with its reason for %s", async (_name, reply, reason) => {
    const film = (tconst: string, title: string) => ({
      tconst,
      title,
      year: 1999,
      genres: ["Action"],
      director_names: [],
      average_rating: 8,
      num_votes: 1000,
      runtime_minutes: 120,
      poster_url: null,
      m: [0, 0, 0, 0, 0, 0, 0] as [number, number, number, number, number, number, number],
    });
    vi.spyOn(api, "copilotAgentStream").mockResolvedValueOnce({
      reply,
      fallback: false,
      films: { tt0133093: film("tt0133093", "The Matrix"), tt0118929: film("tt0118929", "Dark City") },
    });

    render(<CopilotChatView />);
    fireEvent.change(screen.getByLabelText("Mensaje para el Copiloto"), { target: { value: "Algo" } });
    fireEvent.click(screen.getByRole("button", { name: /enviar mensaje/i }));

    await waitFor(() => {
      const sheets = within(screen.getByRole("list")).getAllByRole("listitem");
      expect(sheets).toHaveLength(1);
      expect(sheets[0]).toHaveTextContent(reason);
    });
    expect(screen.getByRole("button", { name: /ver ficha de the matrix/i })).toBeInTheDocument();
  });
});
