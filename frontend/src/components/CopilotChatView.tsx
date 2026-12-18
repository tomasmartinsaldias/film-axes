"use client";

import { ArrowUpRight, Loader2, Mic, RotateCcw, Send, Square, Star, X } from "lucide-react";
import { Fragment, memo, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import {
  clearCopilotStreamingIndex,
  getCopilotStoreState,
  hydrateCopilotStore,
  resetCopilotChat,
  sendCopilotMessage,
  setCopilotError,
  subscribeCopilotStore,
  undoCopilotLoggedFilm,
} from "@/lib/copilotStore";
import { CopilotLiveVoiceClient } from "@/lib/liveAudio";
import {
  AXES,
  type AxisMeta,
  type CopilotAgentMessage,
  type FilmCard,
  type LoggedFilmEntry,
  type RecommendationCard,
} from "@/lib/types";
import { FilmDetailModal } from "./FilmDetailModal";
import { ButterflyDraft } from "./ButterflyDraft";
import { FilmPoster } from "./FilmPoster";
import { LetteMascot } from "./LetteMascot";

const STARTER_PROMPTS = [
  "Busco una película de Star Wars para ver hoy",
  "Recomendame un thriller psicológico atrapante",
  "Quiero una comedia inteligente de los 90",
  "Algo parecido a Blade Runner pero más íntimo",
];

export const STREAM_CHAR_INTERVAL_MS = 5;

const DEFAULT_AXES_META: AxisMeta[] = [
  { key: "artifice", pos_label: "Artificio / Formalismo", neg_label: "Naturalismo Observacional" },
  { key: "myth", pos_label: "Gravedad Mítica / Trascendencia", neg_label: "Materialismo / Escepticismo" },
  { key: "traction", pos_label: "Ingeniería / Tracción Narrativa", neg_label: "Deriva / Atmósfera" },
  { key: "opacity", pos_label: "Sugerencia / Opacidad", neg_label: "Claridad / Dialéctica Explícita" },
  { key: "catharsis", pos_label: "Catarsis / Pulso Emocional", neg_label: "Contención / Lucidez Analítica" },
  { key: "ludic", pos_label: "Lúdico / Irónico", neg_label: "Solemnidad / Gravedad" },
  { key: "epic", pos_label: "Escala Épica / Espectáculo", neg_label: "Escala Íntima / Cámara" },
];

type InlineStyle = {
  bold?: boolean;
  italic?: boolean;
};

type InlineToken =
  | { kind: "text"; text: string; bold?: boolean; italic?: boolean; code?: boolean }
  | { kind: "film"; tconst: string; label: string; film?: FilmCard; bold?: boolean; italic?: boolean };

type MarkdownBlock =
  | { kind: "heading"; level: 1 | 2 | 3; tokens: InlineToken[] }
  | { kind: "paragraph"; tokens: InlineToken[] }
  | { kind: "ul"; items: InlineToken[][] }
  | { kind: "ol"; items: { num: string; tokens: InlineToken[] }[] };

const INLINE_MD_RE =
  /(\[\[film:(tt\d{5,10})\|([^\[\]|]+?)\]\]|\*\*([^*]+?)\*\*|\*(?!\s)([^*]+?)(?<!\s)\*|`([^`]+?)`)/gi;

function parseInlineMarkdown(
  text: string,
  films?: Record<string, FilmCard>,
  style: InlineStyle = {},
): InlineToken[] {
  const tokens: InlineToken[] = [];
  const re = new RegExp(INLINE_MD_RE.source, "gi");
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = re.exec(text)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ kind: "text", text: text.slice(lastIndex, match.index), ...style });
    }

    if (match[2] && match[3]) {
      const rawTconst = match[2];
      const tconst = rawTconst.toLowerCase();
      const label = match[3].trim();
      const film = films?.[tconst] ?? films?.[rawTconst];
      tokens.push({ kind: "film", tconst, label, film, ...style });
    } else if (match[4]) {
      tokens.push(...parseInlineMarkdown(match[4], films, { ...style, bold: true }));
    } else if (match[5]) {
      tokens.push(...parseInlineMarkdown(match[5], films, { ...style, italic: true }));
    } else if (match[6]) {
      tokens.push({ kind: "text", text: match[6], code: true, ...style });
    }

    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < text.length) {
    tokens.push({ kind: "text", text: text.slice(lastIndex), ...style });
  }
  return tokens;
}

export function parseMarkdownBlocks(
  content: string,
  films?: Record<string, FilmCard>,
): MarkdownBlock[] {
  const lines = content.split(/\r?\n/);
  const blocks: MarkdownBlock[] = [];
  let paraLines: string[] = [];
  let ulItems: InlineToken[][] = [];
  let olItems: { num: string; tokens: InlineToken[] }[] = [];

  const flushPara = () => {
    if (paraLines.length > 0) {
      blocks.push({ kind: "paragraph", tokens: parseInlineMarkdown(paraLines.join("\n"), films) });
      paraLines = [];
    }
  };
  const flushUl = () => {
    if (ulItems.length > 0) {
      blocks.push({ kind: "ul", items: ulItems });
      ulItems = [];
    }
  };
  const flushOl = () => {
    if (olItems.length > 0) {
      blocks.push({ kind: "ol", items: olItems });
      olItems = [];
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      flushPara();
      flushUl();
      flushOl();
      continue;
    }

    const headingMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      flushPara();
      flushUl();
      flushOl();
      blocks.push({
        kind: "heading",
        level: headingMatch[1].length as 1 | 2 | 3,
        tokens: parseInlineMarkdown(headingMatch[2], films),
      });
      continue;
    }

    const ulMatch = /^\s*[-*]\s+(.+)$/.exec(line);
    if (ulMatch) {
      flushPara();
      flushOl();
      ulItems.push(parseInlineMarkdown(ulMatch[1], films));
      continue;
    }

    const olMatch = /^\s*(\d+)\.\s+(.+)$/.exec(line);
    if (olMatch) {
      flushPara();
      flushUl();
      olItems.push({ num: olMatch[1], tokens: parseInlineMarkdown(olMatch[2], films) });
      continue;
    }

    flushUl();
    flushOl();
    paraLines.push(line);
  }

  flushPara();
  flushUl();
  flushOl();
  return blocks;
}

export function getPosterGalleryLayout(count: number, isLongMessage: boolean): string {
  const placement = isLongMessage ? "lg:sticky lg:top-24" : "lg:self-center";
  if (count <= 1) {
    return `grid grid-cols-1 max-w-[210px] gap-4 ${placement}`;
  }
  if (count === 2) {
    return `grid grid-cols-2 max-w-[400px] gap-4 lg:gap-5 ${placement}`;
  }
  if (count === 3) {
    return `grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-1 lg:max-w-[165px] lg:gap-4 ${placement}`;
  }
  if (count === 4) {
    return `grid grid-cols-2 max-w-[420px] gap-4 lg:gap-5 ${placement}`;
  }
  return `grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-2 lg:gap-5 xl:grid-cols-3 ${placement}`;
}

function hasRightGalleryCitations(blocks: MarkdownBlock[]): boolean {
  for (const block of blocks) {
    if (block.kind === "heading" || block.kind === "paragraph") {
      if (block.tokens.some((tok) => tok.kind === "film" && Boolean(tok.film))) {
        return true;
      }
    } else if (block.kind === "ul") {
      for (const item of block.items) {
        if (item.some((tok, idx) => idx > 0 && tok.kind === "film" && Boolean(tok.film))) {
          return true;
        }
      }
    } else {
      for (const item of block.items) {
        if (item.tokens.some((tok, idx) => idx > 0 && tok.kind === "film" && Boolean(tok.film))) {
          return true;
        }
      }
    }
  }
  return false;
}

function getTokensVisibleCharCount(tokens: InlineToken[]): number {
  return tokens.reduce(
    (sum, tok) => sum + Array.from(tok.kind === "text" ? tok.text : tok.label).length,
    0,
  );
}

function getBlocksVisibleCharCount(blocks: MarkdownBlock[]): number {
  let total = 0;
  for (const block of blocks) {
    if (block.kind === "heading" || block.kind === "paragraph") {
      total += getTokensVisibleCharCount(block.tokens);
    } else if (block.kind === "ul") {
      for (const item of block.items) total += getTokensVisibleCharCount(item);
    } else {
      for (const item of block.items) total += getTokensVisibleCharCount(item.tokens);
    }
  }
  return total;
}

function buildChatRecommendationCard(film: FilmCard): RecommendationCard {
  const contributions: Record<string, number> = {};
  AXES.forEach((key) => {
    contributions[key] = 0;
  });
  return {
    film,
    score: 0,
    explanation: {
      contributions,
      anchors: [],
      consensus_deviation: false,
      contrasts: [],
      release: null,
    },
  };
}

export function getStreamCharDelayMs(_charIndex: number): number {
  return STREAM_CHAR_INTERVAL_MS;
}

const GEL_VARS = ["--gel-amber", "--gel-sky", "--gel-magenta", "--gel-green", "--gel-congo"] as const;

/** Lámina del carrusel: póster grande con una gelatina que se desliza al entrar en foco. */
function FilmSheet({
  film,
  index,
  onSelect,
  children,
}: {
  film: FilmCard;
  index: number;
  onSelect: (film: FilmCard) => void;
  children: React.ReactNode;
}) {
  return (
    <li className="film-sheet w-[15.5rem] shrink-0 sm:w-[18rem]">
      <button
        type="button"
        onClick={() => onSelect(film)}
        aria-label={`Ver ficha de ${film.title} (${film.year})`}
        className="animate-poster-in group relative block w-full cursor-pointer overflow-hidden focus-visible:outline-offset-4"
        style={{ borderRadius: "var(--radius-sm)" }}
      >
        <FilmPoster film={film} resolution="w780" className="w-full" />
        <span
          aria-hidden="true"
          className="gel"
          style={{ backgroundColor: `var(${GEL_VARS[index % GEL_VARS.length]})` }}
        />
      </button>
      <div className="mt-3 text-[15px] leading-[1.65] text-[var(--color-text)]">{children}</div>
    </li>
  );
}

interface UserMessageProps {
  content: string;
}

const UserMessage = memo(function UserMessage({ content }: UserMessageProps) {
  return (
    <article className="animate-script-cue ml-auto max-w-[52ch]">
      <span className="sr-only">Vos:</span>
      <p
        className="border-2 px-4 py-3 text-[16px] leading-[1.6] whitespace-pre-wrap text-[var(--color-text)]"
        style={{ borderColor: "var(--color-border-strong)", borderRadius: "var(--radius-sm)" }}
      >
        {content}
      </p>
    </article>
  );
});

interface AssistantMessageProps {
  msgIndex: number;
  msg: CopilotAgentMessage;
  isStreaming: boolean;
  onStreamingDone: (idx: number) => void;
  onSelectFilm: (film: FilmCard) => void;
  onOpenReview: (entry: LoggedFilmEntry) => void;
  onUndoLoggedFilm: (msgIndex: number, tconst: string, loggedAt?: string | null) => void;
  onScrollProgress: () => void;
}

const AssistantMessage = memo(function AssistantMessage({
  msgIndex,
  msg,
  isStreaming,
  onStreamingDone,
  onSelectFilm,
  onOpenReview,
  onUndoLoggedFilm,
  onScrollProgress,
}: AssistantMessageProps) {
  const blocks = useMemo(
    () => parseMarkdownBlocks(msg.content, msg.films),
    [msg.content, msg.films],
  );
  const totalChars = useMemo(() => getBlocksVisibleCharCount(blocks), [blocks]);
  const [visibleCharCount, setVisibleCharCount] = useState(0);

  useEffect(() => {
    if (!isStreaming) return;
    if (visibleCharCount >= totalChars) {
      onStreamingDone(msgIndex);
      return;
    }

    if (visibleCharCount > 0 && visibleCharCount % 48 === 0) {
      onScrollProgress();
    }

    const delayMs = getStreamCharDelayMs(visibleCharCount);
    const timer = window.setTimeout(() => {
      setVisibleCharCount((prev) => prev + 1);
    }, delayMs);

    return () => window.clearTimeout(timer);
  }, [isStreaming, visibleCharCount, totalChars, msgIndex, onStreamingDone, onScrollProgress]);

  const visibleLimit = isStreaming ? visibleCharCount : Number.POSITIVE_INFINITY;
  const hasAnyCitations = useMemo(() => hasRightGalleryCitations(blocks), [blocks]);
  const revealedFilms: FilmCard[] = [];
  const seenFilmIds = new Set<string>();
  let charOffset = 0;

  const renderTokens = (
    tokens: InlineToken[],
    keyPrefix: string,
    allowLeadFilm = false,
  ) => {
    let anyRendered = false;
    let leadFilm: FilmCard | null = null;

    const nodes = tokens.map((tok, tokIdx) => {
      const tokText = tok.kind === "text" ? tok.text : tok.label;
      const tokChars = Array.from(tokText);
      const tokLen = tokChars.length;
      const startOffset = charOffset;
      charOffset += tokLen;

      if (startOffset >= visibleLimit) {
        return null;
      }

      anyRendered = true;
      const take = Math.max(0, Math.min(tokLen, visibleLimit - startOffset));
      const partialText = tokChars.slice(0, take).join("");
      const styleClass = `${tok.bold ? "font-bold text-[var(--color-text)]" : ""} ${
        tok.italic ? "italic" : ""
      }`.trim();

      if (tok.kind === "film" && take >= tokLen && tok.film) {
        const isLeadItemFilm = allowLeadFilm && tokIdx === 0;
        if (isLeadItemFilm) {
          leadFilm = tok.film;
        } else if (!seenFilmIds.has(tok.film.tconst)) {
          seenFilmIds.add(tok.film.tconst);
          revealedFilms.push(tok.film);
        }
        const citedFilm = tok.film;
        return (
          <button
            key={`${keyPrefix}-${tokIdx}`}
            type="button"
            onClick={() => onSelectFilm(citedFilm)}
            className={`inline cursor-pointer font-bold text-[var(--color-text)] underline underline-offset-4 transition-colors duration-150 hover:text-[var(--ink-congo)] ${
              isLeadItemFilm ? "decoration-dotted decoration-2" : "decoration-1"
            } ${styleClass}`}
          >
            {partialText}
          </button>
        );
      }

      if (tok.kind === "text" && tok.code) {
        return (
          <code
            key={`${keyPrefix}-${tokIdx}`}
            className={`rounded-xs bg-[var(--color-surface-raised)] px-1.5 py-0.5 text-[13px] ${styleClass}`}
          >
            {partialText}
          </code>
        );
      }

      if (tok.bold || tok.italic) {
        return (
          <span key={`${keyPrefix}-${tokIdx}`} className={styleClass}>
            {partialText}
          </span>
        );
      }

      return <Fragment key={`${keyPrefix}-${tokIdx}`}>{partialText}</Fragment>;
    });

    return { nodes, anyRendered, leadFilm: leadFilm as FilmCard | null };
  };

  const renderedBlocks = blocks
    .map((block, bIdx) => {
      if (block.kind === "heading") {
        const { nodes, anyRendered } = renderTokens(block.tokens, `${msgIndex}-h-${bIdx}`);
        if (!anyRendered) return null;
        return {
          key: `${msgIndex}-h-${bIdx}`,
          render: (cursor: React.ReactNode) => (
            <h3
              key={`${msgIndex}-h-${bIdx}`}
              className="mt-4 mb-1 text-[20px] leading-tight font-extrabold text-[var(--color-text)]" style={{ fontStretch: "75%" }}
            >
              {nodes}
              {cursor}
            </h3>
          ),
        };
      }

      if (block.kind === "paragraph") {
        const { nodes, anyRendered } = renderTokens(block.tokens, `${msgIndex}-p-${bIdx}`);
        if (!anyRendered) return null;
        return {
          key: `${msgIndex}-p-${bIdx}`,
          render: (cursor: React.ReactNode) => (
            <p
              key={`${msgIndex}-p-${bIdx}`}
              className="max-w-[64ch] text-[16px] leading-[1.7] whitespace-pre-wrap text-[var(--color-text)]"
            >
              {nodes}
              {cursor}
            </p>
          ),
        };
      }

      if (block.kind === "ul") {
        const renderedItems = block.items
          .map((item, iIdx) => {
            const { nodes, anyRendered, leadFilm } = renderTokens(
              item,
              `${msgIndex}-ul-${bIdx}-${iIdx}`,
              true,
            );
            return anyRendered ? { key: `${msgIndex}-ul-${bIdx}-${iIdx}`, nodes, leadFilm } : null;
          })
          .filter((x): x is NonNullable<typeof x> => x !== null);
        if (renderedItems.length === 0) return null;
        const hasLeadPosters = renderedItems.some((item) => item.leadFilm !== null);
        return {
          key: `${msgIndex}-ul-${bIdx}`,
          render: (cursor: React.ReactNode) =>
            hasLeadPosters ? (
              <ul
                key={`${msgIndex}-ul-${bIdx}`}
                className="film-track -mx-5 my-4 flex gap-5 overflow-x-auto px-5 pb-3 sm:-mx-8 sm:px-8"
              >
                {renderedItems.map((item, idx) =>
                  item.leadFilm ? (
                    <FilmSheet key={item.key} film={item.leadFilm} index={idx} onSelect={onSelectFilm}>
                      {item.nodes}
                      {idx === renderedItems.length - 1 ? cursor : null}
                    </FilmSheet>
                  ) : null,
                )}
              </ul>
            ) : (
              <ul
                key={`${msgIndex}-ul-${bIdx}`}
                className="space-y-1.5 text-[16px] leading-[1.7] text-[var(--color-text)]"
              >
                {renderedItems.map((item, idx) => (
                  <li key={item.key} className="flex items-start gap-3">
                    <span aria-hidden="true" className="mt-[0.7em] h-[2px] w-3 shrink-0 bg-[var(--color-text)]" />
                    <span className="min-w-0 flex-1">
                      {item.nodes}
                      {idx === renderedItems.length - 1 ? cursor : null}
                    </span>
                  </li>
                ))}
              </ul>
            ),
        };
      }

      const renderedItems = block.items
        .map((item, iIdx) => {
          const { nodes, anyRendered, leadFilm } = renderTokens(
            item.tokens,
            `${msgIndex}-ol-${bIdx}-${iIdx}`,
            true,
          );
          return anyRendered
            ? { key: `${msgIndex}-ol-${bIdx}-${iIdx}`, num: item.num, nodes, leadFilm }
            : null;
        })
        .filter((x): x is NonNullable<typeof x> => x !== null);
      if (renderedItems.length === 0) return null;
      const hasLeadPosters = renderedItems.some((item) => item.leadFilm !== null);
      return {
        key: `${msgIndex}-ol-${bIdx}`,
        render: (cursor: React.ReactNode) =>
          hasLeadPosters ? (
            <ol
              key={`${msgIndex}-ol-${bIdx}`}
              className="film-track -mx-5 my-4 flex gap-5 overflow-x-auto px-5 pb-3 sm:-mx-8 sm:px-8"
            >
              {renderedItems.map((item, idx) =>
                item.leadFilm ? (
                  <FilmSheet key={item.key} film={item.leadFilm} index={idx} onSelect={onSelectFilm}>
                    {item.nodes}
                    {idx === renderedItems.length - 1 ? cursor : null}
                  </FilmSheet>
                ) : null,
              )}
            </ol>
          ) : (
            <ol
              key={`${msgIndex}-ol-${bIdx}`}
              className="space-y-1.5 text-[16px] leading-[1.7] text-[var(--color-text)]"
            >
              {renderedItems.map((item, idx) => (
                <li key={item.key} className="flex items-start gap-3">
                  <span className="font-bold tabular-nums">{item.num}.</span>
                  <span className="min-w-0 flex-1">
                    {item.nodes}
                    {idx === renderedItems.length - 1 ? cursor : null}
                  </span>
                </li>
              ))}
            </ol>
          ),
      };
    })
    .filter((b): b is NonNullable<typeof b> => b !== null);

  const cursorNode = isStreaming ? (
    <span
      aria-hidden="true"
      data-testid="copilot-stream-cursor"
      className="ml-0.5 inline-block h-[1em] w-[2px] translate-y-[0.12em] animate-pulse bg-[var(--color-text)]"
    />
  ) : null;

  return (
    <article
      className={`animate-script-cue text-left ${
        hasAnyCitations
          ? "grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-start lg:gap-10"
          : ""
      }`}
    >
      <div className="min-w-0">
        <span className="sr-only">Copiloto:</span>
        {msg.loggedFilms && msg.loggedFilms.length > 0 && (
          <div className="mb-3 space-y-1.5 rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-surface-raised)] px-3.5 py-2.5 text-sm text-[var(--color-text)]">
            {msg.loggedFilms.map((entry) => (
              <div key={entry.tconst} className="flex flex-wrap items-center gap-x-1.5 gap-y-1">
                <span>
                  El agente guardó tu reseña de{" "}
                  <strong className="font-semibold">{entry.title}</strong>,
                </span>
                <button
                  type="button"
                  onClick={() => onOpenReview(entry)}
                  className="cursor-pointer font-semibold text-[var(--ink-congo)] underline underline-offset-4 transition-colors hover:text-[var(--color-text)]"
                >
                  Ver Reseña
                </button>
                <span aria-hidden="true" className="text-[var(--color-text-muted)]">·</span>
                <button
                  type="button"
                  onClick={() => onUndoLoggedFilm(msgIndex, entry.tconst, entry.logged_at)}
                  className="cursor-pointer font-medium text-[var(--color-text-muted)] underline decoration-[var(--color-border)] underline-offset-4 transition-colors hover:text-[var(--color-text)] "
                >
                  Deshacer
                </button>
              </div>
            ))}
          </div>
        )}
        <div className="space-y-3">
          {renderedBlocks.length > 0
            ? renderedBlocks.map((block, idx) =>
                block.render(idx === renderedBlocks.length - 1 ? cursorNode : null),
              )
            : cursorNode && <p className="text-[15px] leading-[1.8]">{cursorNode}</p>}
        </div>
      </div>

      {hasAnyCitations && (
        <aside
          aria-label="Películas citadas"
          className={getPosterGalleryLayout(
            revealedFilms.length,
            totalChars >= 340 || blocks.length >= 4,
          )}
        >
          {revealedFilms.map((film) => (
            <button
              key={film.tconst}
              type="button"
              onClick={() => onSelectFilm(film)}
              aria-label={`Ver ficha de ${film.title} (${film.year})`}
              className="animate-poster-in group flex cursor-pointer flex-col text-left focus-visible:outline-none"
            >
              <FilmPoster
                film={film}
                className="w-full shadow-md transition-transform duration-200 group-hover:-translate-y-0.5"
              />
              <span className="mt-2 line-clamp-2 text-xs leading-snug font-semibold text-[var(--color-text)] transition-colors group-hover:text-[var(--ink-congo)]">
                {film.title}
              </span>
              <span className="mt-0.5 text-[11px] text-[var(--color-text-muted)]">
                {film.year}
              </span>
            </button>
          ))}
        </aside>
      )}
    </article>
  );
});

function FilmReviewModal({
  entry,
  onClose,
}: {
  entry: LoggedFilmEntry;
  onClose: () => void;
}) {
  useEffect(() => {
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [onClose]);

  const fullStars = Math.floor(entry.rating);
  const hasHalfStar = entry.rating - fullStars >= 0.5;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Reseña de ${entry.title}`}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs sm:p-6"
      onClick={onClose}
    >
      <div
        className="relative w-full max-w-2xl overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-surface)] p-5 text-[var(--color-text)] shadow-2xl sm:p-6"
        onClick={(e) => e.stopPropagation()}
      >
        <button
          type="button"
          onClick={onClose}
          aria-label="Cerrar reseña"
          className="absolute top-4 right-4 cursor-pointer rounded-[var(--radius-sm)] p-1.5 text-[var(--color-text-muted)] transition-colors hover:bg-[var(--color-surface-raised)] hover:text-[var(--color-text)] "
        >
          <X className="h-4 w-4" />
        </button>

        <div className="flex flex-col gap-5 sm:flex-row sm:items-stretch sm:gap-6">
          {entry.film && (
            <div className="mx-auto w-32 shrink-0 sm:mx-0 sm:w-36">
              <FilmPoster film={entry.film} compact className="shadow-md" />
            </div>
          )}

          <div className="flex min-w-0 flex-1 flex-col justify-between">
            <div className="pr-8">
              <h3
                className="text-xl leading-tight font-semibold tracking-tight text-[var(--color-text)] sm:text-2xl"
                style={{ fontFamily: "var(--font-display)" }}
              >
                {entry.title}
                {entry.year ? (
                  <span
                    className="ml-2 text-sm font-normal tabular-nums text-[var(--color-text-muted)]"
                    style={{ fontFamily: "var(--font-mono)" }}
                  >
                    ({entry.year})
                  </span>
                ) : null}
              </h3>

              <div
                className="mt-3 flex items-center gap-1.5"
                aria-label={`${entry.rating} de 5 estrellas`}
              >
                {[0, 1, 2, 3, 4].map((idx) => {
                  const isFull = idx < fullStars;
                  const isHalf = !isFull && hasHalfStar && idx === fullStars;
                  return (
                    <span key={idx} className="relative inline-flex h-4 w-4 shrink-0">
                      <Star className="h-4 w-4 text-[var(--color-border)]" />
                      {isFull && (
                        <Star className="absolute inset-0 h-4 w-4 fill-[var(--gel-amber)] text-[var(--color-text)]" />
                      )}
                      {isHalf && (
                        <span className="absolute inset-0 w-1/2 overflow-hidden">
                          <Star className="h-4 w-4 fill-[var(--gel-amber)] text-[var(--color-text)]" />
                        </span>
                      )}
                    </span>
                  );
                })}
                <span
                  className="ml-2 text-xs font-medium tabular-nums text-[var(--color-text-muted)]"
                  style={{ fontFamily: "var(--font-mono)" }}
                >
                  {entry.rating} / 5
                </span>
                {entry.logged_at && (
                  <span className="ml-auto text-[11px] text-[var(--color-text-muted)]">
                    {new Date(entry.logged_at).toLocaleDateString("es-AR", {
                      day: "numeric",
                      month: "short",
                      year: "numeric",
                    })}
                  </span>
                )}
              </div>
            </div>

            <div className="mt-4 flex flex-1 items-center border-t border-[var(--color-border)] pt-4 text-[15px] leading-relaxed text-[var(--color-text)]">
              {entry.review ? (
                <p className="max-w-[65ch] whitespace-pre-wrap">{entry.review}</p>
              ) : (
                <p className="italic text-[var(--color-text-muted)]">
                  Sin reseña escrita.
                </p>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export function CopilotChatView() {
  const {
    messages,
    busy,
    statusText,
    errorMsg,
    fallbackActive,
    streamingMsgIndex,
  } = useSyncExternalStore(
    subscribeCopilotStore,
    getCopilotStoreState,
    getCopilotStoreState,
  );
  const [draft, setDraft] = useState("");
  const [selectedCard, setSelectedCard] = useState<RecommendationCard | null>(null);
  const [reviewModalEntry, setReviewModalEntry] = useState<LoggedFilmEntry | null>(null);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const liveClientRef = useRef<CopilotLiveVoiceClient | null>(null);
  const draftBeforeVoiceRef = useRef("");

  useEffect(() => {
    hydrateCopilotStore();
    return () => {
      liveClientRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (typeof bottomRef.current?.scrollIntoView === "function") {
      bottomRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, busy]);

  const handleStreamingDone = useCallback((idx: number) => {
    clearCopilotStreamingIndex(idx);
  }, []);

  const handleSelectFilm = useCallback((film: FilmCard) => {
    setSelectedCard(buildChatRecommendationCard(film));
  }, []);

  const handleUndoLoggedFilm = useCallback(
    (msgIndex: number, tconst: string, loggedAt?: string | null) => {
      undoCopilotLoggedFilm(msgIndex, tconst, loggedAt);
      setReviewModalEntry((prev) =>
        prev?.tconst === tconst && (!loggedAt || prev.logged_at === loggedAt) ? null : prev,
      );
    },
    [],
  );

  const handleScrollProgress = useCallback(() => {
    if (typeof bottomRef.current?.scrollIntoView === "function") {
      bottomRef.current.scrollIntoView({ behavior: "auto" });
    }
  }, []);

  const sendMessage = async (rawText: string) => {
    const clean = rawText.trim();
    if (!clean || busy) return;

    setDraft("");
    await sendCopilotMessage(clean);
    inputRef.current?.focus();
  };

  const handleReset = () => {
    if (busy || recording) return;
    setSelectedCard(null);
    resetCopilotChat();
    setDraft("");
    inputRef.current?.focus();
  };

  const handleToggleVoice = async () => {
    if (recording) {
      const client = liveClientRef.current;
      liveClientRef.current = null;
      setRecording(false);
      setAudioLevel(0);
      if (!client) return;

      setTranscribing(true);
      try {
        const result = await client.stop();
        if (result.transcript) {
          const base = draftBeforeVoiceRef.current.trim();
          setDraft(base ? `${base} ${result.transcript}` : result.transcript);
        }
        inputRef.current?.focus();
      } catch (err) {
        setCopilotError(
          err instanceof Error
            ? err.message
            : "No pudimos transcribir el audio con el Copiloto.",
        );
      } finally {
        setTranscribing(false);
      }
      return;
    }

    if (busy || transcribing) return;
    const client = new CopilotLiveVoiceClient();
    liveClientRef.current = client;
    draftBeforeVoiceRef.current = draft;
    setCopilotError(null);

    try {
      await client.start(messages, "live", {
        onTranscript: (text) => {
          const clean = text.trim();
          if (!clean) return;
          const base = draftBeforeVoiceRef.current.trim();
          setDraft(base ? `${base} ${clean}` : clean);
        },
        onAudioLevel: (lvl) => setAudioLevel(lvl),
      });
      setRecording(true);
    } catch (err) {
      client.abort();
      liveClientRef.current = null;
      setRecording(false);
      setAudioLevel(0);
      setCopilotError(
        err instanceof Error
          ? err.message
          : "No pudimos iniciar el micrófono.",
      );
    }
  };

  return (
    <div className="relative flex min-w-0 flex-1">
      <LetteMascot active={recording} audioLevel={audioLevel} />

      <main
        className={`relative z-10 mx-auto flex min-h-screen w-full min-w-0 max-w-4xl flex-col px-5 pt-8 pb-4 text-[var(--color-text)] transition-[padding] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] sm:px-8 ${
          recording ? "lg:pl-48 xl:pl-52 2xl:pl-8" : ""
        }`}
      >
        <header className="mb-8 flex items-end justify-between gap-4 border-b-2 border-[var(--color-border-strong)] pb-4">
          <div>
            <h1
              className="text-4xl leading-none font-extrabold uppercase sm:text-5xl"
              style={{ fontFamily: "var(--font-display)", fontStretch: "62%" }}
            >
              Copiloto
            </h1>
          </div>

          <div className="flex items-center gap-4">
            {busy && (
              <span className="hidden items-center gap-2 text-sm font-semibold text-[var(--color-text-muted)] sm:inline-flex">
                <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--gel-amber)]" />
                Pensando
              </span>
            )}
            {messages.length > 0 && (
              <button
                type="button"
                onClick={handleReset}
                disabled={busy}
                className="inline-flex shrink-0 items-center gap-1.5 border-b-2 border-transparent py-1 text-sm font-bold transition-colors duration-200 hover:border-[var(--color-border-strong)] disabled:opacity-40"
              >
                <RotateCcw className="h-4 w-4" aria-hidden="true" />
                Nueva charla
              </button>
            )}
          </div>
        </header>

        <div className={`flex-1 ${recording ? "pb-24 lg:pb-12" : "pb-12"}`}>
          {messages.length === 0 ? (
            <section
              aria-label="Sugerencias para empezar"
              className="animate-script-cue py-6 sm:py-12"
            >
              <h2
                className="mb-4 max-w-2xl text-5xl leading-[0.95] font-extrabold text-balance sm:text-6xl"
                style={{ fontFamily: "var(--font-display)", fontStretch: "75%" }}
              >
                ¿Qué tenés ganas de ver hoy?
              </h2>
              <p className="mb-10 max-w-[56ch] text-base leading-7 text-[var(--color-text-muted)]">
                Contame un tema, un clima o una película que te quedó dando vueltas, y te propongo
                títulos del catálogo con el porqué de cada uno.
              </p>

              <ul className="max-w-2xl border-t-2 border-[var(--color-border-strong)]">
                {STARTER_PROMPTS.map((prompt) => (
                  <li key={prompt} className="border-b border-[var(--color-border)]">
                    <button
                      type="button"
                      onClick={() => void sendMessage(prompt)}
                      className="group flex w-full cursor-pointer items-center justify-between gap-4 py-4 text-left text-base leading-relaxed text-[var(--color-text)]"
                    >
                      <span className="underline decoration-transparent decoration-2 underline-offset-4 transition-colors duration-200 group-hover:decoration-[var(--gel-amber)]">
                        {prompt}
                      </span>
                      <ArrowUpRight
                        className="h-4 w-4 shrink-0 transition-transform duration-200 group-hover:translate-x-0.5 group-hover:-translate-y-0.5"
                        aria-hidden="true"
                      />
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          ) : (
            <div
              className="space-y-10"
              role="log"
              aria-live="polite"
              aria-label="Conversación con el Copiloto"
            >
              {messages.map((msg, idx) => {
                if (msg.role === "user") {
                  return <UserMessage key={`user-${idx}`} content={msg.content} />;
                }
                return (
                  <AssistantMessage
                    key={`assistant-${idx}`}
                    msgIndex={idx}
                    msg={msg}
                    isStreaming={streamingMsgIndex === idx}
                    onStreamingDone={handleStreamingDone}
                    onSelectFilm={handleSelectFilm}
                    onOpenReview={setReviewModalEntry}
                    onUndoLoggedFilm={handleUndoLoggedFilm}
                    onScrollProgress={handleScrollProgress}
                  />
                );
              })}

              {busy && (
                <div role="status" className="animate-script-cue max-w-[64ch]">
                  <div className="inline-flex items-center gap-2.5 text-base text-[var(--color-text-muted)]">
                    <Loader2 className="h-4 w-4 animate-spin text-[var(--color-text)]" aria-hidden="true" />
                    <span>{statusText}</span>
                  </div>
                </div>
              )}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        {fallbackActive && (
          <p
            role="status"
            className="mb-3 border-t border-[var(--color-border)] pt-3 text-sm text-[var(--color-text-muted)]"
          >
            El Copiloto no pudo conectarse al modelo en este turno. Probá enviar tu mensaje nuevamente.
          </p>
        )}

        {errorMsg && (
          <p
            role="alert"
            className="mb-3 border-t-2 border-[var(--ink-magenta)] pt-3 text-sm font-semibold text-[var(--ink-magenta)]"
          >
            {errorMsg}
          </p>
        )}

        <form
          onSubmit={(event) => {
            event.preventDefault();
            void sendMessage(draft);
          }}
          className="sticky bottom-0 -mx-5 flex items-end gap-3 bg-[var(--color-background)] px-5 pt-3 pb-6 sm:-mx-8 sm:px-8"
        >
          <div className="flex min-w-0 flex-1 items-end gap-3 border-2 border-[var(--color-border-strong)] bg-[var(--color-surface)] px-4 py-2 focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--color-focus)]" style={{ borderRadius: "var(--radius-sm)" }}>
            <textarea
              ref={inputRef}
              rows={1}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendMessage(draft);
                }
              }}
              placeholder={
                recording
                  ? "Escuchando tu voz... se va escribiendo acá"
                  : transcribing
                    ? "Terminando de transcribir..."
                    : "Un tema o una película..."
              }
              readOnly={recording}
              aria-label="Mensaje para el Copiloto"
              className="max-h-36 min-h-[44px] flex-1 resize-none bg-transparent py-2 text-[16px] leading-relaxed text-[var(--color-text)] placeholder:text-[var(--color-text-muted)] focus:outline-none"
            />
            <button
              type="button"
              onClick={() => void handleToggleVoice()}
              disabled={(busy || transcribing) && !recording}
              aria-label={recording ? "Detener grabación" : "Hablar con el Copiloto"}
              aria-pressed={recording}
              title={recording ? "Detener grabación" : "Dictar al Copiloto"}
              className={`mb-1 inline-flex h-10 shrink-0 items-center gap-2 px-3 text-sm font-bold transition-colors duration-200 active:scale-[0.98] disabled:opacity-30 ${
                recording
                  ? "bg-[var(--gel-magenta)] text-white"
                  : "text-[var(--color-text)] hover:bg-[var(--color-surface-raised)]"
              }`}
              style={{ borderRadius: "var(--radius-sm)" }}
            >
              {recording ? (
                <>
                  <span className="h-2 w-2 animate-pulse rounded-full bg-current" />
                  <Square className="h-3.5 w-3.5 fill-current" />
                  <span className="hidden sm:inline">Detener</span>
                </>
              ) : transcribing ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Mic className="h-5 w-5" />
              )}
            </button>
          </div>
          <button
            type="submit"
            disabled={busy || recording || transcribing || !draft.trim()}
            aria-label="Enviar mensaje"
            className="inline-flex h-[60px] shrink-0 items-center gap-2 bg-[var(--color-accent)] px-4 text-base sm:px-6 font-bold text-[var(--color-accent-contrast)] transition-transform duration-200 hover:-translate-y-0.5 active:scale-[0.98] disabled:opacity-30 disabled:hover:translate-y-0"
            style={{ borderRadius: "var(--radius-sm)" }}
          >
            <Send className="h-4 w-4" aria-hidden="true" />
            <span className="hidden sm:inline">Enviar</span>
          </button>
        </form>
      </main>

      <aside
        aria-label="Tu mariposa"
        className="sticky top-0 hidden h-screen w-72 shrink-0 flex-col items-center justify-center gap-5 border-l px-6 xl:flex"
        style={{ borderColor: "var(--color-border)" }}
      >
        <ButterflyDraft className="w-full max-w-[15rem]" />
        <p className="max-w-[20ch] text-center text-sm leading-snug text-[var(--color-text-muted)]">
          Todavía sin pintar: es tu copiloto, sin retrato.
        </p>
      </aside>

      {selectedCard && (
        <FilmDetailModal
          variant="drawer"
          card={selectedCard}
          userVector={[0, 0, 0, 0, 0, 0, 0]}
          axesMeta={DEFAULT_AXES_META}
          onClose={() => setSelectedCard(null)}
          onMarkSeen={() => {}}
        />
      )}

      {reviewModalEntry && (
        <FilmReviewModal
          entry={reviewModalEntry}
          onClose={() => setReviewModalEntry(null)}
        />
      )}
    </div>
  );
}
