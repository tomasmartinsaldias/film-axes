"use client";

import { ArrowUpRight, Film, Loader2, Mic, RotateCcw, Send, Square, Star, X } from "lucide-react";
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
import { fetchCopilotQuotaStatus, type CopilotQuotaStatus } from "@/lib/api";
import {
  getUserLibraryState,
  hydrateUserLibrary,
  setFilmFeedback,
  subscribeUserLibrary,
  toggleSavedFilm,
} from "@/lib/userLibraryStore";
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
import { FilmPoster } from "./FilmPoster";
import { LetteButterfly } from "./LetteButterfly";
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

interface UserMessageProps {
  cueNumber: string;
  content: string;
}

const UserMessage = memo(function UserMessage({ cueNumber, content }: UserMessageProps) {
  return (
    <article className="animate-script-cue ml-auto flex max-w-[54ch] flex-col items-end text-right">
      <div className="mb-1.5 flex items-center gap-2 text-[11px] font-bold tracking-[0.2em] text-[var(--color-text-muted)] uppercase">
        <span>ESCENA {cueNumber}</span>
        <span>·</span>
        <span>Vos</span>
      </div>
      <p className="text-[15px] leading-[1.75] whitespace-pre-wrap text-[var(--color-text)]">
        {content}
      </p>
    </article>
  );
});

interface AssistantMessageProps {
  msgIndex: number;
  cueNumber: string;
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
  cueNumber,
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
            className={`inline cursor-pointer font-semibold text-[var(--color-text)] transition-colors duration-150 hover:text-[var(--color-pole-positive)] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--color-pole-positive)] ${
              isLeadItemFilm
                ? "underline decoration-dotted decoration-[var(--color-pole-positive)] underline-offset-4"
                : "border-b border-[var(--color-pole-positive)]"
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
              className="mt-3 mb-1 text-[16px] font-bold tracking-tight text-[var(--color-text)]"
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
              className="text-[15px] leading-[1.8] whitespace-pre-wrap text-[var(--color-text)]"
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
          render: (cursor: React.ReactNode) => (
            <ul
              key={`${msgIndex}-ul-${bIdx}`}
              className={`${
                hasLeadPosters ? "my-3 space-y-4" : "space-y-1.5"
              } text-[15px] leading-[1.75] text-[var(--color-text)]`}
            >
              {renderedItems.map((item, idx) =>
                item.leadFilm ? (
                  <li
                    key={item.key}
                    className="flex items-start gap-4 border-b border-[color-mix(in_srgb,var(--color-border)_45%,transparent)] pb-4 last:border-b-0 last:pb-0"
                  >
                    <button
                      type="button"
                      onClick={() => onSelectFilm(item.leadFilm!)}
                      aria-label={`Ver ficha de ${item.leadFilm.title} (${item.leadFilm.year})`}
                      className="animate-poster-in group w-16 shrink-0 cursor-pointer focus-visible:outline-none sm:w-[76px]"
                    >
                      <FilmPoster
                        film={item.leadFilm}
                        className="w-full shadow-sm transition-transform duration-200 group-hover:-translate-y-0.5"
                      />
                    </button>
                    <div className="min-w-0 flex-1 pt-0.5">
                      {item.nodes}
                      {idx === renderedItems.length - 1 ? cursor : null}
                    </div>
                  </li>
                ) : (
                  <li key={item.key} className="flex items-start gap-2.5">
                    <span aria-hidden="true" className="mt-0.5 text-[var(--color-pole-positive)]">
                      •
                    </span>
                    <span className="min-w-0 flex-1">
                      {item.nodes}
                      {idx === renderedItems.length - 1 ? cursor : null}
                    </span>
                  </li>
                ),
              )}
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
        render: (cursor: React.ReactNode) => (
          <ol
            key={`${msgIndex}-ol-${bIdx}`}
            className={`${
              hasLeadPosters ? "my-3 space-y-4" : "space-y-1.5"
            } text-[15px] leading-[1.75] text-[var(--color-text)]`}
          >
            {renderedItems.map((item, idx) =>
              item.leadFilm ? (
                <li
                  key={item.key}
                  className="flex items-start gap-4 border-b border-[color-mix(in_srgb,var(--color-border)_45%,transparent)] pb-4 last:border-b-0 last:pb-0"
                >
                  <button
                    type="button"
                    onClick={() => onSelectFilm(item.leadFilm!)}
                    aria-label={`Ver ficha de ${item.leadFilm.title} (${item.leadFilm.year})`}
                    className="animate-poster-in group w-16 shrink-0 cursor-pointer focus-visible:outline-none sm:w-[76px]"
                  >
                    <FilmPoster
                      film={item.leadFilm}
                      className="w-full shadow-sm transition-transform duration-200 group-hover:-translate-y-0.5"
                    />
                  </button>
                  <div className="min-w-0 flex-1 pt-0.5">
                    {item.nodes}
                    {idx === renderedItems.length - 1 ? cursor : null}
                  </div>
                </li>
              ) : (
                <li key={item.key} className="flex items-start gap-2.5">
                  <span className="font-semibold text-[var(--color-pole-positive)] tabular-nums">
                    {item.num}.
                  </span>
                  <span className="min-w-0 flex-1">
                    {item.nodes}
                    {idx === renderedItems.length - 1 ? cursor : null}
                  </span>
                </li>
              ),
            )}
          </ol>
        ),
      };
    })
    .filter((b): b is NonNullable<typeof b> => b !== null);

  const cursorNode = isStreaming ? (
    <span
      aria-hidden="true"
      data-testid="copilot-stream-cursor"
      className="ml-0.5 inline-block h-[1em] w-[2px] translate-y-[0.12em] animate-pulse bg-[var(--color-pole-positive)]"
    />
  ) : null;

  return (
    <article
      className={`animate-script-cue border-t border-[color-mix(in_srgb,var(--color-border)_65%,transparent)] pt-6 text-left ${
        hasAnyCitations
          ? "grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,62ch)_1fr] lg:items-start lg:gap-12"
          : "mr-auto max-w-[64ch]"
      }`}
    >
      <div className="min-w-0">
        <div className="mb-2 flex items-center gap-2 text-[11px] font-bold tracking-[0.2em] text-[var(--color-pole-positive)] uppercase">
          <span>ESCENA {cueNumber}</span>
          <span>·</span>
          <span>Copiloto</span>
        </div>
        {msg.loggedFilms && msg.loggedFilms.length > 0 && (
          <div className="mb-3 space-y-1.5 rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-surface)]/70 px-3.5 py-2 text-xs text-[var(--color-text)]">
            {msg.loggedFilms.map((entry) => (
              <div key={entry.tconst} className="flex flex-wrap items-center gap-x-1.5 gap-y-1">
                <span>
                  El agente guardó tu reseña de{" "}
                  <strong className="font-semibold">{entry.title}</strong>,
                </span>
                <button
                  type="button"
                  onClick={() => onOpenReview(entry)}
                  className="cursor-pointer font-semibold text-[var(--color-pole-positive)] underline decoration-[var(--color-pole-positive)]/50 underline-offset-4 transition-colors hover:brightness-110 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                >
                  Ver Reseña
                </button>
                <span aria-hidden="true" className="text-[var(--color-text-muted)]">·</span>
                <button
                  type="button"
                  onClick={() => onUndoLoggedFilm(msgIndex, entry.tconst, entry.logged_at)}
                  className="cursor-pointer font-medium text-[var(--color-text-muted)] underline decoration-[var(--color-border)] underline-offset-4 transition-colors hover:text-[var(--color-text)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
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
              <span className="mt-2 line-clamp-2 text-xs leading-snug font-semibold text-[var(--color-text)] transition-colors group-hover:text-[var(--color-pole-positive)]">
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
          className="absolute top-4 right-4 cursor-pointer rounded-[var(--radius-sm)] p-1.5 text-[var(--color-text-muted)] transition-colors hover:bg-[var(--color-surface-raised)] hover:text-[var(--color-text)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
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
                        <Star className="absolute inset-0 h-4 w-4 fill-[var(--color-pole-positive)] text-[var(--color-pole-positive)]" />
                      )}
                      {isHalf && (
                        <span className="absolute inset-0 w-1/2 overflow-hidden">
                          <Star className="h-4 w-4 fill-[var(--color-pole-positive)] text-[var(--color-pole-positive)]" />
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

export interface CopilotChatViewProps {
  embedded?: boolean;
}

export function CopilotChatView({ embedded = false }: CopilotChatViewProps = {}) {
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
  const library = useSyncExternalStore(
    subscribeUserLibrary,
    getUserLibraryState,
    getUserLibraryState,
  );
  const [draft, setDraft] = useState("");
  const [selectedCard, setSelectedCard] = useState<RecommendationCard | null>(null);
  const [reviewModalEntry, setReviewModalEntry] = useState<LoggedFilmEntry | null>(null);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [quotaStatus, setQuotaStatus] = useState<CopilotQuotaStatus | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const liveClientRef = useRef<CopilotLiveVoiceClient | null>(null);
  const draftBeforeVoiceRef = useRef("");

  useEffect(() => {
    hydrateCopilotStore();
    hydrateUserLibrary();
    return () => {
      liveClientRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    let active = true;
    const refresh = () => {
      fetchCopilotQuotaStatus()
        .then((res) => {
          if (active) setQuotaStatus(res);
        })
        .catch(() => {
          /* silent: dot stays hidden if backend is unreachable */
        });
    };
    refresh();
    if (!busy && (!quotaStatus || quotaStatus.state === "green")) {
      return () => {
        active = false;
      };
    }
    const timer = window.setInterval(refresh, 6000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [busy, quotaStatus?.state]);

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
    <div
      className={
        embedded
          ? "relative flex h-full min-h-0 w-full flex-col overflow-hidden"
          : "relative min-h-[calc(100vh-4rem)] w-full overflow-x-clip"
      }
      style={{ backgroundColor: embedded ? "transparent" : "var(--color-background)" }}
    >
      <LetteMascot active={recording} audioLevel={audioLevel} />

      <main
        className={
          embedded
            ? "relative z-10 flex min-h-0 flex-1 flex-col overflow-hidden text-[var(--color-text)]"
            : `relative z-10 mx-auto flex min-h-[calc(100vh-4rem)] w-full max-w-6xl flex-col px-5 pt-8 pb-4 text-[var(--color-text)] transition-[padding] duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] sm:px-8 ${
                recording ? "lg:pl-48 xl:pl-52 2xl:pl-8" : ""
              }`
        }
      >
        <header
          className={
            embedded
              ? "mb-3 flex shrink-0 items-center justify-between gap-3 border-b border-[var(--color-border)] pb-2.5"
              : "mb-8 flex items-center justify-between gap-4 border-b border-[var(--color-border)] pb-5"
          }
        >
          <div className="flex items-center gap-3.5">
            <div>
              <h1
                className={
                  embedded
                    ? "text-xl font-semibold tracking-tight text-[var(--color-text)]"
                    : "text-2xl font-semibold tracking-tight text-[var(--color-text)] sm:text-3xl"
                }
                style={{ fontFamily: "var(--font-display)" }}
              >
                Copiloto
              </h1>
              {!embedded && (
                <p className="mt-1 text-xs leading-relaxed text-[var(--color-text-muted)] sm:text-sm">
                  Conversá libremente para pedir ideas y nombres de películas.
                </p>
              )}
            </div>
          </div>

          <div className="flex items-center gap-4">
            {quotaStatus && (
              <span
                role="status"
                aria-label={`Estado de cuota: ${quotaStatus.reason}`}
                title={`${quotaStatus.reason} (${quotaStatus.model})`}
                className="inline-block h-[7px] w-[7px] shrink-0 rounded-full opacity-75 transition-colors duration-300 hover:opacity-100"
                style={{
                  backgroundColor:
                    quotaStatus.state === "red"
                      ? "var(--color-status-critical)"
                      : quotaStatus.state === "yellow"
                        ? "var(--color-status-caution)"
                        : "var(--color-status-optimal)",
                }}
              />
            )}
            {busy && (
              <span className="hidden items-center gap-1.5 text-[11px] font-bold tracking-[0.2em] text-[var(--color-pole-positive)] uppercase sm:inline-flex">
                <span className="h-1.5 w-1.5 animate-pulse bg-[var(--color-pole-positive)]" />
                En escena
              </span>
            )}
            {messages.length > 0 && (
              <button
                type="button"
                onClick={handleReset}
                disabled={busy}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-none border-b border-transparent py-1 text-xs font-bold tracking-[0.14em] text-[var(--color-text-muted)] uppercase transition-all duration-200 hover:border-[var(--color-pole-positive)] hover:text-[var(--color-text)] disabled:opacity-40"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Nueva charla
              </button>
            )}
          </div>
        </header>

        <div
          className={
            embedded
              ? "min-h-0 flex-1 overflow-y-auto pr-1 pb-4"
              : `flex-1 ${recording ? "pb-24 lg:pb-12" : "pb-12"}`
          }
        >
          {messages.length === 0 ? (
            <section
              aria-label="Sugerencias para empezar"
              className={embedded ? "animate-script-cue py-3 sm:py-4" : "animate-script-cue py-8 sm:py-16"}
            >
              <div className={embedded ? "mb-3 inline-flex items-center gap-2 text-[11px] font-bold tracking-[0.22em] text-[var(--color-pole-positive)] uppercase" : "mb-6 inline-flex items-center gap-2 text-[11px] font-bold tracking-[0.22em] text-[var(--color-pole-positive)] uppercase"}>
                <Film className="h-3.5 w-3.5" />
                <span>Guion abierto</span>
              </div>
              <h2
                className={
                  embedded
                    ? "mb-2 max-w-xl text-2xl leading-[1.15] font-semibold tracking-tight text-[var(--color-text)]"
                    : "mb-4 max-w-xl text-3xl leading-[1.15] font-semibold tracking-tight text-[var(--color-text)] sm:text-4xl"
                }
                style={{ fontFamily: "var(--font-display)" }}
              >
                ¿Qué tenés ganas de ver hoy?
              </h2>
              <p
                className={
                  embedded
                    ? "mb-5 max-w-[58ch] text-xs leading-6 text-[var(--color-text-muted)] sm:text-sm"
                    : "mb-12 max-w-[58ch] text-sm leading-7 text-[var(--color-text-muted)] sm:text-[15px]"
                }
              >
                Contame qué género, época, clima o película tenés en mente y charlamos opciones concretas.
              </p>

              <div className="divide-y divide-[var(--color-border)] border-t border-b border-[var(--color-border)]">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => void sendMessage(prompt)}
                    className={
                      embedded
                        ? "group flex w-full items-center justify-between gap-3 rounded-none py-2.5 text-left text-xs leading-relaxed text-[var(--color-text)] transition-colors duration-200 hover:text-[var(--color-pole-positive)] sm:text-sm"
                        : "group flex w-full items-center justify-between gap-4 rounded-none py-4 text-left text-sm leading-relaxed text-[var(--color-text)] transition-colors duration-200 hover:text-[var(--color-pole-positive)] sm:text-[15px]"
                    }
                  >
                    <span className="transition-transform duration-200 ease-out group-hover:translate-x-2">
                      {prompt}
                    </span>
                    <ArrowUpRight className="h-4 w-4 shrink-0 text-[var(--color-text-muted)] transition-all duration-200 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[var(--color-pole-positive)]" />
                  </button>
                ))}
              </div>
            </section>
          ) : (
            <div
              className="space-y-8"
              role="log"
              aria-live="polite"
              aria-label="Conversación con el Copiloto"
            >
              {messages.map((msg, idx) => {
                const cueNumber = String(idx + 1).padStart(2, "0");
                if (msg.role === "user") {
                  return (
                    <UserMessage
                      key={`user-${idx}`}
                      cueNumber={cueNumber}
                      content={msg.content}
                    />
                  );
                }
                return (
                  <AssistantMessage
                    key={`assistant-${idx}`}
                    msgIndex={idx}
                    cueNumber={cueNumber}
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
                <div
                  role="status"
                  className="animate-script-cue mr-auto max-w-[64ch] border-t border-[color-mix(in_srgb,var(--color-border)_65%,transparent)] pt-6"
                >
                  <div className="mb-2 flex items-center gap-2 text-[11px] font-bold tracking-[0.2em] text-[var(--color-pole-positive)] uppercase">
                    <span>Copiloto</span>
                  </div>
                  <div className="inline-flex items-center gap-3 text-sm text-[var(--color-text-muted)]">
                    <LetteButterfly
                      tinted={false}
                      className="h-7 w-10 shrink-0 text-[var(--color-text)]"
                    />
                    <Loader2 className="h-4 w-4 animate-spin text-[var(--color-pole-positive)]" />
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
            className="mb-3 border-t border-[var(--color-border)] pt-3 text-xs text-[var(--color-text-muted)]"
          >
            El Copiloto no pudo conectarse al modelo en este turno. Probá enviar tu mensaje nuevamente.
          </p>
        )}

        {errorMsg && (
          <p
            role="alert"
            className="mb-3 border-t border-[var(--color-pole-positive)] pt-3 text-xs text-[var(--color-pole-positive)]"
          >
            {errorMsg}
          </p>
        )}

        <form
          onSubmit={(event) => {
            event.preventDefault();
            void sendMessage(draft);
          }}
          className={
            embedded
              ? "shrink-0 border-t border-[var(--color-border)] pt-2.5 pb-0"
              : "sticky bottom-0 pt-3 pb-6"
          }
        >
          <div
            className="flex items-end gap-2 rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] p-2 transition-colors duration-200 focus-within:border-[var(--color-lette-orange)]"
            style={{
              boxShadow: "0 12px 26px -18px rgba(23, 22, 20, 0.22)",
            }}
          >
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
                    : "Escribí lo que buscás, una película o un clima..."
              }
              readOnly={recording}
              aria-label="Mensaje para el Copiloto"
              className="max-h-36 min-h-[42px] flex-1 resize-none border-0 bg-transparent px-2.5 py-2 text-[15px] leading-relaxed text-[var(--color-text)] placeholder:text-[var(--color-text-muted)] focus:outline-none"
            />
            <button
              type="button"
              onClick={() => void handleToggleVoice()}
              disabled={(busy || transcribing) && !recording}
              aria-label={recording ? "Detener grabación" : "Hablar con el Copiloto"}
              aria-pressed={recording}
              title={recording ? "Detener grabación" : "Dictar al Copiloto"}
              className={`inline-flex h-10 shrink-0 items-center gap-1.5 rounded-xl border px-3 text-xs font-semibold transition-all duration-200 active:scale-[0.98] disabled:opacity-30 ${
                recording
                  ? "border-[var(--color-lette-orange)] bg-[var(--color-lette-orange)] text-[var(--color-accent-contrast)]"
                  : "border-[var(--color-border)] bg-[var(--color-surface-raised)] text-[var(--color-text)] hover:border-[var(--color-lette-orange)] hover:text-[var(--color-lette-orange-text)]"
              }`}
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
                <Mic className="h-4 w-4" />
              )}
            </button>
            <button
              type="submit"
              disabled={busy || recording || transcribing || !draft.trim()}
              aria-label="Enviar mensaje"
              className="inline-flex h-10 shrink-0 items-center gap-1.5 rounded-xl bg-[var(--color-accent)] px-4 text-xs font-semibold text-[var(--color-accent-contrast)] transition-colors duration-200 hover:bg-[var(--color-lette-orange-text)] active:scale-[0.98] disabled:opacity-30"
            >
              <Send className="h-3.5 w-3.5" />
              <span>Enviar</span>
            </button>
          </div>
        </form>
      </main>

      {selectedCard && (
        <FilmDetailModal
          variant="drawer"
          card={selectedCard}
          userVector={[0, 0, 0, 0, 0, 0, 0]}
          axesMeta={DEFAULT_AXES_META}
          onClose={() => setSelectedCard(null)}
          onMarkSeen={() => setFilmFeedback(selectedCard.film, "seen")}
          onLikeFilm={(film) => setFilmFeedback(film, "like")}
          onDislikeFilm={(film) => setFilmFeedback(film, "dislike")}
          getFeedbackStatus={(tc) => library.watched[tc]?.status}
          isInWishlist={(tc) => library.saved.some((f) => f.tconst === tc)}
          onToggleWishlist={(film) => toggleSavedFilm(film)}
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
