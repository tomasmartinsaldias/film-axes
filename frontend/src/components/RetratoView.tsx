"use client";

import { Check, ChevronDown, HelpCircle } from "lucide-react";
import Link from "next/link";
import { useEffect, useState, useSyncExternalStore } from "react";
import { DeleteProfile } from "./DeleteProfile";
import { FilmDetailModal } from "./FilmDetailModal";
import { loadHistoryView, loadViewerProfile, saveViewerProfile } from "@/lib/storage";
import {
  getUserLibraryState,
  hydrateUserLibrary,
  setFilmFeedback,
  subscribeUserLibrary,
  toggleSavedFilm,
} from "@/lib/userLibraryStore";
import type {
  EpochChange,
  EpochDataGap,
  EvidenceFact,
  FilmCard,
  HistoryEpoch,
  PortraitItem,
  RecommendationCard,
  ViewerHistoryView,
  ViewerPortrait,
} from "@/lib/types";
import {
  Calibration,
  Consensus,
  Cut,
  Drift,
  Obsessions,
  Section,
  Surprises,
  Watchlist,
} from "./RetratoMediciones";
import {
  ExpandableFilmList,
  FilmList,
  Heading,
  RetratoFilmSelectProvider,
  muted,
  percent,
  rating,
  surface,
  surfaceRaised,
  type Films,
} from "./RetratoParts";

const MONTHS = [
  "enero", "febrero", "marzo", "abril", "mayo", "junio",
  "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
];

function monthYear(iso: string): string {
  const [year, month] = iso.split("-");
  return `${MONTHS[Number(month) - 1]} ${year}`;
}

const CHANGE_SECTIONS: Record<EpochChange["section"], { label: string; gap: EpochDataGap }> = {
  facets: { label: "Lo que puntuás alto", gap: "taste" },
  repels: { label: "Lo que puntuás bajo", gap: "taste" },
  choices: { label: "Lo que elegís ver", gap: "choice" },
  blind_spots: { label: "Lo que ves poco", gap: "choice" },
  vocabulary: { label: "Tus palabras", gap: "words" },
};

const cites = (item: PortraitItem, prefix: string) => item.evidence_ids.some((id) => id.startsWith(prefix));

const confirmationText = (item: PortraitItem) =>
  `Confirmo: ${item.description.replace(/^Parece que /, "").replace(/\s*¿Es así\?\s*$/, "")}`.slice(0, 500);

function buildModalCard(film: FilmCard): RecommendationCard {
  return {
    film,
    score: 0,
    explanation: {
      contributions: {},
      anchors: [],
      consensus_deviation: false,
      contrasts: [],
      release: null,
    },
  };
}

function ItemCard({
  item,
  films,
  inlineFilms = false,
  variant = "card",
}: {
  item: PortraitItem;
  films: Films;
  inlineFilms?: boolean;
  variant?: "card" | "raised" | "row";
}) {
  const count = item.films.filter((id) => films[id]).length;
  const cls =
    variant === "row"
      ? "py-4 first:pt-2 last:pb-2"
      : "rounded-[var(--radius-md)] border p-4 sm:p-5";
  const st = variant === "row" ? undefined : variant === "raised" ? surfaceRaised : surface;

  return (
    <li className={cls} style={st}>
      <h4 className="text-sm font-bold">{item.name}</h4>
      <p className="mt-1 text-sm leading-relaxed" style={muted}>{item.description}</p>
      {count > 0 &&
        (inlineFilms ? (
          <FilmList ids={item.films} films={films} />
        ) : (
          <ExpandableFilmList
            summary={`Ver ${count} ${count === 1 ? "película" : "películas"}`}
            ids={item.films}
            films={films}
          />
        ))}
    </li>
  );
}

// These have their own section, drawn from the evidence.
const OWN_SECTION = ["E6.", "E7.", "E8.", "E10."];

type Part = "extremes" | "likes" | "words";

function ItemList({
  title,
  items,
  films,
  missing,
  inlineFilms = false,
  layout = "grid",
  variant = "card",
}: {
  title: string;
  items: PortraitItem[];
  films: Films;
  missing?: boolean;
  inlineFilms?: boolean;
  layout?: "grid" | "stack" | "rows";
  variant?: "card" | "raised" | "row";
}) {
  if (!items.length && !missing) return null;
  const listClass =
    layout === "rows"
      ? "divide-y border-t border-b"
      : layout === "stack"
        ? "space-y-3"
        : "grid items-start gap-3 sm:grid-cols-2";
  const listStyle = layout === "rows" ? { borderColor: "var(--color-border)" } : undefined;
  return (
    <div>
      <h3 className="mb-2.5 text-sm font-bold">{title}</h3>
      {items.length ? (
        <ul className={listClass} style={listStyle}>
          {items.map((item) => (
            <ItemCard
              key={item.name}
              item={item}
              films={films}
              inlineFilms={inlineFilms}
              variant={variant}
            />
          ))}
        </ul>
      ) : (
        <p className="text-sm" style={muted}>Faltan datos en esta época para saberlo.</p>
      )}
    </div>
  );
}

function PortraitPart({
  part,
  portrait,
  films,
  past = false,
  gaps = [],
}: {
  part: Part;
  portrait: ViewerPortrait;
  films: Films;
  past?: boolean;
  gaps?: EpochDataGap[];
}) {
  const own = (item: PortraitItem) => !OWN_SECTION.some((prefix) => cites(item, prefix));
  const rated = [...portrait.facets, ...portrait.repels].filter(own);
  const plain = (item: PortraitItem) => own(item) && !["E3.", "E9.", "E11."].some((prefix) => cites(item, prefix));

  if (part === "extremes") {
    const favorites = rated.filter((item) => cites(item, "E3.favorites"));
    const rejections = rated.filter((item) => cites(item, "E3.rejections"));
    return (
      <Section id="extremos" title="Extremos" empty={!favorites.length && !rejections.length && "No hay notas que se despeguen del resto."}>
        <ItemList title="Favoritas" items={favorites} films={films} inlineFilms layout="stack" variant="card" />
        <ItemList title="Rechazos" items={rejections} films={films} inlineFilms layout="stack" variant="raised" />
      </Section>
    );
  }
  if (part === "words") {
    const wordItems = rated.filter((item) => cites(item, "E9."));
    return (
      <Section
        id="palabras"
        title="Palabras"
        empty={!portrait.vocabulary.length && "Faltan reseñas de películas que te hayan marcado para saber qué palabras repetís."}
      >
        <ul className="flex flex-wrap gap-2">
          {portrait.vocabulary.map((word) => (
            <li
              key={word}
              className="rounded-full border px-3.5 py-1 text-sm italic"
              style={{ ...surface, fontFamily: "var(--font-display)" }}
            >
              “{word}”
            </li>
          ))}
        </ul>
        {wordItems.length > 0 && (
          <ul className="divide-y border-t border-b" style={{ borderColor: "var(--color-border)" }}>
            {wordItems.map((item) => <ItemCard key={item.name} item={item} films={films} variant="row" />)}
          </ul>
        )}
      </Section>
    );
  }
  const lists = [
    { title: past ? "Qué te gustaba" : "Qué te gusta", items: portrait.facets.filter(plain), gap: "taste", layout: "rows", variant: "row" },
    { title: past ? "Qué puntuabas bajo" : "Qué puntuás bajo", items: portrait.repels.filter(plain), gap: "taste", layout: "rows", variant: "row" },
    { title: past ? "Qué elegías" : "Qué elegís", items: portrait.choices.filter(own), gap: "choice", layout: "grid", variant: "raised" },
    { title: "Con quiénes", items: rated.filter((item) => cites(item, "E11.")), gap: "crew", layout: "grid", variant: "card" },
  ] as const;
  const any = lists.some((list) => list.items.length || gaps.includes(list.gap));
  return (
    <Section id="gusto" title={past ? "Qué te gustaba" : "Qué te gusta"} empty={!any && "Todavía no hay notas suficientes para saberlo."}>
      {lists.map((list, i) => (
        <ItemList
          key={list.title}
          title={i === 0 ? (past ? "Puntuabas alto" : "Puntuás alto") : list.title}
          items={list.items}
          films={films}
          missing={gaps.includes(list.gap)}
          layout={list.layout}
          variant={list.variant}
        />
      ))}
    </Section>
  );
}

function TimelineYearRow({
  row,
  films,
  isCutYear,
  cutDate,
}: {
  row: ViewerHistoryView["timeline"][number];
  films: Films;
  isCutYear: boolean;
  cutDate: string | null;
}) {
  const [open, setOpen] = useState(false);
  return (
    <li>
      {isCutYear && cutDate && (
        <div
          className="flex items-center gap-3 px-4 py-2"
          style={{
            backgroundColor: "color-mix(in srgb, var(--color-lette-orange) 8%, var(--color-surface))",
          }}
        >
          <div className="h-px flex-1" style={{ backgroundColor: "var(--color-lette-orange)" }} />
          <span
            className="text-xs font-semibold"
            style={{ color: "var(--color-lette-orange-text)" }}
          >
            El corte: {monthYear(cutDate)}
          </span>
          <div className="h-px flex-1" style={{ backgroundColor: "var(--color-lette-orange)" }} />
        </div>
      )}
      <details
        className="group px-4 py-3.5 transition-colors sm:px-5"
        onToggle={(e) => setOpen(e.currentTarget.open)}
      >
        <summary className="cursor-pointer list-none">
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
            <div className="flex items-baseline gap-3">
              <span className="tabular-nums text-xl font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                {row.year}
              </span>
              <span className="tabular-nums text-xs" style={muted}>
                {row.n} {row.n === 1 ? "película" : "películas"}
              </span>
            </div>
            <div className="flex items-center gap-4 text-xs" style={muted}>
              <span className="tabular-nums">
                Nota <strong style={{ color: "var(--color-text)", fontFamily: "var(--font-mono)" }}>{row.mean_rating === null ? "—" : rating(row.mean_rating)}</strong>
              </span>
              <span className="tabular-nums">
                Corazón <strong style={{ color: "var(--color-text)", fontFamily: "var(--font-mono)" }}>{percent(row.share_liked)}</strong>
              </span>
              <span className="hidden tabular-nums sm:inline">
                Estreno <strong style={{ color: "var(--color-text)", fontFamily: "var(--font-mono)" }}>{row.median_release_year === null ? "—" : String(Math.round(row.median_release_year))}</strong>
              </span>
              <ChevronDown
                className="h-4 w-4 shrink-0 transition-transform duration-200 group-open:rotate-180"
                style={muted}
                aria-hidden="true"
              />
            </div>
          </div>
          <div aria-hidden className="mt-2.5 h-1 w-full overflow-hidden rounded-full" style={{ backgroundColor: "var(--color-surface-raised)" }}>
            <div
              className="h-full rounded-full transition-[width] duration-300 ease-out"
              style={{ width: `${row.share_liked * 100}%`, backgroundColor: "var(--color-lette-orange)" }}
            />
          </div>
        </summary>
        {open && <FilmList ids={row.films} films={films} />}
      </details>
    </li>
  );
}

function Timeline({ history }: { history: ViewerHistoryView }) {
  const cutYear = history.cut_date ? Number(history.cut_date.slice(0, 4)) : null;
  return (
    <section id="historial" aria-label="Línea de tiempo" className="scroll-mt-24 space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <Heading>Tu historial, año por año</Heading>
        <span className="tabular-nums text-xs" style={muted}>
          {history.n_dated} con fecha
        </span>
      </div>
      <ol className="divide-y overflow-hidden rounded-[var(--radius-md)] border" style={surface}>
        {history.timeline.map((row) => (
          <TimelineYearRow
            key={row.year}
            row={row}
            films={history.films}
            isCutYear={Boolean(history.cut_date && row.year === cutYear)}
            cutDate={history.cut_date}
          />
        ))}
      </ol>
      {history.n_undated > 0 && (
        <p className="text-xs" style={muted}>{history.n_undated} películas sin fecha de visionado quedan afuera.</p>
      )}
    </section>
  );
}

function Changes({ history, hidden }: { history: ViewerHistoryView; hidden: Set<string> }) {
  const gaps = new Set(history.epochs.flatMap((epoch) => epoch.not_enough_data));
  if (!history.changes.length) return null;
  return (
    <div className="space-y-3 pt-2">
      <h3 className="text-sm font-bold">Qué cambió en el retrato</h3>
      <dl className="grid gap-3 sm:grid-cols-2">
        {history.changes.map((change) => {
          const { label, gap } = CHANGE_SECTIONS[change.section];
          const groups = [
            ["Antes no salía", change.appeared],
            ["Ya no sale", change.gone],
            ["Se mantiene", change.kept],
          ] as const;
          return (
            <div key={change.section} className="rounded-[var(--radius-md)] border p-4" style={surface}>
              <dt className="text-sm font-bold">{label}</dt>
              {gaps.has(gap) ? (
                <dd className="mt-1.5 text-sm" style={muted}>No hay datos suficientes en las dos épocas para compararlo.</dd>
              ) : (
                groups.map(([title, names]) => {
                  const shown = names.filter((name) => !hidden.has(name));
                  return shown.length ? (
                    <dd key={title} className="mt-1.5 text-sm leading-relaxed">
                      <span className="font-medium" style={muted}>{title}: </span>{shown.join(" · ")}
                    </dd>
                  ) : null;
                })
              )}
            </div>
          );
        })}
      </dl>
    </div>
  );
}

const epochLabel = (epoch: HistoryEpoch, cut: string | null) =>
  epoch.key === "before" ? "Antes" : `Desde ${monthYear(cut ?? epoch.start)}`;

const SECTION_NAV = [
  { id: "historial", label: "Historial" },
  { id: "calibracion", label: "Calibración" },
  { id: "corte", label: "Corte" },
  { id: "extremos", label: "Extremos" },
  { id: "gusto", label: "Qué te gusta" },
  { id: "palabras", label: "Palabras" },
  { id: "deriva", label: "Deriva" },
  { id: "sorpresas", label: "Sorpresas" },
  { id: "consenso", label: "Consenso" },
  { id: "obsesiones", label: "Obsesiones" },
  { id: "watchlist", label: "Watchlist" },
] as const;

interface Stored {
  viewer:
    | (Record<string, unknown> & {
        portrait?: ViewerPortrait | null;
        evidence?: { facts?: EvidenceFact[] };
        corrections?: string[];
        rejected?: string[];
      })
    | null;
  history: ViewerHistoryView | null;
}

export function RetratoView() {
  const [stored, setStored] = useState<Stored | null>(null);
  const [epochKey, setEpochKey] = useState<HistoryEpoch["key"]>("since");
  const [confirmOpen, setConfirmOpen] = useState(true);
  const [selectedCard, setSelectedCard] = useState<RecommendationCard | null>(null);

  const library = useSyncExternalStore(
    subscribeUserLibrary,
    getUserLibraryState,
    getUserLibraryState,
  );

  useEffect(() => {
    hydrateUserLibrary();
    setStored({
      viewer: (loadViewerProfile()?.viewer ?? null) as Stored["viewer"],
      history: loadHistoryView(),
    });
  }, []);

  if (!stored) return null;
  const { viewer, history } = stored;

  if (!viewer && !history) {
    return (
      <main className="mx-auto w-full max-w-xl px-4 py-16 text-center">
        <Heading>Todavía no hay retrato</Heading>
        <p className="mt-2 text-sm" style={muted}>Importá tu Letterboxd para ver qué mirás y cómo fue cambiando.</p>
        <Link
          href="/onboarding?mode=expert"
          className="mt-6 inline-block rounded-full px-5 py-2.5 text-sm font-semibold"
          style={{ backgroundColor: "var(--color-accent)", color: "var(--color-accent-contrast)" }}
        >
          Importar Letterboxd
        </Link>
        <div className="mt-4">
          <DeleteProfile />
        </div>
      </main>
    );
  }

  const rejected = new Set(viewer?.rejected ?? []);
  const corrections = viewer?.corrections ?? [];
  const isRejected = (item: PortraitItem) =>
    item.evidence_ids.length > 0 && item.evidence_ids.every((id) => rejected.has(id));
  const keep = (items: PortraitItem[]) => items.filter((item) => !isRejected(item));
  const visible = (portrait: ViewerPortrait): ViewerPortrait => ({
    ...portrait,
    facets: keep(portrait.facets),
    repels: keep(portrait.repels),
    choices: keep(portrait.choices),
    blind_spots: keep(portrait.blind_spots),
  });

  const epochs = history?.epochs ?? [];
  const since = epochs.find((epoch) => epoch.key === "since");
  const current = viewer?.portrait ?? since?.portrait ?? null;
  const epoch = epochs.find((candidate) => candidate.key === epochKey) ?? epochs[0];

  const allItems = [current, ...epochs.map((e) => e.portrait)].flatMap((p) =>
    p ? [...p.facets, ...p.repels, ...p.choices] : [],
  );
  const hidden = new Set(allItems.filter(isRejected).map((item) => item.name));

  // Only today's portrait is worth confirming; answers live in the viewer the agent receives.
  const pending = new Map<string, PortraitItem>();
  for (const portrait of [current, since?.portrait]) {
    if (!viewer || !portrait) continue;
    for (const item of [...portrait.facets, ...portrait.repels, ...portrait.choices, ...portrait.blind_spots]) {
      if (item.tentative && !cites(item, "E10.") && !isRejected(item) && !corrections.includes(confirmationText(item))) {
        pending.set(item.evidence_ids.join() || item.name, item);
      }
    }
  }

  const answer = (item: PortraitItem, yes: boolean) => {
    const profile = loadViewerProfile();
    if (!viewer || !profile) return;
    const next = yes
      ? { ...viewer, corrections: [...corrections, confirmationText(item)].slice(-20) }
      : { ...viewer, rejected: [...new Set([...rejected, ...item.evidence_ids])] };
    saveViewerProfile({ ...profile, viewer: next });
    setStored({ viewer: next, history });
  };

  const facts = (viewer?.evidence?.facts ?? []).filter((fact) => !rejected.has(fact.id));
  const films = history?.films ?? {};
  const cutLabel = history?.cut_date ? monthYear(history.cut_date) : null;
  const shown = history && epoch ? epoch.portrait : current;
  const partProps = {
    portrait: visible(shown ?? { summary: "", facets: [], repels: [], choices: [], blind_spots: [], vocabulary: [] }),
    films,
    past: Boolean(history && epoch?.key === "before"),
    gaps: history && epoch ? epoch.not_enough_data : [],
  };

  const buttons = (item: PortraitItem) => (
    <div className="flex shrink-0 items-center gap-1.5">
      {([
        ["Sí", true],
        ["No", false],
      ] as const).map(([label, yes]) => (
        <button
          key={label}
          type="button"
          aria-label={`${label}: ${item.name}`}
          onClick={() => answer(item, yes)}
          className="min-h-10 min-w-12 cursor-pointer rounded-full border px-3.5 text-xs font-semibold transition-colors hover:opacity-85"
          style={
            yes
              ? { backgroundColor: "var(--color-accent)", color: "var(--color-accent-contrast)", borderColor: "var(--color-accent)" }
              : { backgroundColor: "var(--color-surface)", color: "var(--color-text)", borderColor: "var(--color-border)" }
          }
        >
          {label}
        </button>
      ))}
    </div>
  );

  // The portrait's wording wins over ours, so the stored confirmation is the same in both places.
  const watchlistCard = (fallback: PortraitItem) => {
    const item = current?.choices.find((c) => c.evidence_ids.includes(fallback.evidence_ids[0])) ?? fallback;
    const confirmed = corrections.includes(confirmationText(item));
    return (
      <div className="rounded-[var(--radius-md)] border p-4 sm:p-5" style={surface}>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <p className="max-w-[65ch] text-sm leading-relaxed">{item.description}</p>
          {item.tentative && (
            confirmed ? (
              <span
                className="inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold"
                style={{
                  backgroundColor: "color-mix(in srgb, var(--color-lette-green) 14%, transparent)",
                  color: "var(--color-lette-green)",
                }}
              >
                <Check className="h-3.5 w-3.5" aria-hidden="true" />
                Confirmado.
              </span>
            ) : (
              viewer && buttons(item)
            )
          )}
        </div>
        <FilmList ids={fallback.films} films={films} />
      </div>
    );
  };

  const archetype = current?.archetype && !isRejected(current.archetype) ? current.archetype : null;

  return (
    <RetratoFilmSelectProvider onSelect={(film) => setSelectedCard(buildModalCard(film))}>
      <main className="mx-auto w-full max-w-3xl space-y-12 px-4 py-8 sm:px-8">
        <header className="space-y-4">
          <div className="space-y-2.5">
            <h1
              className="text-3xl font-semibold tracking-tight text-balance sm:text-4xl"
              style={{ fontFamily: "var(--font-display)" }}
            >
              {archetype?.name ?? "Tu retrato"}
            </h1>
            {archetype && <p className="max-w-[65ch] text-base leading-relaxed">{archetype.description}</p>}
            {current?.summary && (
              <p className="max-w-[65ch] text-sm leading-relaxed" style={muted}>
                {current.summary}
              </p>
            )}
          </div>

          <nav aria-label="Secciones del retrato" className="flex gap-1.5 overflow-x-auto pb-1">
            {SECTION_NAV.filter((item) => history || item.id !== "historial").map((item) => (
              <a
                key={item.id}
                href={`#${item.id}`}
                className="shrink-0 rounded-full border px-3 py-1.5 text-xs font-semibold transition-colors hover:opacity-85"
                style={surfaceRaised}
              >
                {item.label}
              </a>
            ))}
          </nav>

          {pending.size > 0 && (
            <section
              aria-label="A confirmar"
              className="rounded-[var(--radius-md)] border px-4 py-3"
              style={surfaceRaised}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <HelpCircle className="h-4 w-4 shrink-0" style={muted} aria-hidden="true" />
                  <span className="text-xs font-bold">A confirmar</span>
                  <span
                    className="tabular-nums rounded-full px-2 py-0.5 text-[11px] font-semibold"
                    style={{ backgroundColor: "var(--color-surface)", color: "var(--color-text-muted)" }}
                  >
                    {pending.size}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setConfirmOpen((v) => !v)}
                  aria-expanded={confirmOpen}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold transition-opacity hover:opacity-80"
                  style={muted}
                >
                  <span>{confirmOpen ? "Ocultar" : "Revisar"}</span>
                  <ChevronDown
                    className={`h-3.5 w-3.5 transition-transform duration-200 ${confirmOpen ? "rotate-180" : ""}`}
                    aria-hidden="true"
                  />
                </button>
              </div>
              {confirmOpen && (
                <ul className="mt-2.5 divide-y" style={{ borderColor: "var(--color-border)" }}>
                  {[...pending.entries()].map(([key, item]) => (
                    <li
                      key={key}
                      className="flex flex-col gap-2.5 py-2.5 first:pt-1 last:pb-0 sm:flex-row sm:items-center sm:justify-between"
                    >
                      <p className="text-sm leading-snug">{item.description}</p>
                      {buttons(item)}
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )}
        </header>

        {history ? (
          <Timeline history={history} />
        ) : (
          <p className="text-sm" style={muted}>
            Para ver tu historial año por año, <Link href="/onboarding?mode=expert" className="underline">volvé a importar tu Letterboxd</Link>.
          </p>
        )}

        <Calibration facts={facts} />
        <Cut facts={facts} cutLabel={cutLabel} films={films} />

        {history && epoch && (
          <div
            role="group"
            aria-label="Época"
            className="sticky top-16 z-20 flex flex-wrap items-center gap-2 border-b py-2.5"
            style={{
              backgroundColor: "color-mix(in srgb, var(--color-background) 92%, transparent)",
              borderColor: "var(--color-border)",
              backdropFilter: "blur(8px)",
            }}
          >
            <span className="text-xs font-medium" style={muted}>Ver época</span>
            {epochs.map((option) => {
              const active = option.key === epoch.key;
              return (
                <button
                  key={option.key}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setEpochKey(option.key)}
                  className="min-h-10 cursor-pointer rounded-full border px-4 text-xs font-semibold transition-colors sm:text-sm"
                  style={{
                    backgroundColor: active ? "var(--color-accent)" : "var(--color-surface)",
                    color: active ? "var(--color-accent-contrast)" : "var(--color-text)",
                    borderColor: active ? "var(--color-accent)" : "var(--color-border)",
                  }}
                >
                  {epochLabel(option, history.cut_date)}
                </button>
              );
            })}
          </div>
        )}
        <PortraitPart part="extremes" {...partProps} />
        <PortraitPart part="likes" {...partProps} />
        <PortraitPart part="words" {...partProps} />

        <Drift facts={facts}>{history && <Changes history={history} hidden={hidden} />}</Drift>
        <Surprises facts={facts} films={films} />
        <Consensus facts={facts} films={films} />
        <Obsessions facts={facts} films={films} />
        <Watchlist facts={facts} films={films} renderItem={watchlistCard} />
        <DeleteProfile />
      </main>

      {selectedCard && (
        <FilmDetailModal
          card={selectedCard}
          onClose={() => setSelectedCard(null)}
          onMarkSeen={(tconst) => {
            const card = selectedCard.film.tconst === tconst ? selectedCard.film : null;
            if (card) setFilmFeedback(card, "seen");
          }}
          onLikeFilm={(film) => setFilmFeedback(film, "like")}
          onDislikeFilm={(film) => setFilmFeedback(film, "dislike")}
          getFeedbackStatus={(tconst) => library.watched[tconst]?.status}
          isInWishlist={(tconst) => library.saved.some((f) => f.tconst === tconst)}
          onToggleWishlist={(film) => toggleSavedFilm(film)}
        />
      )}
    </RetratoFilmSelectProvider>
  );
}
