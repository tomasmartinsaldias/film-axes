"use client";

import Link from "next/link";
import { useEffect, useState, type ReactNode } from "react";
import { loadHistoryView, loadViewerProfile, saveViewerProfile } from "@/lib/storage";
import type {
  EpochChange,
  EpochDataGap,
  HistoryEpoch,
  PortraitItem,
  ViewerHistoryView,
  ViewerPortrait,
} from "@/lib/types";

const MONTHS = [
  "enero", "febrero", "marzo", "abril", "mayo", "junio",
  "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
];

function monthYear(iso: string): string {
  const [year, month] = iso.split("-");
  return `${MONTHS[Number(month) - 1]} ${year}`;
}

const rating = (value: number) => value.toLocaleString("es-AR", { maximumFractionDigits: 2 });

const CHANGE_SECTIONS: Record<EpochChange["section"], { label: string; gap: EpochDataGap }> = {
  facets: { label: "Lo que puntuás alto", gap: "taste" },
  repels: { label: "Lo que puntuás bajo", gap: "taste" },
  choices: { label: "Lo que elegís ver", gap: "choice" },
  blind_spots: { label: "Lo que ves poco", gap: "choice" },
  vocabulary: { label: "Tus palabras", gap: "words" },
};

type Films = ViewerHistoryView["films"];

const cites = (item: PortraitItem, prefix: string) => item.evidence_ids.some((id) => id.startsWith(prefix));

const confirmationText = (item: PortraitItem) =>
  `Confirmo: ${item.description.replace(/^Parece que /, "").replace(/\s*¿Es así\?\s*$/, "")}`.slice(0, 500);

const muted = { color: "var(--color-text-muted)" };
const surface = { backgroundColor: "var(--color-surface)", borderColor: "var(--color-border)" };

function Heading({ children }: { children: ReactNode }) {
  return (
    <h2 className="text-xl font-semibold" style={{ fontFamily: "var(--font-display)" }}>
      {children}
    </h2>
  );
}

function FilmList({ ids, films }: { ids: string[]; films: Films }) {
  const known = ids.filter((id) => films[id]);
  if (!known.length) return null;
  return (
    <ul className="mt-2 space-y-1 text-sm">
      {known.map((id) => (
        <li key={id}>
          {films[id].title}
          {films[id].year ? <span className="tabular-nums" style={muted}> · {films[id].year}</span> : null}
        </li>
      ))}
    </ul>
  );
}

function ItemCard({ item, films }: { item: PortraitItem; films: Films }) {
  const count = item.films.filter((id) => films[id]).length;
  return (
    <li className="rounded-[var(--radius-md)] border p-4" style={surface}>
      <h4 className="text-sm font-semibold">{item.name}</h4>
      <p className="mt-1 text-sm" style={muted}>{item.description}</p>
      {count > 0 && (
        <details className="mt-2">
          <summary className="cursor-pointer text-xs font-semibold" style={{ color: "var(--color-lette-orange-text)" }}>
            Ver {count} {count === 1 ? "película" : "películas"}
          </summary>
          <FilmList ids={item.films} films={films} />
        </details>
      )}
    </li>
  );
}

function PortraitSections({
  portrait,
  films,
  past = false,
  gaps = [],
}: {
  portrait: ViewerPortrait;
  films: Films;
  past?: boolean;
  gaps?: EpochDataGap[];
}) {
  const rated = [...portrait.facets, ...portrait.repels];
  const plain = (item: PortraitItem) => !["E3.", "E9.", "E11."].some((prefix) => cites(item, prefix));
  const sections: { title: string; items: PortraitItem[]; gap?: EpochDataGap }[] = [
    { title: "Favoritas", items: rated.filter((item) => cites(item, "E3.favorites")) },
    { title: "Rechazos", items: rated.filter((item) => cites(item, "E3.rejections")) },
    { title: past ? "Qué elegías" : "Qué elegís", items: portrait.choices, gap: "choice" },
    { title: past ? "Qué te gustaba" : "Qué te gusta", items: portrait.facets.filter(plain), gap: "taste" },
    { title: past ? "Qué puntuabas bajo" : "Qué puntuás bajo", items: portrait.repels.filter(plain), gap: "taste" },
    { title: "Con quiénes", items: rated.filter((item) => cites(item, "E11.")), gap: "crew" },
  ];
  const wordItems = rated.filter((item) => cites(item, "E9."));
  const wordsGap = gaps.includes("words");

  return (
    <div className="space-y-6">
      {sections.map(({ title, items, gap }) => {
        const missing = gap !== undefined && gaps.includes(gap);
        if (!items.length && !missing) return null;
        return (
          <section key={title}>
            <h3 className="mb-2 text-sm font-bold">{title}</h3>
            {items.length ? (
              <ul className="grid items-start gap-3 sm:grid-cols-2">
                {items.map((item) => <ItemCard key={item.name} item={item} films={films} />)}
              </ul>
            ) : (
              <p className="text-sm" style={muted}>Faltan datos en esta época para saberlo.</p>
            )}
          </section>
        );
      })}
      {(portrait.vocabulary.length > 0 || wordsGap) && (
        <section>
          <h3 className="mb-2 text-sm font-bold">Palabras</h3>
          {portrait.vocabulary.length === 0 ? (
            <p className="text-sm" style={muted}>Faltan datos en esta época para saberlo.</p>
          ) : (
            <>
              <ul className="flex flex-wrap gap-2">
                {portrait.vocabulary.map((word) => (
                  <li key={word} className="rounded-full px-3 py-1 text-sm" style={{ backgroundColor: "var(--color-surface-raised)" }}>
                    {word}
                  </li>
                ))}
              </ul>
              {wordItems.length > 0 && (
                <ul className="mt-3 grid items-start gap-3 sm:grid-cols-2">
                  {wordItems.map((item) => <ItemCard key={item.name} item={item} films={films} />)}
                </ul>
              )}
            </>
          )}
        </section>
      )}
    </div>
  );
}

function Timeline({ history }: { history: ViewerHistoryView }) {
  const cutYear = history.cut_date ? Number(history.cut_date.slice(0, 4)) : null;
  return (
    <section aria-label="Línea de tiempo" className="space-y-3">
      <Heading>Tu historial, año por año</Heading>
      <ol className="space-y-2">
        {history.timeline.map((row) => (
          <li key={row.year}>
            {history.cut_date && row.year === cutYear && (
              <p
                className="mb-2 border-t-2 pt-1 text-xs font-bold"
                style={{ borderColor: "var(--color-lette-orange)", color: "var(--color-lette-orange-text)" }}
              >
                El corte: {monthYear(history.cut_date)}
              </p>
            )}
            <details className="rounded-[var(--radius-md)] border p-3" style={surface}>
              <summary className="cursor-pointer list-none">
                <span className="flex flex-wrap items-baseline justify-between gap-x-4">
                  <span className="tabular-nums text-base font-semibold" style={{ fontFamily: "var(--font-mono)" }}>
                    {row.year}
                  </span>
                  <span className="text-xs" style={muted}>{row.n} {row.n === 1 ? "película" : "películas"}</span>
                </span>
                <span className="mt-2 grid grid-cols-3 gap-2 text-xs" style={muted}>
                  {[
                    ["Nota media", row.mean_rating === null ? "—" : rating(row.mean_rating)],
                    ["Con corazón", `${Math.round(row.share_liked * 100)} %`],
                    ["Estreno mediano", row.median_release_year === null ? "—" : String(Math.round(row.median_release_year))],
                  ].map(([label, value]) => (
                    <span key={label} className="block">
                      {label}
                      <span className="tabular-nums block text-sm" style={{ color: "var(--color-text)", fontFamily: "var(--font-mono)" }}>
                        {value}
                      </span>
                    </span>
                  ))}
                </span>
                <span aria-hidden className="mt-2 block h-1.5 rounded-full" style={{ backgroundColor: "var(--color-surface-raised)" }}>
                  <span
                    className="block h-full rounded-full"
                    style={{ width: `${row.share_liked * 100}%`, backgroundColor: "var(--color-lette-orange)" }}
                  />
                </span>
              </summary>
              <FilmList ids={row.films} films={history.films} />
            </details>
          </li>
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
  return (
    <section className="space-y-3">
      <Heading>Qué cambió</Heading>
      <dl className="space-y-3">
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
                <dd className="mt-1 text-sm" style={muted}>No hay datos suficientes en las dos épocas para compararlo.</dd>
              ) : (
                groups.map(([title, names]) => {
                  const shown = names.filter((name) => !hidden.has(name));
                  return shown.length ? (
                    <dd key={title} className="mt-1 text-sm">
                      <span style={muted}>{title}: </span>{shown.join(" · ")}
                    </dd>
                  ) : null;
                })
              )}
            </div>
          );
        })}
      </dl>
    </section>
  );
}

const epochLabel = (epoch: HistoryEpoch, cut: string | null) =>
  epoch.key === "before" ? "Antes" : `Desde ${monthYear(cut ?? epoch.start)}`;

interface Stored {
  viewer: (Record<string, unknown> & { portrait?: ViewerPortrait | null; corrections?: string[]; rejected?: string[] }) | null;
  history: ViewerHistoryView | null;
}

export function RetratoView() {
  const [stored, setStored] = useState<Stored | null>(null);
  const [epochKey, setEpochKey] = useState<HistoryEpoch["key"]>("since");

  useEffect(() => {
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
      if (item.tentative && !isRejected(item) && !corrections.includes(confirmationText(item))) {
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

  const archetype = current?.archetype && !isRejected(current.archetype) ? current.archetype : null;

  return (
    <main className="mx-auto w-full max-w-3xl space-y-10 px-4 py-8 sm:px-8">
      <header>
        <h1 className="text-3xl font-semibold text-balance" style={{ fontFamily: "var(--font-display)" }}>
          {archetype?.name ?? "Tu retrato"}
        </h1>
        {archetype && <p className="mt-2 text-sm">{archetype.description}</p>}
        {current?.summary && <p className="mt-2 text-sm" style={muted}>{current.summary}</p>}
      </header>

      {pending.size > 0 && (
        <section className="space-y-3">
          <Heading>A confirmar</Heading>
          <ul className="space-y-3">
            {[...pending.entries()].map(([key, item]) => (
              <li key={key} className="rounded-[var(--radius-md)] border p-4" style={surface}>
                <p className="text-sm">{item.description}</p>
                <div className="mt-3 flex gap-2">
                  {([["Sí", true], ["No", false]] as const).map(([label, yes]) => (
                    <button
                      key={label}
                      type="button"
                      aria-label={`${label}: ${item.name}`}
                      onClick={() => answer(item, yes)}
                      className="min-h-11 min-w-16 cursor-pointer rounded-full border px-4 text-sm font-semibold"
                      style={{ borderColor: "var(--color-border)" }}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      {history ? (
        <Timeline history={history} />
      ) : (
        <p className="text-sm" style={muted}>
          Para ver tu historial año por año, <Link href="/onboarding?mode=expert" className="underline">volvé a importar tu Letterboxd</Link>.
        </p>
      )}

      {history && epoch ? (
        <>
          <section className="space-y-4">
            <Heading>Por época</Heading>
            <div role="group" aria-label="Época" className="flex flex-wrap gap-2">
              {epochs.map((option) => {
                const active = option.key === epoch.key;
                return (
                  <button
                    key={option.key}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setEpochKey(option.key)}
                    className="min-h-11 cursor-pointer rounded-full border px-4 text-sm font-semibold"
                    style={{
                      backgroundColor: active ? "var(--color-accent)" : "transparent",
                      color: active ? "var(--color-accent-contrast)" : "var(--color-text)",
                      borderColor: "var(--color-border)",
                    }}
                  >
                    {epochLabel(option, history.cut_date)}
                  </button>
                );
              })}
            </div>
            <PortraitSections
              key={epoch.key}
              portrait={visible(epoch.portrait)}
              films={history.films}
              past={epoch.key === "before"}
              gaps={epoch.not_enough_data}
            />
          </section>
          <Changes history={history} hidden={hidden} />
        </>
      ) : (
        current && (
          <section className="space-y-4">
            <Heading>Hoy</Heading>
            <PortraitSections portrait={visible(current)} films={history?.films ?? {}} />
          </section>
        )
      )}
    </main>
  );
}
