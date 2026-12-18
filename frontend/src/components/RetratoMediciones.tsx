"use client";

// The measurements that come straight from `viewer.evidence.facts` (ids E*, D-255).
import { ChevronDown } from "lucide-react";
import { useState, type ReactNode } from "react";
import type { EvidenceFact, PortraitItem } from "@/lib/types";
import {
  ExpandableFilmList,
  FilmList,
  Heading,
  cardClass,
  muted,
  percent,
  rating,
  surface,
  surfaceRaised,
  type Films,
} from "./RetratoParts";

/* eslint-disable @typescript-eslint/no-explicit-any -- `values` is free-form per fact id */
type Values = Record<string, any>;

const find = (facts: EvidenceFact[], id: string) => facts.find((f) => f.id === id);
const values = (fact: EvidenceFact | undefined): Values | undefined => fact?.values as Values | undefined;

export function Section({
  id,
  title,
  empty,
  action,
  children,
}: {
  id?: string;
  title: string;
  empty?: string | false;
  action?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <section id={id} aria-label={title} className="scroll-mt-24 space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <Heading>{title}</Heading>
        {action}
      </div>
      {empty ? <p className="text-sm" style={muted}>{empty}</p> : children}
    </section>
  );
}

const Card = ({ title, subtitle, children }: { title: string; subtitle?: ReactNode; children: ReactNode }) => (
  <div className={cardClass} style={surface}>
    <div className="flex flex-wrap items-baseline justify-between gap-2">
      <h3 className="text-sm font-bold">{title}</h3>
      {subtitle}
    </div>
    {children}
  </div>
);

const SCORES = Array.from({ length: 10 }, (_, i) => (i + 1) / 2);

function StageSummary({ label, v, accent }: { label: string; v: Values; accent: string }) {
  return (
    <div className="rounded-[var(--radius-sm)] border p-3" style={surfaceRaised}>
      <div className="flex items-center gap-2">
        <span aria-hidden className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: accent }} />
        <span className="text-xs font-semibold">{label}</span>
      </div>
      <p className="mt-1.5 tabular-nums text-lg font-semibold" style={{ fontFamily: "var(--font-mono)" }}>
        {rating(v.mean)}
        <span className="ml-1.5 text-xs font-normal" style={muted}>media</span>
      </p>
      <p className="mt-0.5 tabular-nums text-xs" style={muted}>
        {v.n_rated} con nota
        {typeof v.share_liked === "number" ? ` · ${percent(v.share_liked)} con corazón` : ""}
      </p>
    </div>
  );
}

export function Calibration({ facts }: { facts: EvidenceFact[] }) {
  const stages = (
    [
      ["Antes", values(find(facts, "E1.calibration.previous"))],
      ["Ahora", values(find(facts, "E1.calibration.current"))],
    ] as [string, Values | undefined][]
  ).filter((stage): stage is [string, Values] => Boolean(stage[1]?.n_rated));

  const both = stages.length === 2;
  const [mode, setMode] = useState<"compare" | "split">("compare");
  const [hoveredScore, setHoveredScore] = useState<number | null>(null);

  const top = Math.max(1, ...stages.flatMap(([, v]) => Object.values((v.counts ?? {}) as Record<string, number>)));
  const topShare = Math.max(
    0.01,
    ...stages.flatMap(([, v]) =>
      Object.values((v.counts ?? {}) as Record<string, number>).map((n) => (v.n_rated ? n / v.n_rated : 0)),
    ),
  );

  const meanDelta = both ? stages[1][1].mean - stages[0][1].mean : null;

  return (
    <Section
      id="calibracion"
      title="Calibración"
      empty={!stages.length && "No hay películas con nota para medir cómo puntuás."}
      action={
        both && (
          <div
            role="group"
            aria-label="Modo de visualización de calibración"
            className="inline-flex rounded-full border p-0.5 text-xs"
            style={surfaceRaised}
          >
            {([
              ["compare", "Comparar"],
              ["split", "Por etapa"],
            ] as const).map(([key, label]) => {
              const active = mode === key;
              return (
                <button
                  key={key}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setMode(key)}
                  className="cursor-pointer rounded-full px-3 py-1 font-semibold transition-colors"
                  style={{
                    backgroundColor: active ? "var(--color-accent)" : "transparent",
                    color: active ? "var(--color-accent-contrast)" : "var(--color-text-muted)",
                  }}
                >
                  {label}
                </button>
              );
            })}
          </div>
        )
      }
    >
      {both && mode === "compare" ? (
        <Card
          title="Distribución de notas"
          subtitle={
            meanDelta !== null && Math.abs(meanDelta) >= 0.05 ? (
              <span
                className="tabular-nums rounded-full px-2.5 py-0.5 text-xs font-semibold"
                style={{
                  backgroundColor: "color-mix(in srgb, var(--color-lette-orange) 14%, transparent)",
                  color: "var(--color-lette-orange-text)",
                }}
              >
                Media {meanDelta > 0 ? "+" : ""}
                {rating(meanDelta)}
              </span>
            ) : null
          }
        >
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <StageSummary label="Antes" v={stages[0][1]} accent="var(--color-lette-blue)" />
            <StageSummary label="Ahora" v={stages[1][1]} accent="var(--color-lette-orange)" />
          </div>

          <ul className="mt-4 space-y-1.5" aria-label="Comparación de distribución de notas">
            {SCORES.map((score) => {
              const key = score.toFixed(1);
              const prevCount: number = stages[0][1].counts?.[key] ?? 0;
              const curCount: number = stages[1][1].counts?.[key] ?? 0;
              const prevShare = stages[0][1].n_rated ? prevCount / stages[0][1].n_rated : 0;
              const curShare = stages[1][1].n_rated ? curCount / stages[1][1].n_rated : 0;
              const active = hoveredScore === score;

              return (
                <li
                  key={score}
                  onMouseEnter={() => setHoveredScore(score)}
                  onMouseLeave={() => setHoveredScore(null)}
                  className="rounded-[var(--radius-sm)] px-2 py-1 transition-colors"
                  style={{ backgroundColor: active ? "var(--color-surface-raised)" : "transparent" }}
                >
                  <div className="tabular-nums flex items-center gap-2.5 text-xs" style={{ fontFamily: "var(--font-mono)" }}>
                    <span className="w-7 shrink-0 text-right font-semibold">{rating(score)}</span>
                    <div className="flex-1 space-y-1" aria-hidden>
                      <div className="h-1.5 w-full overflow-hidden rounded-full" style={{ backgroundColor: "var(--color-surface-raised)" }}>
                        <div
                          className="h-full rounded-full transition-[width] duration-300 ease-out"
                          style={{ width: `${(prevShare / topShare) * 100}%`, backgroundColor: "var(--color-lette-blue)" }}
                        />
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full" style={{ backgroundColor: "var(--color-surface-raised)" }}>
                        <div
                          className="h-full rounded-full transition-[width] duration-300 ease-out"
                          style={{ width: `${(curShare / topShare) * 100}%`, backgroundColor: "var(--color-lette-orange)" }}
                        />
                      </div>
                    </div>
                    <span className="w-28 shrink-0 text-right text-[11px]" style={muted}>
                      {active
                        ? `${percent(prevShare)} → ${percent(curShare)}`
                        : `${prevCount} → ${curCount}`}
                    </span>
                  </div>
                </li>
              );
            })}
          </ul>
        </Card>
      ) : (
        <div className={`grid items-start gap-3 ${both ? "sm:grid-cols-2" : ""}`}>
          {stages.map(([label, v], stageIdx) => {
            const barColor = both && stageIdx === 0 ? "var(--color-lette-blue)" : "var(--color-lette-orange)";
            return (
              <Card key={label} title={stages.length > 1 ? label : "Tus notas"}>
                <p className="tabular-nums mt-1 text-xs" style={muted}>
                  Media {rating(v.mean)} · {v.n_rated} con nota
                  {typeof v.share_liked === "number" ? ` · ${percent(v.share_liked)} con corazón` : ""}
                </p>
                {v.counts && (
                  <ul className="mt-3 space-y-1" aria-label={`Distribución de notas: ${label}`}>
                    {SCORES.map((score) => {
                      const n: number = v.counts[score.toFixed(1)] ?? 0;
                      const share = v.n_rated ? n / v.n_rated : 0;
                      const active = hoveredScore === score;
                      return (
                        <li
                          key={score}
                          onMouseEnter={() => setHoveredScore(score)}
                          onMouseLeave={() => setHoveredScore(null)}
                          className="tabular-nums flex items-center gap-2 rounded-[var(--radius-sm)] px-1.5 py-0.5 text-xs transition-colors"
                          style={{
                            fontFamily: "var(--font-mono)",
                            backgroundColor: active ? "var(--color-surface-raised)" : "transparent",
                          }}
                        >
                          <span className="w-6 shrink-0 text-right">{rating(score)}</span>
                          <span aria-hidden className="h-2 flex-1 overflow-hidden rounded-full" style={{ backgroundColor: "var(--color-surface-raised)" }}>
                            <span
                              className="block h-full rounded-full transition-[width] duration-300 ease-out"
                              style={{ width: `${(n / top) * 100}%`, backgroundColor: barColor }}
                            />
                          </span>
                          <span className="w-16 shrink-0 text-right" style={muted}>
                            {active ? percent(share) : n}
                          </span>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </Card>
            );
          })}
        </div>
      )}
    </Section>
  );
}

const INDICATORS: Record<string, string> = {
  rating: "Nota media",
  release_year: "Año de estreno",
  review_length: "Largo de las reseñas",
  rewatch: "Películas vueltas a ver",
  vote_percentile: "Popularidad de lo que ves",
  rated: "Películas con nota",
};

const NO_CUT: Record<string, string> = {
  too_short: "Todavía hay pocas películas con fecha de visionado para buscar un corte.",
  habit_only: "Cambiaron tus hábitos de registro, pero no hay un corte claro en lo que mirás o cómo lo puntuás.",
  no_candidates: "No encontramos ningún momento en que tu historial cambie de golpe.",
  no_agreement: "No hay un corte claro: los cambios que vimos aparecen en un solo indicador.",
  placebo: "No hay un corte claro: tus notas y elecciones no cambiaron de golpe más de lo que daría el azar.",
};

export function Cut({ facts, cutLabel, films }: { facts: EvidenceFact[]; cutLabel: string | null; films: Films }) {
  const fact = find(facts, "E2.cut");
  const v = values(fact);
  const accepted = v?.accepted ? (v.candidates ?? []).find((c: Values) => c.accepted && c.type === "taste" && c.date === v.cut_date) : null;
  return (
    <Section
      id="corte"
      title="Corte"
      empty={
        !accepted &&
        (cutLabel
          ? `Hay un corte en ${cutLabel}, pero no llegó el detalle de qué cambió.`
          : v
            ? (NO_CUT[v.reason as string] ?? "No encontramos un corte claro en tu historial.")
            : "Falta historial con fecha de visionado para buscar un corte.")
      }
    >
      {accepted && (
        <Card title={cutLabel ? `En ${cutLabel} cambió esto` : "Qué cambió en el corte"}>
          <ul className="mt-3 divide-y text-sm" style={{ borderColor: "var(--color-border)" }}>
            {Object.entries((accepted.changes ?? {}) as Record<string, string>).map(([name, text]) => (
              <li key={name} className="flex flex-wrap items-center justify-between gap-2 py-2 first:pt-0 last:pb-0">
                <span style={muted}>{INDICATORS[name] ?? name}</span>
                <span
                  className="tabular-nums rounded-full px-2.5 py-0.5 text-xs font-semibold"
                  style={{ ...surfaceRaised, fontFamily: "var(--font-mono)" }}
                >
                  {text.match(/[-\d.e]+ → [-\d.e]+/)?.[0].replace(/\./g, ",") ?? text}
                </span>
              </li>
            ))}
          </ul>
          {fact && fact.films.length > 0 && (
            <ExpandableFilmList
              summary={`Películas alrededor del corte (${fact.films.length})`}
              ids={fact.films.map((f) => f.tconst)}
              films={films}
            />
          )}
        </Card>
      )}
    </Section>
  );
}

const DECADE_LABELS: Record<string, string> = {
  "<1960": "Antes de 1960", "1960-79": "1960 a 1979", "1980-99": "1980 a 1999",
  "2000-09": "2000 a 2009", "2010-19": "2010 a 2019", ">=2020": "Desde 2020",
};

const DRIFT: Record<string, { label: string; format: (x: number) => string }> = {
  "E4.drift.franchise": { label: "Franquicias", format: percent },
  "E4.drift.language": { label: "Cine en inglés", format: percent },
  "E4.drift.votes_pct": { label: "Popularidad mediana (percentil)", format: (x) => String(Math.round(x * 100)) },
  "E4.drift.runtime": { label: "Duración mediana", format: (x) => `${Math.round(x)} min` },
};

export function Drift({ facts, children }: { facts: EvidenceFact[]; children?: ReactNode }) {
  const generalRows: { label: string; before: string; after: string; clear: boolean }[] = [];
  for (const [id, { label, format }] of Object.entries(DRIFT)) {
    const v = values(find(facts, id));
    if (v) generalRows.push({ label, before: format(v.previous), after: format(v.current), clear: Boolean(v.significant) });
  }
  const agreement = values(find(facts, "E7.agreement_by_stage"));
  if (agreement?.previous && agreement.current) {
    generalRows.push({
      label: "Coincidencia con IMDb (Spearman)",
      before: rating(agreement.previous.spearman),
      after: rating(agreement.current.spearman),
      clear: Boolean(agreement.change?.significant),
    });
  }
  const decades = values(find(facts, "E4.drift.decade"));
  const decadeRows = ((decades?.buckets as string[] | undefined) ?? []).map((bucket, i) => ({
    label: DECADE_LABELS[bucket] ?? bucket,
    beforeShare: decades!.previous[i] as number,
    afterShare: decades!.current[i] as number,
    clear: Boolean(decades!.significant_buckets?.includes(bucket)),
  }));
  const maxDecade = Math.max(0.05, ...decadeRows.flatMap((d) => [d.beforeShare, d.afterShare]));

  return (
    <Section id="deriva" title="Deriva">
      {generalRows.length === 0 && decadeRows.length === 0 ? (
        <p className="text-sm" style={muted}>Para comparar antes y ahora hace falta un corte con suficientes películas de cada lado.</p>
      ) : (
        <div className="space-y-3">
          {generalRows.length > 0 && (
            <Card title="Antes → ahora">
              <ul className="mt-3 divide-y text-sm" style={{ borderColor: "var(--color-border)" }}>
                {generalRows.map((row) => (
                  <li key={row.label} className="flex flex-wrap items-center justify-between gap-2 py-2 first:pt-0 last:pb-0">
                    <span className="flex flex-wrap items-center gap-2">
                      <span>{row.label}</span>
                      {row.clear && (
                        <span
                          className="rounded-full px-2 py-0.5 text-[11px] font-semibold"
                          style={{
                            backgroundColor: "color-mix(in srgb, var(--color-lette-orange) 14%, transparent)",
                            color: "var(--color-lette-orange-text)",
                          }}
                        >
                          cambio claro
                        </span>
                      )}
                    </span>
                    <span className="tabular-nums text-xs font-semibold" style={{ fontFamily: "var(--font-mono)" }}>
                      {row.before} → {row.after}
                    </span>
                  </li>
                ))}
              </ul>
            </Card>
          )}
          {decadeRows.length > 0 && (
            <Card
              title="Por época de estreno"
              subtitle={
                <span className="flex items-center gap-3 text-[11px]" style={muted}>
                  <span className="inline-flex items-center gap-1">
                    <span aria-hidden className="h-2 w-2 rounded-full" style={{ backgroundColor: "var(--color-lette-blue)" }} />
                    Antes
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span aria-hidden className="h-2 w-2 rounded-full" style={{ backgroundColor: "var(--color-lette-orange)" }} />
                    Ahora
                  </span>
                </span>
              }
            >
              <ul className="mt-3 space-y-2.5 text-sm">
                {decadeRows.map((row) => (
                  <li key={row.label}>
                    <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
                      <span className="flex items-center gap-2 font-medium">
                        <span>{row.label}</span>
                        {row.clear && (
                          <span
                            className="rounded-full px-2 py-0.5 text-[11px] font-semibold"
                            style={{
                              backgroundColor: "color-mix(in srgb, var(--color-lette-orange) 14%, transparent)",
                              color: "var(--color-lette-orange-text)",
                            }}
                          >
                            cambio claro
                          </span>
                        )}
                      </span>
                      <span className="tabular-nums" style={muted}>
                        {percent(row.beforeShare)} → {percent(row.afterShare)}
                      </span>
                    </div>
                    <div className="mt-1 space-y-1" aria-hidden>
                      <div className="h-1.5 w-full overflow-hidden rounded-full" style={{ backgroundColor: "var(--color-surface-raised)" }}>
                        <div
                          className="h-full rounded-full transition-[width] duration-300 ease-out"
                          style={{ width: `${(row.beforeShare / maxDecade) * 100}%`, backgroundColor: "var(--color-lette-blue)" }}
                        />
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full" style={{ backgroundColor: "var(--color-surface-raised)" }}>
                        <div
                          className="h-full rounded-full transition-[width] duration-300 ease-out"
                          style={{ width: `${(row.afterShare / maxDecade) * 100}%`, backgroundColor: "var(--color-lette-orange)" }}
                        />
                      </div>
                    </div>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      )}
      {children}
    </Section>
  );
}

export function Surprises({ facts, films }: { facts: EvidenceFact[]; films: Films }) {
  const fact = find(facts, "E6.surprises");
  const v = values(fact);
  const own = new Map(fact?.films.map((f) => [f.tconst, f.rating]));
  const note = (id: string) => {
    const score = own.get(id);
    return typeof score === "number" ? `tu nota ${rating(score)}` : undefined;
  };
  const groups = [
    ["Te gustaron más de lo esperado", v?.more_than_expected],
    ["Te gustaron menos de lo esperado", v?.less_than_expected],
  ].filter((group): group is [string, Values[]] => Boolean(group[1]?.length));
  return (
    <Section
      id="sorpresas"
      title="Sorpresas"
      empty={
        !groups.length &&
        (find(facts, "E5.taste.insufficient")
          ? "Las sorpresas se miden contra tu gusto, y todavía no hay notas suficientes para saber cuál es."
          : "Ninguna nota se aparta lo suficiente de lo que tu gusto predecía (hacen falta facetas de gusto para medirlo).")
      }
    >
      <div className="space-y-5">
        {groups.map(([title, items]) => (
          <div key={title}>
            <h3 className="text-sm font-bold">{title}</h3>
            <FilmList ids={items.map((item) => item.tconst)} films={films} note={note} />
          </div>
        ))}
      </div>
    </Section>
  );
}

export function Consensus({ facts, films = {} }: { facts: EvidenceFact[]; films?: Films }) {
  const groups = [
    ["Por encima de IMDb", values(find(facts, "E7.above_consensus"))?.gaps],
    ["Por debajo de IMDb", values(find(facts, "E7.below_consensus"))?.gaps],
  ].filter((group): group is [string, Values[]] => Boolean(group[1]?.length));
  const measured = facts.some((f) => f.id.startsWith("E7."));
  return (
    <Section
      id="consenso"
      title="Desviación del consenso"
      empty={
        !groups.length &&
        (measured
          ? "Ninguna de tus notas se aparta un punto o más de la de IMDb."
          : "Hacen falta al menos 8 películas puntuadas y muy votadas en IMDb para compararte.")
      }
    >
      <div className="space-y-5">
        {groups.map(([title, gaps]) => {
          const fallbackMeta: Record<string, { title?: string; year?: number | null; imdb?: number }> = {};
          const notes = new Map<string, string>();
          for (const g of gaps) {
            fallbackMeta[g.tconst] = { title: g.title ?? "Película sin título", imdb: g.imdb };
            notes.set(g.tconst, `Vos ${rating(g.rating)} · IMDb ${rating(g.imdb)}`);
          }
          return (
            <div key={title}>
              <h3 className="text-sm font-bold">{title}</h3>
              <FilmList
                ids={gaps.map((g) => g.tconst)}
                films={films}
                fallbackMeta={fallbackMeta}
                note={(id) => notes.get(id)}
              />
            </div>
          );
        })}
      </div>
    </Section>
  );
}

function BurstRow({ burst, films }: { burst: Values; films: Films }) {
  const [open, setOpen] = useState(false);
  return (
    <li className="rounded-[var(--radius-sm)] border p-3" style={surfaceRaised}>
      <details className="group" onToggle={(e) => setOpen(e.currentTarget.open)}>
        <summary className="flex cursor-pointer list-none items-center justify-between gap-2 font-medium">
          <span>
            {burst.name}
            <span className="tabular-nums ml-2 text-xs font-normal" style={muted}>
              {burst.count} películas · {burst.start.slice(0, 7)}
            </span>
          </span>
          <ChevronDown
            className="h-4 w-4 shrink-0 transition-transform duration-200 group-open:rotate-180"
            style={muted}
            aria-hidden="true"
          />
        </summary>
        {open && <FilmList ids={burst.tconsts ?? []} films={films} />}
      </details>
    </li>
  );
}

export function Obsessions({ facts, films }: { facts: EvidenceFact[]; films: Films }) {
  const rewatches = find(facts, "E8.rewatches");
  const bursts: Values[] = values(find(facts, "E8.bursts"))?.bursts ?? [];
  return (
    <Section
      id="obsesiones"
      title="Obsesiones"
      empty={
        !rewatches &&
        !bursts.length &&
        "No hay películas vueltas a ver ni maratones (tres o más del mismo director o saga en un mes)."
      }
    >
      {rewatches && (
        <Card title="Películas que volviste a ver">
          <p className="mt-1 text-sm" style={muted}>
            {values(rewatches)!.count} en total
            {values(rewatches)!.count_current_stage !== undefined && `, ${values(rewatches)!.count_current_stage} en tu etapa actual`}.
          </p>
          <FilmList ids={rewatches.films.map((f) => f.tconst)} films={films} />
        </Card>
      )}
      {bursts.length > 0 && (
        <Card title="Maratones">
          <ul className="mt-3 space-y-2 text-sm">
            {bursts.map((burst) => (
              <BurstRow key={`${burst.name}-${burst.start}`} burst={burst} films={films} />
            ))}
          </ul>
        </Card>
      )}
    </Section>
  );
}

const sentence = (words: string[]) => words.join(", ");

/** The E10.type fact said as a portrait item, so it can be confirmed like any other. */
export function watchlistItem(fact: EvidenceFact): PortraitItem {
  const v = fact.values as Values;
  const more: string[] = v.label_mismatch ? [] : (v.terms_toward ?? []);
  const less: string[] = v.terms_away ?? [];
  const tentative = v.tier === "probable";
  const core = more.length
    ? `agregás más películas del tipo ${sentence(more.slice(0, 5))}${less.length ? ` y menos del tipo ${sentence(less.slice(0, 3))}` : ""} que antes`
    : "cambió el tipo de películas que agregás";
  return {
    name: more.length ? `Agregás más: ${sentence(more.slice(0, 3))}` : "Lo que sumás a tu watchlist",
    description: tentative ? `Parece que ${core}. ¿Es así?` : `${core[0].toUpperCase()}${core.slice(1)}.`,
    evidence_ids: [fact.id],
    films: fact.films.map((f) => f.tconst),
    tentative,
  };
}

export function Watchlist({
  facts,
  films,
  renderItem,
}: {
  facts: EvidenceFact[];
  films: Films;
  renderItem: (item: PortraitItem) => ReactNode;
}) {
  const recent = values(find(facts, "E10.recent_adds"));
  const holesFact = find(facts, "E10.rabbit_holes");
  const holes = values(holesFact);
  const types = facts.filter((f) => f.id.startsWith("E10.type.c")).map(watchlistItem);
  const short = values(find(facts, "E10.type_insufficient"));
  return (
    <Section
      id="watchlist"
      title="Watchlist"
      empty={
        !facts.some((f) => f.id.startsWith("E10.")) &&
        "Hacen falta al menos 30 películas agregadas a tu watchlist en los últimos 12 meses."
      }
    >
      {recent && (
        <Card title="Agregadas en el último año">
          <p className="tabular-nums mt-1 text-sm">
            {recent.recent.n} películas{recent.recent.median_year ? `, estreno mediano ${Math.round(recent.recent.median_year)}` : ""}
            <span style={muted}>
              {recent.older?.n ? ` (antes: ${recent.older.n}${recent.older.median_year ? `, ${Math.round(recent.older.median_year)}` : ""})` : ""}
            </span>
          </p>
        </Card>
      )}
      {holes && (
        <Card title="Madrigueras">
          <p className="mt-1 text-sm" style={muted}>
            {holes.count} veces sumaste a la watchlist algo del mismo director, guionista o saga de lo que acababas de ver.
          </p>
          <FilmList ids={holesFact!.films.map((f) => f.tconst)} films={films} />
        </Card>
      )}
      {types.map((item) => (
        <div key={item.evidence_ids[0]}>{renderItem(item)}</div>
      ))}
      {!types.length && (
        <p className="text-sm" style={muted}>
          {short
            ? `Para saber qué tipo de película sumás más que antes hacen falta más agregadas con fecha (recientes: ${short.n_recent}, anteriores: ${short.n_previous}).`
            : facts.some((f) => f.id === "E10.type_summary")
              ? "El tipo de película que agregás no cambió respecto de antes."
              : ""}
        </p>
      )}
    </Section>
  );
}
