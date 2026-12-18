// The measurements that come straight from `viewer.evidence.facts` (ids E*, D-255).
import type { ReactNode } from "react";
import type { EvidenceFact, PortraitItem } from "@/lib/types";
import { FilmList, Heading, cardClass, muted, percent, rating, surface, type Films } from "./RetratoParts";

/* eslint-disable @typescript-eslint/no-explicit-any -- `values` is free-form per fact id */
type Values = Record<string, any>;

const find = (facts: EvidenceFact[], id: string) => facts.find((f) => f.id === id);
const values = (fact: EvidenceFact | undefined): Values | undefined => fact?.values as Values | undefined;

export function Section({ title, empty, children }: { title: string; empty?: string | false; children?: ReactNode }) {
  return (
    <section aria-label={title} className="space-y-3">
      <Heading>{title}</Heading>
      {empty ? <p className="text-sm" style={muted}>{empty}</p> : children}
    </section>
  );
}

const Card = ({ title, children }: { title: string; children: ReactNode }) => (
  <div className={cardClass} style={surface}>
    <h3 className="text-sm font-bold">{title}</h3>
    {children}
  </div>
);

export function Calibration({ facts }: { facts: EvidenceFact[] }) {
  const stages = (
    [
      ["Antes", values(find(facts, "E1.calibration.previous"))],
      ["Ahora", values(find(facts, "E1.calibration.current"))],
    ] as [string, Values | undefined][]
  ).filter((stage): stage is [string, Values] => Boolean(stage[1]?.n_rated));
  const top = Math.max(1, ...stages.flatMap(([, v]) => Object.values((v.counts ?? {}) as Record<string, number>)));
  return (
    <Section title="Calibración" empty={!stages.length && "No hay películas con nota para medir cómo puntuás."}>
      <div className="grid items-start gap-3 sm:grid-cols-2">
        {stages.map(([label, v]) => (
          <Card key={label} title={stages.length > 1 ? label : "Tus notas"}>
            <p className="tabular-nums mt-1 text-xs" style={muted}>
              Media {rating(v.mean)} · {v.n_rated} con nota
              {typeof v.share_liked === "number" ? ` · ${percent(v.share_liked)} con corazón` : ""}
            </p>
            {v.counts && (
              <ul className="mt-2 space-y-1" aria-label={`Distribución de notas: ${label}`}>
                {Array.from({ length: 10 }, (_, i) => (i + 1) / 2).map((score) => {
                  const n: number = v.counts[score.toFixed(1)] ?? 0;
                  return (
                    <li key={score} className="tabular-nums flex items-center gap-2 text-xs" style={{ fontFamily: "var(--font-mono)" }}>
                      <span className="w-6 shrink-0 text-right">{rating(score)}</span>
                      <span aria-hidden className="h-2 flex-1">
                        <span className="block h-full rounded-full" style={{ width: `${(n / top) * 100}%`, backgroundColor: "var(--color-lette-orange)" }} />
                      </span>
                      <span className="w-8 shrink-0 text-right" style={muted}>{n}</span>
                    </li>
                  );
                })}
              </ul>
            )}
          </Card>
        ))}
      </div>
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
          <ul className="mt-2 space-y-1 text-sm">
            {Object.entries((accepted.changes ?? {}) as Record<string, string>).map(([name, text]) => (
              <li key={name} className="flex justify-between gap-3">
                <span style={muted}>{INDICATORS[name] ?? name}</span>
                <span className="tabular-nums text-right" style={{ fontFamily: "var(--font-mono)" }}>
                  {text.match(/[-\d.e]+ → [-\d.e]+/)?.[0].replace(/\./g, ",") ?? text}
                </span>
              </li>
            ))}
          </ul>
          {fact && fact.films.length > 0 && (
            <details className="mt-2">
              <summary className="cursor-pointer text-xs font-semibold" style={{ color: "var(--color-lette-orange-text)" }}>
                Películas alrededor del corte
              </summary>
              <FilmList ids={fact.films.map((f) => f.tconst)} films={films} />
            </details>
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
  const rows: { label: string; before: string; after: string; clear: boolean }[] = [];
  for (const [id, { label, format }] of Object.entries(DRIFT)) {
    const v = values(find(facts, id));
    if (v) rows.push({ label, before: format(v.previous), after: format(v.current), clear: Boolean(v.significant) });
  }
  const agreement = values(find(facts, "E7.agreement_by_stage"));
  if (agreement?.previous && agreement.current) {
    rows.push({
      label: "Coincidencia con IMDb (Spearman)",
      before: rating(agreement.previous.spearman),
      after: rating(agreement.current.spearman),
      clear: Boolean(agreement.change?.significant),
    });
  }
  const decades = values(find(facts, "E4.drift.decade"));
  (decades?.buckets as string[] | undefined)?.forEach((bucket, i) => {
    rows.push({
      label: DECADE_LABELS[bucket] ?? bucket,
      before: percent(decades!.previous[i]),
      after: percent(decades!.current[i]),
      clear: Boolean(decades!.significant_buckets?.includes(bucket)),
    });
  });
  return (
    <Section title="Deriva">
      {rows.length === 0 ? (
        <p className="text-sm" style={muted}>Para comparar antes y ahora hace falta un corte con suficientes películas de cada lado.</p>
      ) : (
        <Card title="Antes → ahora">
          <ul className="mt-2 space-y-2 text-sm">
            {rows.map((row) => (
              <li key={row.label} className="flex flex-wrap items-baseline justify-between gap-x-3">
                <span>
                  {row.label}
                  {row.clear && <span className="ml-2 text-xs font-semibold" style={{ color: "var(--color-lette-orange-text)" }}>cambio claro</span>}
                </span>
                <span className="tabular-nums" style={{ fontFamily: "var(--font-mono)" }}>{row.before} → {row.after}</span>
              </li>
            ))}
          </ul>
        </Card>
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
      title="Sorpresas"
      empty={
        !groups.length &&
        (find(facts, "E5.taste.insufficient")
          ? "Las sorpresas se miden contra tu gusto, y todavía no hay notas suficientes para saber cuál es."
          : "Ninguna nota se aparta lo suficiente de lo que tu gusto predecía (hacen falta facetas de gusto para medirlo).")
      }
    >
      <div className="grid items-start gap-3 sm:grid-cols-2">
        {groups.map(([title, items]) => (
          <Card key={title} title={title}>
            <FilmList ids={items.map((item) => item.tconst)} films={films} note={note} />
          </Card>
        ))}
      </div>
    </Section>
  );
}

export function Consensus({ facts }: { facts: EvidenceFact[] }) {
  const groups = [
    ["Por encima de IMDb", values(find(facts, "E7.above_consensus"))?.gaps],
    ["Por debajo de IMDb", values(find(facts, "E7.below_consensus"))?.gaps],
  ].filter((group): group is [string, Values[]] => Boolean(group[1]?.length));
  const measured = facts.some((f) => f.id.startsWith("E7."));
  return (
    <Section
      title="Desviación del consenso"
      empty={
        !groups.length &&
        (measured
          ? "Ninguna de tus notas se aparta un punto o más de la de IMDb."
          : "Hacen falta al menos 8 películas puntuadas y muy votadas en IMDb para compararte.")
      }
    >
      <div className="grid items-start gap-3 sm:grid-cols-2">
        {groups.map(([title, gaps]) => (
          <Card key={title} title={title}>
            <ul className="mt-2 space-y-1 text-sm">
              {gaps.map((g) => (
                <li key={g.tconst}>
                  {g.title ?? "Película sin título"}
                  <span className="tabular-nums" style={muted}> · tu nota {rating(g.rating)} · IMDb {rating(g.imdb)}</span>
                </li>
              ))}
            </ul>
          </Card>
        ))}
      </div>
    </Section>
  );
}

export function Obsessions({ facts, films }: { facts: EvidenceFact[]; films: Films }) {
  const rewatches = find(facts, "E8.rewatches");
  const bursts: Values[] = values(find(facts, "E8.bursts"))?.bursts ?? [];
  return (
    <Section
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
          <ul className="mt-2 space-y-2 text-sm">
            {bursts.map((burst) => (
              <li key={`${burst.name}-${burst.start}`}>
                <details>
                  <summary className="cursor-pointer">
                    {burst.name}
                    <span className="tabular-nums" style={muted}> · {burst.count} películas · {burst.start.slice(0, 7)}</span>
                  </summary>
                  <FilmList ids={burst.tconsts ?? []} films={films} />
                </details>
              </li>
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
