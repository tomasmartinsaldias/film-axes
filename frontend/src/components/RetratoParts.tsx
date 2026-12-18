import type { ReactNode } from "react";
import type { ViewerHistoryView } from "@/lib/types";

export type Films = ViewerHistoryView["films"];

export const muted = { color: "var(--color-text-muted)" };
export const surface = { backgroundColor: "var(--color-surface)", borderColor: "var(--color-border)" };
export const cardClass = "rounded-[var(--radius-md)] border p-4";

export const rating = (value: number) => value.toLocaleString("es-AR", { maximumFractionDigits: 2 });
export const percent = (share: number) => `${Math.round(share * 100)} %`;

export function Heading({ children }: { children: ReactNode }) {
  return (
    <h2 className="text-xl font-semibold" style={{ fontFamily: "var(--font-display)" }}>
      {children}
    </h2>
  );
}

/** Lists the films the history view has a title for, and says how many it has not. */
export function FilmList({ ids, films, note }: { ids: string[]; films: Films; note?: (id: string) => string | undefined }) {
  if (!ids.length) return null;
  const known = ids.filter((id) => films[id]);
  const unknown = ids.length - known.length;
  return (
    <ul className="mt-2 space-y-1 text-sm">
      {known.map((id) => (
        <li key={id}>
          {films[id].title}
          {films[id].year ? <span className="tabular-nums" style={muted}> · {films[id].year}</span> : null}
          {note?.(id) ? <span className="tabular-nums" style={muted}> · {note(id)}</span> : null}
        </li>
      ))}
      {unknown > 0 && (
        <li style={muted}>{unknown === 1 ? "1 película sin título disponible" : `${unknown} películas sin título disponible`}</li>
      )}
    </ul>
  );
}
