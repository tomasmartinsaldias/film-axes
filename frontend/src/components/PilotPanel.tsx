"use client";

import { Check, ClipboardList, Download, Plus, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { AXES, type Lanes, type ProfileView, type Vec7 } from "@/lib/types";

export interface PilotEvaluationRow {
  participant_id: string;
  mode: "import" | "coldstart";
  face_validity: number;
  archetype_ok: boolean;
  lane: string;
  tconst: string;
  want_to_watch: boolean;
}

export interface PilotVectorRow {
  participant_id: string;
  source: "coldstart" | "import";
  u: Vec7;
}

interface PilotPanelProps {
  profile: ProfileView;
  lanes: Lanes | null;
}

const STORAGE_KEY = "film-axes:pilot-session-v1";

function csvEscape(value: string | number | boolean): string {
  const str = String(value);
  return /[",\n]/.test(str) ? `"${str.replace(/"/g, '""')}"` : str;
}

export function buildPilotCsv(rows: PilotEvaluationRow[]): string {
  const header = "participant_id,mode,face_validity,archetype_ok,lane,tconst,want_to_watch";
  const body = rows.map((r) =>
    [
      r.participant_id,
      r.mode,
      r.face_validity,
      r.archetype_ok ? "true" : "false",
      r.lane,
      r.tconst,
      r.want_to_watch ? "true" : "false",
    ]
      .map(csvEscape)
      .join(","),
  );
  return [header, ...body].join("\n") + "\n";
}

export function buildPilotVectorsCsv(rows: PilotVectorRow[]): string {
  const header = `participant_id,source,${AXES.join(",")}`;
  const body = rows.map((r) =>
    [r.participant_id, r.source, ...r.u.map((v) => v.toFixed(6))].map(csvEscape).join(","),
  );
  return [header, ...body].join("\n") + "\n";
}

function downloadCsv(filename: string, content: string): void {
  const blob = new Blob([content], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function PilotPanel({ profile, lanes }: PilotPanelProps) {
  const [participantId, setParticipantId] = useState("p01");
  const [faceValidity, setFaceValidity] = useState(4);
  const [archetypeOk, setArchetypeOk] = useState(true);
  const [wantToWatch, setWantToWatch] = useState<Record<string, boolean>>({});
  const [rows, setRows] = useState<PilotEvaluationRow[]>([]);
  const [vectorRows, setVectorRows] = useState<PilotVectorRow[]>([]);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as {
          rows?: PilotEvaluationRow[];
          vectorRows?: PilotVectorRow[];
        };
        if (Array.isArray(parsed.rows)) setRows(parsed.rows);
        if (Array.isArray(parsed.vectorRows)) setVectorRows(parsed.vectorRows);
      }
    } catch {
      // Ignore storage errors
    }
  }, []);

  const persist = (nextRows: PilotEvaluationRow[], nextVectors: PilotVectorRow[]) => {
    setRows(nextRows);
    setVectorRows(nextVectors);
    try {
      window.localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ rows: nextRows, vectorRows: nextVectors }),
      );
    } catch {
      // Ignore storage errors
    }
  };

  const laneEntries: Array<{ key: string; label: string; tconsts: Array<{ tconst: string; title: string }> }> =
    lanes
      ? [
          {
            key: "optimal",
            label: "Zona Óptima",
            tconsts: lanes.optimal.map((c) => ({ tconst: c.film.tconst, title: c.film.title })),
          },
          {
            key: "new_releases",
            label: "Estrenos",
            tconsts: (lanes.new_releases ?? []).map((c) => ({
              tconst: c.film.tconst,
              title: c.film.title,
            })),
          },
          {
            key: "off_radar",
            label: "Fuera de Radar",
            tconsts: lanes.off_radar.map((c) => ({ tconst: c.film.tconst, title: c.film.title })),
          },
          {
            key: "stretch",
            label: "Un Paso Afuera",
            tconsts: lanes.stretch.map((c) => ({ tconst: c.film.tconst, title: c.film.title })),
          },
          {
            key: "watchlist",
            label: "Watchlist",
            tconsts: lanes.watchlist.map((c) => ({ tconst: c.film.tconst, title: c.film.title })),
          },
        ].filter((lane) => lane.tconsts.length > 0)
      : [];

  const captureVector = () => {
    const cleanId = participantId.trim() || "p01";
    const filtered = vectorRows.filter(
      (v) => !(v.participant_id === cleanId && v.source === profile.user.source),
    );
    const nextVectors = [
      ...filtered,
      { participant_id: cleanId, source: profile.user.source, u: profile.user.u },
    ];
    persist(rows, nextVectors);
    setStatusMsg(`Vector (${profile.user.source}) guardado para ${cleanId}.`);
  };

  const captureEvaluation = () => {
    const cleanId = participantId.trim() || "p01";
    const mode = profile.user.source;
    const newEvalRows: PilotEvaluationRow[] = [];
    for (const lane of laneEntries) {
      for (const item of lane.tconsts) {
        newEvalRows.push({
          participant_id: cleanId,
          mode,
          face_validity: faceValidity,
          archetype_ok: archetypeOk,
          lane: lane.key,
          tconst: item.tconst,
          want_to_watch: Boolean(wantToWatch[`${lane.key}:${item.tconst}`]),
        });
      }
    }
    const filteredEval = rows.filter((r) => !(r.participant_id === cleanId && r.mode === mode));
    const filteredVectors = vectorRows.filter(
      (v) => !(v.participant_id === cleanId && v.source === mode),
    );
    const nextEval = [...filteredEval, ...newEvalRows];
    const nextVectors = [
      ...filteredVectors,
      { participant_id: cleanId, source: mode, u: profile.user.u },
    ];
    persist(nextEval, nextVectors);
    setStatusMsg(
      `Guardadas ${newEvalRows.length} filas de evaluación y vector (${mode}) para ${cleanId}.`,
    );
  };

  return (
    <section
      aria-label="Registro del estudio piloto"
      className="mx-auto max-w-6xl space-y-4 border p-5"
      style={{
        backgroundColor: "var(--color-surface)",
        borderColor: "var(--color-accent)",
        borderRadius: "var(--radius-lg)",
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-0.5">
          <h2
            className="inline-flex items-center gap-2 text-lg font-semibold"
            style={{ fontFamily: "var(--font-display)" }}
          >
            <ClipboardList className="h-4 w-4" style={{ color: "var(--color-accent)" }} />
            Modo Piloto (§7.4 · sin PII)
          </h2>
          <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
            Anotá validez aparente, arquetipo y «La quiero ver» para exportar{" "}
            <code className="tabular-nums">reports/pilot.csv</code> y{" "}
            <code className="tabular-nums">reports/pilot_vectors.csv</code>.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={rows.length === 0}
            onClick={() => downloadCsv("pilot.csv", buildPilotCsv(rows))}
            className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-semibold disabled:opacity-40"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <Download className="h-3.5 w-3.5" />
            Descargar pilot.csv ({rows.length})
          </button>

          <button
            type="button"
            disabled={vectorRows.length === 0}
            onClick={() => downloadCsv("pilot_vectors.csv", buildPilotVectorsCsv(vectorRows))}
            className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-semibold disabled:opacity-40"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <Download className="h-3.5 w-3.5" />
            Descargar pilot_vectors.csv ({vectorRows.length})
          </button>

          {(rows.length > 0 || vectorRows.length > 0) && (
            <button
              type="button"
              onClick={() => {
                persist([], []);
                setStatusMsg("Registros locales limpiados.");
              }}
              className="inline-flex items-center gap-1 border px-2.5 py-1.5 text-xs"
              style={{
                backgroundColor: "transparent",
                borderColor: "var(--color-border)",
                color: "var(--color-text-muted)",
                borderRadius: "var(--radius-sm)",
              }}
            >
              <Trash2 className="h-3.5 w-3.5" />
              Limpiar
            </button>
          )}
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-4">
        <label className="space-y-1 text-xs">
          <span style={{ color: "var(--color-text-muted)" }}>ID anónimo</span>
          <input
            type="text"
            value={participantId}
            onChange={(e) => setParticipantId(e.target.value)}
            className="w-full border px-2.5 py-1.5 text-xs tabular-nums"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          />
        </label>

        <label className="space-y-1 text-xs">
          <span style={{ color: "var(--color-text-muted)" }}>Face validity (1–5)</span>
          <select
            value={faceValidity}
            onChange={(e) => setFaceValidity(Number(e.target.value))}
            className="w-full border px-2.5 py-1.5 text-xs tabular-nums"
            style={{
              backgroundColor: "var(--color-background)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            {[1, 2, 3, 4, 5].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>

        <label className="flex items-end gap-2 pb-1.5 text-xs">
          <input
            type="checkbox"
            checked={archetypeOk}
            onChange={(e) => setArchetypeOk(e.target.checked)}
          />
          <span>Arquetipo reconocido ({profile.archetype.name})</span>
        </label>

        <div className="flex items-end gap-2">
          <button
            type="button"
            onClick={captureVector}
            className="inline-flex items-center gap-1 border px-2.5 py-1.5 text-xs font-medium"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <Plus className="h-3.5 w-3.5" />
            Solo vector ({profile.user.source})
          </button>

          <button
            type="button"
            onClick={captureEvaluation}
            className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-semibold"
            style={{
              backgroundColor: "var(--color-accent)",
              color: "var(--color-accent-contrast)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <Check className="h-3.5 w-3.5" />
            Guardar participante
          </button>
        </div>
      </div>

      {laneEntries.length > 0 && (
        <div className="space-y-2 border-t pt-3" style={{ borderColor: "var(--color-border)" }}>
          <p className="text-xs font-medium" style={{ color: "var(--color-text-muted)" }}>
            Marcá «La quiero ver» por película recomendada:
          </p>
          <div className="grid gap-3 md:grid-cols-2">
            {laneEntries.map((lane) => (
              <div
                key={lane.key}
                className="space-y-1.5 border p-3"
                style={{
                  backgroundColor: "var(--color-background)",
                  borderColor: "var(--color-border)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <p className="text-xs font-semibold" style={{ color: "var(--color-text)" }}>
                  {lane.label}
                </p>
                <ul className="space-y-1 text-xs">
                  {lane.tconsts.map((item) => {
                    const key = `${lane.key}:${item.tconst}`;
                    return (
                      <li key={key}>
                        <label className="flex cursor-pointer items-center gap-2">
                          <input
                            type="checkbox"
                            checked={Boolean(wantToWatch[key])}
                            onChange={(e) =>
                              setWantToWatch((prev) => ({
                                ...prev,
                                [key]: e.target.checked,
                              }))
                            }
                          />
                          <span className="truncate">{item.title}</span>
                        </label>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ))}
          </div>
        </div>
      )}

      {statusMsg && (
        <p className="text-xs font-medium" style={{ color: "var(--color-accent)" }}>
          {statusMsg}
        </p>
      )}
    </section>
  );
}
