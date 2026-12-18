"use client";

import { useState } from "react";
import { explainFilm } from "@/lib/api";
import type { FilmCard } from "@/lib/types";

type State = { status: "idle" | "loading" | "error" } | { status: "done"; text: string };

export function WhyThisFilm({ film, why }: { film: FilmCard; why: string }) {
  const [state, setState] = useState<State>({ status: "idle" });

  const ask = () => {
    setState({ status: "loading" });
    explainFilm(film, why).then(
      (text) => setState({ status: "done", text }),
      () => setState({ status: "error" }),
    );
  };

  if (state.status === "done") {
    return (
      <p className="whitespace-pre-line text-sm leading-relaxed" style={{ color: "var(--color-text)" }}>
        {state.text}
      </p>
    );
  }
  return (
    <div className="flex flex-wrap items-center gap-2">
      <button
        type="button"
        onClick={ask}
        disabled={state.status === "loading"}
        className="min-h-11 cursor-pointer rounded-full border px-4 text-xs font-semibold disabled:cursor-wait disabled:opacity-60"
        style={{ borderColor: "var(--color-border)", color: "var(--color-text)" }}
      >
        {state.status === "loading" ? "Pensando…" : "¿Por qué esta?"}
      </button>
      {state.status === "error" && (
        <span role="alert" className="text-xs" style={{ color: "var(--color-text-muted)" }}>
          No pudimos pedir la explicación. Probá de nuevo.
        </span>
      )}
    </div>
  );
}
