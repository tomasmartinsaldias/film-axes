"use client";

import { AlertCircle, ArrowRight, Compass, RefreshCw, SlidersHorizontal, Upload } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { BinaryDuelCard } from "@/components/BinaryDuelCard";
import { IdentityCard } from "@/components/IdentityCard";
import { ApiClientError, coldStartStep, getAxesMeta } from "@/lib/api";
import {
  loadColdStartSession,
  loadProfileView,
  saveColdStartSession,
  saveProfileView,
} from "@/lib/storage";
import type { AxisMeta, BayesState, DuelChoice, DuelPair, ProfileView } from "@/lib/types";

type ViewMode = "landing" | "duel" | "profile";

export default function HomePage() {
  const [axesMeta, setAxesMeta] = useState<AxisMeta[]>([]);
  const [mode, setMode] = useState<ViewMode>("landing");
  const [bayesState, setBayesState] = useState<BayesState | null>(null);
  const [duel, setDuel] = useState<DuelPair | null>(null);
  const [profile, setProfile] = useState<ProfileView | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadMeta = useCallback(async () => {
    try {
      setErrorMsg(null);
      const axes = await getAxesMeta();
      setAxesMeta(axes);
    } catch (err) {
      const detail =
        err instanceof ApiClientError
          ? err.message
          : "No pudimos conectar con el backend. Levantá `uvicorn backend.app:app --reload` en la raíz del repo.";
      setErrorMsg(detail);
    }
  }, []);

  useEffect(() => {
    void loadMeta();
    const savedProfile = loadProfileView();
    if (savedProfile) {
      setProfile(savedProfile);
      setMode("profile");
      return;
    }
    const savedColdStart = loadColdStartSession();
    if (savedColdStart?.duel) {
      setBayesState(savedColdStart.state);
      setDuel(savedColdStart.duel);
      setMode("duel");
    }
  }, [loadMeta]);

  const startColdStart = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await coldStartStep(null, null);
      setBayesState(resp.state);
      setDuel(resp.duel);
      setProfile(resp.result);
      if (resp.result) {
        saveProfileView(resp.result);
        saveColdStartSession(null);
        setMode("profile");
      } else {
        saveProfileView(null);
        saveColdStartSession({ state: resp.state, duel: resp.duel });
        setMode("duel");
      }
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "No se pudo iniciar el test. Verificá que el backend esté corriendo.",
      );
    } finally {
      setBusy(false);
    }
  };

  const handleAnswer = async (choice: DuelChoice, seen: string[]) => {
    if (!bayesState || !duel) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await coldStartStep(bayesState, {
        pair_id: duel.pair_id,
        choice,
        seen,
      });
      setBayesState(resp.state);
      setDuel(resp.duel);
      if (resp.result) {
        setProfile(resp.result);
        saveProfileView(resp.result);
        saveColdStartSession(null);
        setMode("profile");
      } else {
        saveColdStartSession({ state: resp.state, duel: resp.duel });
      }
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "Falló el envío de la respuesta. Intentá de nuevo.",
      );
    } finally {
      setBusy(false);
    }
  };

  const handleRestart = () => {
    saveProfileView(null);
    saveColdStartSession(null);
    setProfile(null);
    setBayesState(null);
    setDuel(null);
    setMode("landing");
    void startColdStart();
  };

  return (
    <div className="space-y-8">
      {errorMsg && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 border p-4 text-sm"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            borderRadius: "var(--radius-md)",
            color: "var(--color-text)",
          }}
        >
          <span className="inline-flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" style={{ color: "var(--color-accent)" }} />
            {errorMsg}
          </span>
          <button
            type="button"
            onClick={() => void loadMeta()}
            className="inline-flex items-center gap-1.5 border px-3 py-1 text-xs font-medium"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Reintentar
          </button>
        </div>
      )}

      {mode === "duel" && duel && (
        <BinaryDuelCard duel={duel} busy={busy} onAnswer={handleAnswer} />
      )}

      {mode === "profile" && profile && axesMeta.length > 0 && (
        <IdentityCard profile={profile} axesMeta={axesMeta} onRestart={handleRestart} />
      )}

      {mode === "profile" && profile && axesMeta.length === 0 && !errorMsg && (
        <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
          Cargando etiquetas de los ejes...
        </p>
      )}

      {mode === "landing" && (
        <div className="space-y-10">
          <section className="max-w-3xl space-y-5">
            <h1
              className="text-4xl leading-tight font-semibold tracking-tight sm:text-5xl"
              style={{ fontFamily: "var(--font-display)", letterSpacing: "-0.025em" }}
            >
              Elegí películas por tu sensibilidad, no por lo que está de moda.
            </h1>
            <p className="text-base leading-relaxed sm:text-lg" style={{ color: "var(--color-text-muted)" }}>
              En lugar de encerrarte en géneros planos o rankings de popularidad, ubicamos tu gusto
              en siete ejes estéticos y narrativos y te explicamos exactamente por qué aparece cada
              título.
            </p>

            <div className="flex flex-wrap gap-3 pt-2">
              <button
                type="button"
                disabled={busy}
                onClick={() => void startColdStart()}
                className="inline-flex items-center gap-2 px-5 py-3 text-sm font-semibold transition-opacity hover:opacity-90 disabled:cursor-wait disabled:opacity-60"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Compass className="h-4 w-4" />
                {busy ? "Preparando duelos..." : "Test rápido de 30 segundos"}
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                type="button"
                disabled
                className="inline-flex cursor-not-allowed items-center gap-2 border px-5 py-3 text-sm font-medium opacity-70"
                style={{
                  backgroundColor: "var(--color-surface)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Upload className="h-4 w-4" />
                Importar exportación de Letterboxd (Gate 3)
              </button>
            </div>
          </section>

          <section className="grid gap-4 md:grid-cols-3">
            <article
              className="space-y-2 border p-5"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-lg)",
              }}
            >
              <SlidersHorizontal className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              <h2 className="text-lg font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                7 ejes interpretables
              </h2>
              <p className="text-sm leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
                Artificio, mito, tracción, opacidad, catarsis, tono lúdico y escala. Ningún polo es
                mejor que otro: miden tu forma de mirar cine.
              </p>
            </article>

            <article
              className="space-y-2 border p-5"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-lg)",
              }}
            >
              <Compass className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              <h2 className="text-lg font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                Tres carriles de descubrimiento
              </h2>
              <p className="text-sm leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
                Zona óptima, fuera de tu radar para rescatar joyas ocultas y un paso afuera para
                abrir tu mapa sin perder afinidad.
              </p>
            </article>

            <article
              className="space-y-2 border p-5"
              style={{
                backgroundColor: "var(--color-surface)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-lg)",
              }}
            >
              <Upload className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              <h2 className="text-lg font-semibold" style={{ fontFamily: "var(--font-display)" }}>
                Privacidad sin login
              </h2>
              <p className="text-sm leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
                Tu perfil vive en tu navegador. Si importás Letterboxd, el zip se procesa en
                memoria y se descarta en el acto.
              </p>
            </article>
          </section>
        </div>
      )}
    </div>
  );
}
