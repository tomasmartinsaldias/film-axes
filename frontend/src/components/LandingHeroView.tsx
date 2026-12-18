"use client";

import { ArrowRight, FileArchive, MessageSquare, Search } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { LetteMetamorphosisHero } from "./LetteMetamorphosisHero";

export const LANDING_TRIGGER_PLACEHOLDERS = [
  "¿Para qué estás hoy?",
  "Una de robos que no sea tan solemne...",
  "Algo estilo Drive, nocturno y con buena música...",
  "Un thriller psicológico atrapante en menos de dos horas...",
  "Algo sobre la culpa y segundas oportunidades, sin golpes bajos...",
] as const;

const PLACEHOLDER_INTERVAL_MS = 3200;
const SWAP_FADE_MS = 220;

export function LandingHeroView() {
  const router = useRouter();
  const [placeholderIndex, setPlaceholderIndex] = useState(0);
  const [isSwapping, setIsSwapping] = useState(false);

  useEffect(() => {
    if (
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      return;
    }

    let fadeTimer: number | undefined;
    const interval = window.setInterval(() => {
      setIsSwapping(true);
      fadeTimer = window.setTimeout(() => {
        setPlaceholderIndex((prev) => (prev + 1) % LANDING_TRIGGER_PLACEHOLDERS.length);
        setIsSwapping(false);
      }, SWAP_FADE_MS);
    }, PLACEHOLDER_INTERVAL_MS);

    return () => {
      window.clearInterval(interval);
      if (fadeTimer !== undefined) {
        window.clearTimeout(fadeTimer);
      }
    };
  }, []);

  const handleTriggerClick = () => {
    router.push("/onboarding");
  };

  const activePlaceholder = LANDING_TRIGGER_PLACEHOLDERS[placeholderIndex];

  return (
    <section
      aria-label="Inicio de Lette"
      className="relative flex min-h-dvh w-full flex-col justify-between px-5 py-6 sm:px-8 sm:py-10"
      style={{ backgroundColor: "var(--color-background)" }}
    >
      <div className="mx-auto flex w-full max-w-4xl flex-1 flex-col items-center justify-center text-center">
        {/* Centered brand metamorphosis: faceless caterpillar -> flapping translucent butterfly */}
        <div className="mb-4 flex flex-col items-center gap-1">
          <LetteMetamorphosisHero className="h-24 w-40 sm:h-28 sm:w-44" />
          <span
            className="text-2xl leading-none font-semibold tracking-tight text-[var(--color-text)] sm:text-3xl"
            style={{ fontFamily: "var(--font-display)", letterSpacing: "-0.02em" }}
          >
            Lette
          </span>
        </div>

        <h1
          className="mt-2 max-w-2xl text-3xl leading-[1.08] font-semibold tracking-tight text-[var(--color-text)] sm:text-5xl"
          style={{ fontFamily: "var(--font-display)", letterSpacing: "-0.03em" }}
        >
          Encontrá qué ver por lo que cuenta.
        </h1>

        <p className="mt-3 max-w-[56ch] text-sm leading-relaxed text-[var(--color-text-muted)] sm:text-base">
          Un copiloto cinéfilo que lee tramas, pasajes y etiquetas reales del catálogo para explicarte cada película con un porqué concreto.
        </p>

        {/* Big Google-style central input matching the editorial bottom-rule bar */}
        <div className="mt-8 w-full max-w-3xl">
          <button
            type="button"
            onClick={handleTriggerClick}
            aria-label="Abrir configuración de gustos para empezar con el Copiloto"
            className="group flex min-h-[68px] w-full cursor-text items-center justify-between gap-4 border border-[var(--color-border)] border-b-2 border-b-[var(--color-lette-orange)] bg-[var(--color-surface)] px-4 py-3 text-left transition-all duration-200 hover:border-[var(--color-text-muted)] hover:border-b-[var(--color-lette-orange)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-lette-orange)] sm:min-h-[76px] sm:px-6"
            style={{
              boxShadow: "0 18px 34px -24px rgba(23, 22, 20, 0.24)",
            }}
          >
            <div className="flex min-w-0 flex-1 items-center gap-3.5 sm:gap-4">
              <Search
                className="h-5 w-5 shrink-0 text-[var(--color-lette-orange-text)] transition-transform duration-200 group-hover:scale-105"
                aria-hidden="true"
              />
              <div className="relative flex min-h-[28px] min-w-0 flex-1 items-center overflow-hidden">
                <span
                  data-testid="animated-placeholder"
                  className={`block w-full truncate text-base leading-relaxed text-[var(--color-text-muted)] transition-all duration-300 ease-out sm:text-lg ${
                    isSwapping ? "-translate-y-1.5 opacity-0" : "translate-y-0 opacity-100"
                  }`}
                >
                  {activePlaceholder}
                </span>
              </div>
            </div>

            <span className="inline-flex h-10 shrink-0 items-center gap-2 bg-[var(--color-accent)] px-4 text-xs font-semibold tracking-wide text-[var(--color-accent-contrast)] transition-colors duration-200 group-hover:bg-[var(--color-lette-orange-text)] sm:h-11 sm:px-5 sm:text-sm">
              <span>Empezar</span>
              <ArrowRight className="h-3.5 w-3.5 transition-transform duration-200 group-hover:translate-x-0.5" />
            </span>
          </button>
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-center gap-x-5 gap-y-2 text-xs text-[var(--color-text-muted)] sm:text-sm">
          <span>30 segundos para calibrar tus gustos</span>
          <span aria-hidden="true">·</span>
          <Link
            href="/onboarding?mode=expert"
            className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)] underline decoration-[var(--color-border)] underline-offset-4 transition-colors hover:text-[var(--color-lette-orange-text)] hover:decoration-[var(--color-lette-orange)]"
          >
            <FileArchive className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Modo experto: subí tu .zip de Letterboxd</span>
          </Link>
          <span aria-hidden="true">·</span>
          <Link
            href="/copiloto"
            className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)] underline decoration-[var(--color-border)] underline-offset-4 transition-colors hover:text-[var(--color-lette-orange-text)] hover:decoration-[var(--color-lette-orange)]"
          >
            <MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Ir directo al chat</span>
          </Link>
        </div>
      </div>

      {/* Editorial proof strip at bottom without heavy boxes */}
      <footer className="mx-auto mt-8 grid w-full max-w-4xl grid-cols-1 gap-3 border-t border-[var(--color-border)] pt-4 text-left sm:grid-cols-3 sm:gap-6">
        <div className="space-y-0.5">
          <p className="text-xs font-semibold text-[var(--color-text)]">
            Sin inventar títulos
          </p>
          <p className="text-xs leading-relaxed text-[var(--color-text-muted)]">
            Cada película sale de un catálogo real y verificable.
          </p>
        </div>
        <div className="space-y-0.5">
          <p className="text-xs font-semibold text-[var(--color-text)]">
            Evidencia en cada porqué
          </p>
          <p className="text-xs leading-relaxed text-[var(--color-text-muted)]">
            Tags temáticos, tramas y pasajes de diálogo reales.
          </p>
        </div>
        <div className="space-y-0.5">
          <p className="text-xs font-semibold text-[var(--color-text)]">
            Con o sin Letterboxd
          </p>
          <p className="text-xs leading-relaxed text-[var(--color-text-muted)]">
            Empezá en dos pasos o cargá tu archivo en memoria.
          </p>
        </div>
      </footer>
    </section>
  );
}
