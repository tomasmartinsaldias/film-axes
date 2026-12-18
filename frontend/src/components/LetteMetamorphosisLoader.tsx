"use client";

import { useId } from "react";
import type { ButterflyIdentity } from "@/lib/butterflyIdentity";
import { useButterflyIdentity } from "@/lib/useButterflyIdentity";
import { LetteButterfly } from "./LetteButterfly";

interface LetteMetamorphosisLoaderProps {
  /** Live status text shown beneath the animation. */
  label: string;
  /** Optional secondary hint shown under the main label. */
  sublabel?: string;
  /** Fullscreen backdrop overlay (default) or compact in-flow card for embedded panels. */
  variant?: "overlay" | "inline";
  /** Optional explicit identity; falls back to the user's live butterfly identity. */
  identity?: ButterflyIdentity | null;
  /** Test id hook for UI tests. */
  testId?: string;
}

const DEFAULT_FOOD_PALETTE = [
  "#D9621F",
  "#2A9D8F",
  "#1E88C7",
  "#E9A024",
  "#D65A7A",
];

/**
 * Centered feeding-and-metamorphosis loader:
 * 1) A curved botanical stream sends floating film/taste pigments toward Lette,
 * 2) Lette's faceless caterpillar undulates forward in an inchworm wave, eating
 *    each token with blooming absorption ripples,
 * 3) Botanical silk rings gather at center and unfold into the user's personalized butterfly.
 */
export function LetteMetamorphosisLoader({
  label,
  sublabel,
  variant = "overlay",
  identity: propIdentity = null,
  testId = "lette-metamorphosis-loader",
}: LetteMetamorphosisLoaderProps) {
  const uid = useId().replace(/:/g, "");
  const liveIdentity = useButterflyIdentity();
  const resolvedIdentity = propIdentity ?? liveIdentity;

  const clipLeft = `lette-load-c1-${uid}`;
  const clipMid = `lette-load-c2-${uid}`;
  const auraGrad = `lette-load-aura-${uid}`;

  const colors = [
    resolvedIdentity.traits[0]?.color ?? DEFAULT_FOOD_PALETTE[0],
    resolvedIdentity.traits[1]?.color ?? DEFAULT_FOOD_PALETTE[1],
    resolvedIdentity.traits[2]?.color ?? DEFAULT_FOOD_PALETTE[2],
    resolvedIdentity.traits[3]?.color ?? DEFAULT_FOOD_PALETTE[3],
    resolvedIdentity.traits[4]?.color ?? DEFAULT_FOOD_PALETTE[4],
  ];

  const card = (
    <div className="animate-script-cue flex w-full max-w-sm flex-col items-center gap-3.5 rounded-3xl border border-[var(--color-border)] bg-[var(--color-surface)] px-6 py-6 text-center shadow-lg">
      <div className="relative h-28 w-64 sm:h-32 sm:w-72" aria-hidden="true">
        <svg
          viewBox="0 0 340 144"
          className="h-full w-full overflow-visible text-[var(--color-text)]"
          xmlns="http://www.w3.org/2000/svg"
        >
          <defs>
            <clipPath id={clipLeft}>
              <circle cx="66" cy="76" r="20" />
            </clipPath>
            <clipPath id={clipMid}>
              <circle cx="96" cy="76" r="20" />
            </clipPath>
            <radialGradient id={auraGrad} cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor={colors[0]} stopOpacity="0.22" />
              <stop offset="60%" stopColor={colors[1]} stopOpacity="0.1" />
              <stop offset="100%" stopColor={colors[2]} stopOpacity="0" />
            </radialGradient>
          </defs>

          {/* Curved organic stream guide where data pigments drift toward Lette */}
          <path
            d="M34,98 Q112,84 186,95 T314,84"
            fill="none"
            stroke="var(--color-border)"
            strokeWidth="1.1"
            strokeDasharray="4 6"
            className="lette-loader-track"
          />

          {/* Soft ambient pigment bloom during chrysalis & butterfly emergence */}
          <circle
            cx="170"
            cy="72"
            r="52"
            fill={`url(#${auraGrad})`}
            className="lette-loader-aura"
          />

          {/* 5 organic information & pigment particles flowing along a wave */}
          <g className="lette-loader-bit-1">
            <rect
              x="218"
              y="62"
              width="15"
              height="21"
              rx="3.5"
              fill="var(--color-surface)"
              stroke={colors[0]}
              strokeWidth="1.6"
            />
            <line x1="221.5" y1="68" x2="229.5" y2="68" stroke={colors[0]} strokeWidth="1.2" strokeLinecap="round" />
            <line x1="221.5" y1="73" x2="228" y2="73" stroke={colors[0]} strokeWidth="1.2" strokeLinecap="round" />
            <line x1="221.5" y1="78" x2="229.5" y2="78" stroke={colors[0]} strokeWidth="1.2" strokeLinecap="round" />
          </g>

          <g className="lette-loader-bit-2">
            <circle cx="246" cy="70" r="10" fill={colors[1]} fillOpacity="0.18" />
            <circle cx="246" cy="70" r="6" fill={colors[1]} fillOpacity="0.88" />
            <circle cx="244" cy="68" r="1.8" fill="#FFFFFF" fillOpacity="0.85" />
          </g>

          <g className="lette-loader-bit-3">
            <path
              d="M272,58 C273,65 275,67 282,68 C275,69 273,71 272,78 C271,71 269,69 262,68 C269,67 271,65 272,58 Z"
              fill={colors[2]}
              fillOpacity="0.9"
            />
          </g>

          <g className="lette-loader-bit-4">
            <rect
              x="284"
              y="64"
              width="22"
              height="13"
              rx="6.5"
              fill="var(--color-surface)"
              stroke={colors[3]}
              strokeWidth="1.6"
            />
            <circle cx="290.5" cy="70.5" r="2.3" fill={colors[3]} />
            <line x1="295" y1="70.5" x2="301.5" y2="70.5" stroke={colors[3]} strokeWidth="1.3" strokeLinecap="round" />
          </g>

          <g className="lette-loader-bit-5">
            <circle cx="318" cy="66" r="8" fill={colors[4]} fillOpacity="0.2" />
            <circle cx="318" cy="66" r="4.5" fill={colors[4]} fillOpacity="0.92" />
          </g>

          {/* Absorption ripples blooming where Lette eats incoming signals */}
          <circle
            cx="154"
            cy="74"
            r="16"
            fill="none"
            stroke={colors[0]}
            strokeWidth="1.5"
            className="lette-eat-ripple-1"
          />
          <circle
            cx="166"
            cy="72"
            r="20"
            fill="none"
            stroke={colors[1]}
            strokeWidth="1.3"
            className="lette-eat-ripple-2"
          />

          {/* Inchworm caterpillar body undulating forward to absorb tokens */}
          <g className="lette-loader-worm">
            <g className="lette-eat-seg-1">
              <path
                d="M49,84 C41,87 36,80 40,76 C43,72 47,77 43,81 C39,84 33,82 31,78"
                fill="none"
                stroke="#40BCF4"
                strokeWidth="2.9"
                strokeLinecap="round"
              />
              <circle cx="66" cy="76" r="20" fill="#40BCF4" />
            </g>

            <g className="lette-eat-seg-2">
              <circle cx="96" cy="76" r="20" fill="#00E054" />
              <circle cx="96" cy="76" r="20" fill="var(--color-surface)" clipPath={`url(#${clipLeft})`} />
            </g>

            <g className="lette-eat-seg-3">
              <circle cx="126" cy="76" r="20" fill="#FF8000" />
              <circle cx="126" cy="76" r="20" fill="var(--color-surface)" clipPath={`url(#${clipMid})`} />
              <g className="lette-eat-antennae">
                <path
                  d="M121,57 C123,49 127,45 132,44"
                  fill="none"
                  stroke="#FF8000"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                />
                <circle cx="133" cy="43.5" r="3" fill="#FF8000" />
                <path
                  d="M133,58 C137,51 141,48 145,47"
                  fill="none"
                  stroke="#FF8000"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                />
                <circle cx="146.5" cy="46.5" r="3" fill="#FF8000" />
              </g>
            </g>
          </g>

          {/* Botanical dual-ring chrysalis */}
          <circle
            cx="170"
            cy="72"
            r="30"
            fill="none"
            stroke={colors[0]}
            strokeWidth="1.35"
            strokeDasharray="6 6"
            className="lette-chrysalis-outer"
          />
          <circle
            cx="170"
            cy="72"
            r="22"
            fill="none"
            stroke={colors[1]}
            strokeWidth="1.1"
            strokeDasharray="3 5"
            className="lette-chrysalis-inner"
          />

          {/* Floating botanical pollen motes when the butterfly unfolds */}
          <circle cx="128" cy="46" r="2.2" fill={colors[0]} className="lette-pollen-1" />
          <circle cx="212" cy="44" r="2.4" fill={colors[1]} className="lette-pollen-2" />
          <circle cx="170" cy="30" r="1.9" fill={colors[2]} className="lette-pollen-3" />
        </svg>

        {/* Emergent user butterfly */}
        <div className="lette-loader-butterfly pointer-events-none absolute inset-0 flex items-center justify-center text-[var(--color-text)]">
          <LetteButterfly
            tinted
            identity={resolvedIdentity.stage === "unpainted" ? null : resolvedIdentity}
            animatedWings={false}
            className="h-24 w-32 sm:h-28 sm:w-36"
          />
        </div>
      </div>

      <div className="space-y-1">
        <p className="text-sm font-semibold text-[var(--color-text)]">{label}</p>
        {sublabel && (
          <p className="text-xs text-[var(--color-text-muted)]">{sublabel}</p>
        )}
      </div>
    </div>
  );

  if (variant === "inline") {
    return (
      <div
        role="status"
        aria-live="polite"
        data-testid={testId}
        className="flex w-full justify-center py-4"
      >
        {card}
      </div>
    );
  }

  return (
    <div
      role="status"
      aria-live="polite"
      data-testid={testId}
      className="fixed inset-0 z-40 flex items-center justify-center bg-[color-mix(in_srgb,var(--color-background)_84%,transparent)] px-4 backdrop-blur-[4px]"
    >
      {card}
    </div>
  );
}
