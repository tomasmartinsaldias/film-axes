"use client";

import { useId } from "react";

interface LetteMetamorphosisLoaderProps {
  /** Live status text shown beneath the animation. */
  label: string;
  /** Optional secondary hint shown under the main label. */
  sublabel?: string;
  /** Test id hook for UI tests. */
  testId?: string;
}

/**
 * Centered metamorphosis loading overlay:
 * 1) Lette's faceless caterpillar eats incoming film/data tokens,
 * 2) gathers into a brief cocoon pulse, and
 * 3) emerges as the translucent adult butterfly.
 */
export function LetteMetamorphosisLoader({
  label,
  sublabel,
  testId = "lette-metamorphosis-loader",
}: LetteMetamorphosisLoaderProps) {
  const uid = useId().replace(/:/g, "");
  const clipLeft = `lette-load-c1-${uid}`;
  const clipMid = `lette-load-c2-${uid}`;

  return (
    <div
      role="status"
      aria-live="polite"
      data-testid={testId}
      className="fixed inset-0 z-40 flex items-center justify-center bg-[color-mix(in_srgb,var(--color-background)_84%,transparent)] px-4 backdrop-blur-[4px]"
    >
      <div className="animate-script-cue flex w-full max-w-sm flex-col items-center gap-4 rounded-3xl border border-[var(--color-border)] bg-[var(--color-surface)] px-7 py-7 text-center shadow-lg">
        <svg
          viewBox="0 0 320 132"
          className="h-28 w-64 text-[var(--color-text)] sm:h-32 sm:w-72"
          xmlns="http://www.w3.org/2000/svg"
          aria-hidden="true"
        >
          <defs>
            <clipPath id={clipLeft}>
              <circle cx="72" cy="70" r="20" />
            </clipPath>
            <clipPath id={clipMid}>
              <circle cx="102" cy="70" r="20" />
            </clipPath>
          </defs>

          {/* Subtle editorial baseline where information travels */}
          <line
            x1="36"
            y1="94"
            x2="286"
            y2="94"
            stroke="var(--color-border)"
            strokeWidth="1"
            strokeDasharray="3 4"
            className="lette-loader-track"
          />

          {/* Phase 1: Incoming information tokens eaten by the caterpillar */}
          <g className="lette-loader-bit-1">
            {/* Mini 2:3 film frame */}
            <rect
              x="212"
              y="56"
              width="16"
              height="22"
              rx="3"
              fill="var(--color-surface)"
              stroke="var(--color-lette-orange)"
              strokeWidth="1.6"
            />
            <line x1="215" y1="62" x2="225" y2="62" stroke="var(--color-lette-orange)" strokeWidth="1.2" />
            <line x1="215" y1="67" x2="223" y2="67" stroke="var(--color-lette-orange)" strokeWidth="1.2" />
            <line x1="215" y1="72" x2="225" y2="72" stroke="var(--color-lette-orange)" strokeWidth="1.2" />
          </g>

          <g className="lette-loader-bit-2">
            {/* Mini data/tag pill */}
            <rect
              x="244"
              y="60"
              width="22"
              height="14"
              rx="7"
              fill="var(--color-surface)"
              stroke="var(--color-lette-green)"
              strokeWidth="1.6"
            />
            <circle cx="251" cy="67" r="2.2" fill="var(--color-lette-green)" />
            <line x1="256" y1="67" x2="262" y2="67" stroke="var(--color-lette-green)" strokeWidth="1.3" strokeLinecap="round" />
          </g>

          <g className="lette-loader-bit-3">
            {/* Mini motif/reel token */}
            <circle
              cx="284"
              cy="67"
              r="9"
              fill="var(--color-surface)"
              stroke="var(--color-lette-blue)"
              strokeWidth="1.6"
            />
            <circle cx="284" cy="67" r="3" fill="var(--color-lette-blue)" />
          </g>

          {/* Phase 1 body: Faceless Lette caterpillar facing right toward the data */}
          <g className="lette-loader-worm">
            {/* Curled tail on the left */}
            <path
              d="M55,78 C47,81 42,74 46,70 C49,66 53,71 49,75 C45,78 39,76 37,72"
              fill="none"
              stroke="var(--color-lette-blue)"
              strokeWidth="2.8"
              strokeLinecap="round"
            />

            {/* Tail -> Mid -> Head circles */}
            <circle cx="72" cy="70" r="20" fill="var(--color-lette-blue)" />
            <circle cx="102" cy="70" r="20" fill="var(--color-lette-green)" />
            <circle cx="132" cy="70" r="20" fill="var(--color-lette-orange)" />

            {/* White crescent intersections */}
            <circle cx="102" cy="70" r="20" fill="var(--color-surface)" clipPath={`url(#${clipLeft})`} />
            <circle cx="132" cy="70" r="20" fill="var(--color-surface)" clipPath={`url(#${clipMid})`} />

            {/* Antennae on the right head */}
            <path
              d="M127,51 C129,43 133,39 138,38"
              fill="none"
              stroke="var(--color-lette-orange)"
              strokeWidth="2.6"
              strokeLinecap="round"
            />
            <circle cx="139" cy="37.5" r="3" fill="var(--color-lette-orange)" />
            <path
              d="M139,52 C143,45 147,42 151,41"
              fill="none"
              stroke="var(--color-lette-orange)"
              strokeWidth="2.6"
              strokeLinecap="round"
            />
            <circle cx="152.5" cy="40.5" r="3" fill="var(--color-lette-orange)" />
          </g>

          {/* Phase 2: Brief cocoon metamorphosis ring */}
          <circle
            cx="160"
            cy="66"
            r="26"
            fill="none"
            stroke="var(--color-lette-orange)"
            strokeWidth="1.4"
            strokeDasharray="4 4"
            className="lette-loader-cocoon"
          />

          {/* Phase 3: Adult translucent butterfly emerging at center */}
          <g className="lette-loader-butterfly" transform="translate(70 0)">
            <g className="lette-loader-wing-left">
              <path
                d="M88,60 C72,30 34,14 14,26 C4,32 10,56 26,68 C44,80 70,74 88,66 Z"
                fill="var(--color-lette-orange)"
                fillOpacity="0.22"
                stroke="currentColor"
                strokeWidth="1.25"
                strokeLinejoin="round"
              />
              <path
                d="M88,68 C68,72 42,84 38,102 C35,115 52,120 66,110 C78,101 84,84 88,74 Z"
                fill="var(--color-lette-green)"
                fillOpacity="0.2"
                stroke="currentColor"
                strokeWidth="1.25"
                strokeLinejoin="round"
              />
              <g fill="none" stroke="currentColor" strokeWidth="0.75" strokeLinecap="round" opacity="0.55">
                <path d="M84,61 C66,46 44,36 22,34" />
                <path d="M82,63 C60,57 42,56 26,60" />
                <path d="M85,71 C70,84 58,95 48,107" />
              </g>
            </g>

            <g className="lette-loader-wing-right">
              <path
                d="M92,60 C108,30 146,14 166,26 C176,32 170,56 154,68 C136,80 110,74 92,66 Z"
                fill="var(--color-lette-blue)"
                fillOpacity="0.22"
                stroke="currentColor"
                strokeWidth="1.25"
                strokeLinejoin="round"
              />
              <path
                d="M92,68 C112,72 138,84 142,102 C145,115 128,120 114,110 C102,101 96,84 92,74 Z"
                fill="var(--color-lette-orange)"
                fillOpacity="0.2"
                stroke="currentColor"
                strokeWidth="1.25"
                strokeLinejoin="round"
              />
              <g fill="none" stroke="currentColor" strokeWidth="0.75" strokeLinecap="round" opacity="0.55">
                <path d="M96,61 C114,46 136,36 158,34" />
                <path d="M98,63 C120,57 138,56 154,60" />
                <path d="M95,71 C110,84 122,95 132,107" />
              </g>
            </g>

            <path
              d="M90,44 C88,54 88,78 90,98 C92,78 92,54 90,44 Z"
              fill="currentColor"
              fillOpacity="0.86"
            />
            <circle cx="90" cy="42" r="2.4" fill="currentColor" />
            <path
              d="M89,40 C85,29 79,22 73,19"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.15"
              strokeLinecap="round"
            />
            <path
              d="M91,40 C95,29 101,22 107,19"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.15"
              strokeLinecap="round"
            />
            <circle cx="72" cy="18.5" r="1.3" fill="currentColor" />
            <circle cx="108" cy="18.5" r="1.3" fill="currentColor" />
          </g>
        </svg>

        <div className="space-y-1">
          <p className="text-sm font-semibold text-[var(--color-text)]">{label}</p>
          {sublabel && (
            <p className="text-xs text-[var(--color-text-muted)]">{sublabel}</p>
          )}
        </div>
      </div>
    </div>
  );
}
