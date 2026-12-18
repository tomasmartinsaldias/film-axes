"use client";

/**
 * Animated visual explainer for Letterboxd Expert Mode:
 * Export (.zip) -> Lette's three-circle prism -> personalized films without seen repeats.
 */
export function LetterboxdFlowAnimation() {
  return (
    <div
      data-testid="letterboxd-flow-animation"
      aria-hidden="true"
      className="w-full overflow-hidden rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] px-4 py-4 sm:px-6"
    >
      <svg
        viewBox="0 0 640 112"
        className="mx-auto h-20 w-full max-w-2xl sm:h-24"
        xmlns="http://www.w3.org/2000/svg"
      >
        {/* Step 1: Letterboxd export card */}
        <g>
          <rect
            x="16"
            y="18"
            width="136"
            height="76"
            rx="14"
            fill="var(--color-surface-raised)"
            stroke="var(--color-border)"
            strokeWidth="1.5"
          />
          <circle cx="40" cy="40" r="7" fill="#FF8000" />
          <circle cx="52" cy="40" r="7" fill="#00E054" />
          <circle cx="64" cy="40" r="7" fill="#40BCF4" />
          <rect x="32" y="57" width="84" height="7" rx="3.5" fill="var(--color-text)" opacity="0.78" />
          <rect x="32" y="70" width="58" height="6" rx="3" fill="var(--color-text-muted)" opacity="0.55" />
        </g>

        {/* Animated flow arrow 1 */}
        <g className="lbx-flow-arrow" stroke="var(--color-lette-orange-text)" strokeWidth="2" fill="none" strokeLinecap="round">
          <path d="M172 56 H224" strokeDasharray="4 4" />
          <path d="M218 50 L226 56 L218 62" />
        </g>

        {/* Step 2: Lette prism filtering favorites & excluding watched */}
        <g>
          <rect
            x="246"
            y="12"
            width="148"
            height="88"
            rx="20"
            fill="var(--color-background)"
            stroke="var(--color-lette-orange)"
            strokeWidth="1.5"
          />
          <circle cx="294" cy="48" r="17" fill="#FF8000" opacity="0.92" />
          <circle cx="320" cy="48" r="17" fill="#00E054" opacity="0.92" />
          <circle cx="346" cy="48" r="17" fill="#40BCF4" opacity="0.92" />
          <rect x="274" y="77" width="92" height="7" rx="3.5" fill="var(--color-text)" opacity="0.82" />
        </g>

        {/* Animated flow arrow 2 */}
        <g className="lbx-flow-arrow" stroke="var(--color-lette-orange-text)" strokeWidth="2" fill="none" strokeLinecap="round">
          <path d="M412 56 H462" strokeDasharray="4 4" />
          <path d="M456 50 L464 56 L456 62" />
        </g>

        {/* Step 3: Three curated film cards emerging */}
        <g>
          <g className="lbx-flow-card-1">
            <rect
              x="478"
              y="22"
              width="42"
              height="64"
              rx="9"
              fill="#FF8000"
              fillOpacity="0.16"
              stroke="var(--color-lette-orange)"
              strokeWidth="1.4"
            />
            <rect x="485" y="66" width="28" height="4.5" rx="2.2" fill="var(--color-text)" opacity="0.7" />
          </g>
          <g className="lbx-flow-card-2">
            <rect
              x="530"
              y="16"
              width="44"
              height="70"
              rx="9"
              fill="#00E054"
              fillOpacity="0.16"
              stroke="var(--color-lette-green)"
              strokeWidth="1.4"
            />
            <rect x="537" y="66" width="30" height="4.5" rx="2.2" fill="var(--color-text)" opacity="0.8" />
          </g>
          <g className="lbx-flow-card-3">
            <rect
              x="584"
              y="24"
              width="42"
              height="62"
              rx="9"
              fill="#40BCF4"
              fillOpacity="0.18"
              stroke="var(--color-lette-blue)"
              strokeWidth="1.4"
            />
            <rect x="591" y="66" width="28" height="4.5" rx="2.2" fill="var(--color-text)" opacity="0.7" />
          </g>
        </g>
      </svg>

      <div className="mt-2 grid grid-cols-3 gap-2 text-center text-[11px] font-medium text-[var(--color-text-muted)]">
        <span>1. Tu archivo .zip</span>
        <span>2. Leemos tus favoritas</span>
        <span>3. Carriles y chat sin repetidas</span>
      </div>
    </div>
  );
}
