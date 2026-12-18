"use client";

interface LetteButterflyProps {
  /**
   * False by default: rendered as fine, unpainted ink/pencil line art.
   * True once a viewer profile or Letterboxd export paints the wings with translucent tints.
   */
  tinted?: boolean;
  className?: string;
}

/**
 * Adult, delicate, semi-translucent butterfly mark representing the Copilot.
 * Unpainted fine ink before personalization; softly tinted with translucent washes afterward.
 */
export function LetteButterfly({
  tinted = false,
  className = "h-16 w-20",
}: LetteButterflyProps) {
  const upperWashOpacity = tinted ? 0.2 : 0.035;
  const lowerWashOpacity = tinted ? 0.18 : 0.03;
  const accentWashOpacity = tinted ? 0.16 : 0;

  return (
    <svg
      viewBox="0 0 180 132"
      className={`animate-butterfly-breath ${className}`}
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      data-tinted={tinted ? "true" : "false"}
    >
      {/* Left forewing */}
      <path
        d="M88,60 C72,30 34,14 14,26 C4,32 10,56 26,68 C44,80 70,74 88,66 Z"
        fill={tinted ? "#FF8000" : "currentColor"}
        fillOpacity={upperWashOpacity}
        stroke="currentColor"
        strokeWidth="1.2"
        strokeLinejoin="round"
      />
      {/* Right forewing */}
      <path
        d="M92,60 C108,30 146,14 166,26 C176,32 170,56 154,68 C136,80 110,74 92,66 Z"
        fill={tinted ? "#40BCF4" : "currentColor"}
        fillOpacity={upperWashOpacity}
        stroke="currentColor"
        strokeWidth="1.2"
        strokeLinejoin="round"
      />

      {/* Left hindwing */}
      <path
        d="M88,68 C68,72 42,84 38,102 C35,115 52,120 66,110 C78,101 84,84 88,74 Z"
        fill={tinted ? "#00E054" : "currentColor"}
        fillOpacity={lowerWashOpacity}
        stroke="currentColor"
        strokeWidth="1.2"
        strokeLinejoin="round"
      />
      {/* Right hindwing */}
      <path
        d="M92,68 C112,72 138,84 142,102 C145,115 128,120 114,110 C102,101 96,84 92,74 Z"
        fill={tinted ? "#FF8000" : "currentColor"}
        fillOpacity={lowerWashOpacity}
        stroke="currentColor"
        strokeWidth="1.2"
        strokeLinejoin="round"
      />

      {/* Translucent inner wing accents (only visible when painted) */}
      {tinted && (
        <g>
          <ellipse cx="44" cy="46" rx="16" ry="10" transform="rotate(-18 44 46)" fill="#00E054" fillOpacity={accentWashOpacity} />
          <ellipse cx="136" cy="46" rx="16" ry="10" transform="rotate(18 136 46)" fill="#00E054" fillOpacity={accentWashOpacity} />
        </g>
      )}

      {/* Fine botanical venation lines */}
      <g
        fill="none"
        stroke="currentColor"
        strokeWidth="0.75"
        strokeLinecap="round"
        opacity="0.55"
      >
        <path d="M84,61 C66,46 44,36 22,34" />
        <path d="M82,63 C60,57 42,56 26,60" />
        <path d="M96,61 C114,46 136,36 158,34" />
        <path d="M98,63 C120,57 138,56 154,60" />
        <path d="M85,71 C70,84 58,95 48,107" />
        <path d="M95,71 C110,84 122,95 132,107" />
      </g>

      {/* Delicate thorax, abdomen and antennae */}
      <path
        d="M90,44 C88,54 88,78 90,98 C92,78 92,54 90,44 Z"
        fill="currentColor"
        fillOpacity="0.82"
      />
      <circle cx="90" cy="42" r="2.4" fill="currentColor" />
      <path
        d="M89,40 C85,29 79,22 73,19"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.1"
        strokeLinecap="round"
      />
      <path
        d="M91,40 C95,29 101,22 107,19"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.1"
        strokeLinecap="round"
      />
      <circle cx="72" cy="18.5" r="1.3" fill="currentColor" />
      <circle cx="108" cy="18.5" r="1.3" fill="currentColor" />
    </svg>
  );
}
