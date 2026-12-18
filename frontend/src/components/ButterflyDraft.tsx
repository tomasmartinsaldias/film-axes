interface ButterflyDraftProps {
  className?: string;
}

const WING_UP = "M120 98 C98 44 46 20 22 40 C6 56 24 100 70 119 C92 128 108 120 120 108 Z";
const WING_LOW = "M120 114 C104 126 72 130 54 152 C40 172 56 198 84 190 C108 182 118 152 120 130 Z";

/**
 * La mariposa del copiloto, sin pintar: trazo de lápiz grafito y sombreado a rayas.
 * El retrato de Letterboxd la pinta (color, forma y tamaño salen de él).
 */
export function ButterflyDraft({ className }: ButterflyDraftProps) {
  const wing = (mirror: boolean) => (
    <g transform={mirror ? "translate(240 0) scale(-1 1)" : undefined}>
      <path className="pencil-stroke" pathLength={600} d={WING_UP} />
      <path
        className="pencil-stroke"
        pathLength={600}
        d={WING_LOW}
        style={{ animationDelay: "240ms" }}
      />
      <path
        className="pencil-stroke"
        pathLength={600}
        d="M120 108 C96 92 62 70 34 52 M120 110 C92 104 58 100 26 84 M120 116 C98 124 76 132 62 160 M120 120 C108 140 98 166 90 186"
        strokeWidth="0.9"
        style={{ animationDelay: "520ms" }}
      />
      <path
        d="M52 70 L72 52 M42 80 L68 58 M36 90 L64 66 M60 150 L74 140 M58 160 L76 146 M62 172 L80 156"
        strokeWidth="0.7"
        opacity="0.5"
      />
    </g>
  );

  return (
    <svg
      viewBox="0 0 240 220"
      className={className}
      role="img"
      aria-label="Mariposa del copiloto, dibujada a lápiz, todavía sin pintar"
      fill="none"
      stroke="var(--color-text)"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {wing(false)}
      {wing(true)}
      <path
        className="pencil-stroke"
        pathLength={600}
        d="M120 80 C113 104 113 152 120 192 C127 152 127 104 120 80 Z"
        strokeWidth="2"
      />
      <path d="M118 82 C110 62 100 50 90 44 M122 82 C130 62 140 50 150 44" strokeWidth="1.3" />
    </svg>
  );
}
