"use client";

import { useId } from "react";

interface LetteMetamorphosisHeroProps {
  className?: string;
}

/**
 * Centered editorial emblem for Lette: the faceless caterpillar transforms
 * smoothly into the translucent adult butterfly and gently flaps its wings.
 */
export function LetteMetamorphosisHero({
  className = "h-24 w-40 sm:h-28 sm:w-44",
}: LetteMetamorphosisHeroProps) {
  const uid = useId().replace(/:/g, "");
  const clipC1 = `lette-hero-c1-${uid}`;
  const clipC2 = `lette-hero-c2-${uid}`;

  return (
    <div
      data-testid="lette-metamorphosis-hero"
      className={`relative flex items-center justify-center ${className}`}
      aria-hidden="true"
    >
      {/* Phase 1: Faceless caterpillar mark */}
      <svg
        viewBox="-122 -72 262 124"
        className="lette-meta-caterpillar absolute inset-0 m-auto h-16 w-28 sm:h-20 sm:w-32"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <clipPath id={clipC1}>
            <circle cx="-54" cy="0" r="36" />
          </clipPath>
          <clipPath id={clipC2}>
            <circle cx="0" cy="0" r="36" />
          </clipPath>
        </defs>

        <path
          d="M-66,-33 C-71,-46 -78,-53 -85,-54"
          fill="none"
          stroke="#FF8000"
          strokeWidth="4.4"
          strokeLinecap="round"
        />
        <circle cx="-87" cy="-55" r="5.5" fill="#FF8000" />
        <path
          d="M-43,-34 C-39,-46 -34,-52 -29,-54"
          fill="none"
          stroke="#FF8000"
          strokeWidth="4.4"
          strokeLinecap="round"
        />
        <circle cx="-27" cy="-55" r="5.5" fill="#FF8000" />

        <path
          d="M84,14 C96,18 104,8 99,1 C94,-5 87,3 94,9 C101,15 111,11 114,5"
          fill="none"
          stroke="#40BCF4"
          strokeWidth="4.4"
          strokeLinecap="round"
        />

        <circle cx="-54" cy="0" r="36" fill="#FF8000" />
        <circle cx="0" cy="0" r="36" fill="#00E054" />
        <circle cx="54" cy="0" r="36" fill="#40BCF4" />

        <circle cx="0" cy="0" r="36" fill="#FFFFFF" clipPath={`url(#${clipC1})`} />
        <circle cx="54" cy="0" r="36" fill="#FFFFFF" clipPath={`url(#${clipC2})`} />
      </svg>

      {/* Phase 2: Translucent adult butterfly flapping gently */}
      <svg
        viewBox="0 0 180 132"
        className="lette-meta-butterfly absolute inset-0 m-auto h-24 w-36 text-[var(--color-text)] sm:h-28 sm:w-40"
        xmlns="http://www.w3.org/2000/svg"
      >
        <g className="lette-meta-wing-left">
          <path
            d="M88,60 C72,30 34,14 14,26 C4,32 10,56 26,68 C44,80 70,74 88,66 Z"
            fill="#FF8000"
            fillOpacity="0.22"
            stroke="currentColor"
            strokeWidth="1.25"
            strokeLinejoin="round"
          />
          <path
            d="M88,68 C68,72 42,84 38,102 C35,115 52,120 66,110 C78,101 84,84 88,74 Z"
            fill="#00E054"
            fillOpacity="0.2"
            stroke="currentColor"
            strokeWidth="1.25"
            strokeLinejoin="round"
          />
          <ellipse
            cx="44"
            cy="46"
            rx="15"
            ry="9"
            transform="rotate(-18 44 46)"
            fill="#00E054"
            fillOpacity="0.14"
          />
          <g fill="none" stroke="currentColor" strokeWidth="0.75" strokeLinecap="round" opacity="0.55">
            <path d="M84,61 C66,46 44,36 22,34" />
            <path d="M82,63 C60,57 42,56 26,60" />
            <path d="M85,71 C70,84 58,95 48,107" />
          </g>
        </g>

        <g className="lette-meta-wing-right">
          <path
            d="M92,60 C108,30 146,14 166,26 C176,32 170,56 154,68 C136,80 110,74 92,66 Z"
            fill="#40BCF4"
            fillOpacity="0.22"
            stroke="currentColor"
            strokeWidth="1.25"
            strokeLinejoin="round"
          />
          <path
            d="M92,68 C112,72 138,84 142,102 C145,115 128,120 114,110 C102,101 96,84 92,74 Z"
            fill="#FF8000"
            fillOpacity="0.2"
            stroke="currentColor"
            strokeWidth="1.25"
            strokeLinejoin="round"
          />
          <ellipse
            cx="136"
            cy="46"
            rx="15"
            ry="9"
            transform="rotate(18 136 46)"
            fill="#00E054"
            fillOpacity="0.14"
          />
          <g fill="none" stroke="currentColor" strokeWidth="0.75" strokeLinecap="round" opacity="0.55">
            <path d="M96,61 C114,46 136,36 158,34" />
            <path d="M98,63 C120,57 138,56 154,60" />
            <path d="M95,71 C110,84 122,95 132,107" />
          </g>
        </g>

        {/* Body & antennae */}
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
      </svg>
    </div>
  );
}
