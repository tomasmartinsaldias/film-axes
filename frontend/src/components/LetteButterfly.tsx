"use client";

import { useId } from "react";
import type { ButterflyIdentity } from "@/lib/butterflyIdentity";

interface LetteButterflyProps {
  /**
   * Backwards-compatible flag: true paints with fallback editorial pigments when
   * no full `identity` is supplied. When `identity` is supplied, painting activates
   * automatically whenever `identity.stage !== "unpainted"`.
   */
  tinted?: boolean;
  /** Generative identity computed from cold start, interaction memory, and agenda. */
  identity?: ButterflyIdentity | null;
  /** Optional genre key to spotlight on the wings (e.g. hovering a cell or palette swatch). */
  highlightedGenre?: string | null;
  /** Enable delicate fluid wing breathing animation (default true). */
  animatedWings?: boolean;
  /** Enable reactive hover/click micro-animations directly on Voronoi wing cells. */
  interactive?: boolean;
  onHoverGenre?: (genreKey: string | null) => void;
  onSelectGenre?: (genreKey: string) => void;
  className?: string;
}

const LEFT_FOREWING_PATH =
  "M98,64 C80,26 32,8 10,22 C-2,30 6,62 28,76 C52,90 80,82 98,70 Z";
const RIGHT_FOREWING_PATH =
  "M102,64 C120,26 168,8 190,22 C202,30 194,62 172,76 C148,90 120,82 102,70 Z";
const LEFT_HINDWING_PATH =
  "M98,74 C76,78 44,94 38,116 C34,132 56,140 72,126 C86,114 92,94 98,80 Z";
const RIGHT_HINDWING_PATH =
  "M102,74 C124,78 156,94 162,116 C166,132 144,140 128,126 C114,114 108,94 102,80 Z";

/**
 * Generative stained-glass & watercolor butterfly mark representing the user's identity.
 * Uses Weighted Voronoi (Power Diagram) tessellation, 2-level fractal sub-metric facets,
 * data-driven edge geometry (organic / straight / fractured), and reactive hover depth.
 */
export function LetteButterfly({
  tinted = false,
  identity = null,
  highlightedGenre = null,
  animatedWings = true,
  interactive = false,
  onHoverGenre,
  onSelectGenre,
  className = "h-16 w-20",
}: LetteButterflyProps) {
  const uid = useId().replace(/:/g, "");
  const clipFL = `lb-fl-${uid}`;
  const clipFR = `lb-fr-${uid}`;
  const clipHL = `lb-hl-${uid}`;
  const clipHR = `lb-hr-${uid}`;
  const gradFL = `lb-gfl-${uid}`;
  const gradFR = `lb-gfr-${uid}`;
  const gradHL = `lb-ghl-${uid}`;
  const gradHR = `lb-ghr-${uid}`;
  const glassSheen = `lb-sheen-${uid}`;
  const dropFilter = `lb-relief-${uid}`;

  const isPainted = identity ? identity.stage !== "unpainted" : tinted;
  const stage = identity?.stage ?? (tinted ? "sprout" : "unpainted");

  const washes = identity?.wingWashes ?? {
    foreLeft: "#FF8000",
    foreRight: "#40BCF4",
    hindLeft: "#00E054",
    hindRight: "#FF8000",
    washOpacity: tinted ? 0.24 : 0.035,
  };

  const cells = identity?.voronoiCells ?? [];
  const spots = identity?.spots ?? [];
  const marginalDots = identity?.marginalDots ?? [];
  const totalFractalFacets = cells.reduce((sum, c) => sum + c.subFacets.length, 0);

  const renderVoronoiWing = (wing: "fore" | "hind", mirror: boolean) => {
    const wingCells = cells.filter((c) => c.wing === wing);
    if (wingCells.length === 0) return null;

    return wingCells.map((cell) => {
      const globalIdx = cells.findIndex((c) => c.id === cell.id);
      const cellGradId = `lb-cell-${uid}-${globalIdx}`;
      const cx = mirror ? 200 - cell.centroidX : cell.centroidX;
      const cy = cell.centroidY;
      const pathD = mirror ? cell.mirroredPathD : cell.pathD;

      const isMatch = !highlightedGenre || highlightedGenre === cell.genreKey;
      const cellOpacity = highlightedGenre ? (isMatch ? 0.98 : 0.32) : 0.88;
      const hoverScale = highlightedGenre && isMatch ? 1.045 : 1;

      return (
        <g
          key={`${mirror ? "r" : "l"}-${cell.id}`}
          transform={`translate(${cx} ${cy}) scale(${hoverScale}) translate(${-cx} ${-cy})`}
          onMouseEnter={interactive ? () => onHoverGenre?.(cell.genreKey) : undefined}
          onMouseLeave={interactive ? () => onHoverGenre?.(null) : undefined}
          onClick={interactive ? () => onSelectGenre?.(cell.genreKey) : undefined}
          className={interactive ? "cursor-pointer" : undefined}
          style={{
            opacity: cellOpacity,
            transition:
              "opacity 240ms ease, transform 300ms cubic-bezier(0.22, 1, 0.36, 1)",
          }}
        >
          {/* Base Voronoi polygon filled with bevel pigment gradient */}
          <path
            d={pathD}
            fill={`url(#${cellGradId})`}
            fillOpacity={highlightedGenre && isMatch ? 0.86 : 0.72}
            stroke={highlightedGenre && isMatch ? cell.highlight : cell.ring}
            strokeOpacity={highlightedGenre && isMatch ? 0.95 : 0.62}
            strokeWidth={highlightedGenre && isMatch ? 1.35 : 0.95}
            strokeLinejoin="round"
          />

          {/* Fractal Level 1 & Level 2 internal sub-metric facets */}
          {cell.subFacets.map((facet) => (
            <path
              key={`${mirror ? "r" : "l"}-${facet.id}`}
              d={mirror ? facet.mirroredPathD : facet.pathD}
              fill={facet.fill}
              fillOpacity={
                facet.level === 2
                  ? Math.min(0.68, facet.opacity * 1.15)
                  : facet.opacity
              }
              stroke={facet.level === 2 ? "#FFFFFF" : cell.ring}
              strokeOpacity={facet.level === 2 ? 0.55 : 0.42}
              strokeWidth={facet.level === 2 ? 0.48 : 0.62}
              strokeLinejoin="round"
            />
          ))}

          {/* Luminous Voronoi nucleus */}
          <circle
            cx={cx}
            cy={cy}
            r={highlightedGenre && isMatch ? 2.6 : 1.9}
            fill={cell.highlight}
            fillOpacity={0.9}
            stroke={cell.ring}
            strokeWidth="0.5"
          />
        </g>
      );
    });
  };

  const renderSpotsForWing = (wing: "fore" | "hind", mirror: boolean) => {
    const wingSpots = spots.filter((s) => s.wing === wing);
    if (wingSpots.length === 0) return null;

    return wingSpots.map((spot) => {
      const cx = mirror ? 200 - spot.cx : spot.cx;
      const cy = spot.cy;
      const rot = mirror ? -spot.rotate : spot.rotate;
      const rx = mirror ? Math.round(spot.rx * 0.96 * 10) / 10 : spot.rx;
      const ry = mirror ? Math.round(spot.ry * 0.96 * 10) / 10 : spot.ry;

      const isMatch = !highlightedGenre || highlightedGenre === spot.genreKey;
      const spotOpacity = highlightedGenre
        ? isMatch
          ? Math.min(0.92, spot.opacity * 0.95)
          : 0.14
        : spot.opacity * 0.68;
      const scale = highlightedGenre && isMatch ? 1.1 : 1;

      return (
        <g
          key={`${mirror ? "r" : "l"}-${spot.id}`}
          transform={`translate(${cx} ${cy}) rotate(${rot}) scale(${scale})`}
          style={{
            pointerEvents: "none",
            opacity: spotOpacity,
            transition:
              "opacity 240ms ease, transform 280ms cubic-bezier(0.22, 1, 0.36, 1)",
          }}
        >
          {spot.hasHalo && (
            <ellipse
              cx={0}
              cy={0}
              rx={rx * 1.38}
              ry={ry * 1.38}
              fill={spot.wash}
              fillOpacity={0.32}
            />
          )}
          <ellipse
            cx={0}
            cy={0}
            rx={rx}
            ry={ry}
            fill={spot.color}
            fillOpacity={0.62}
            stroke={spot.ring}
            strokeOpacity={0.45}
            strokeWidth="0.6"
          />
          {spot.hasPearl && (
            <circle
              cx={-rx * 0.22}
              cy={-ry * 0.22}
              r={Math.max(1.2, spot.r * 0.22)}
              fill="#FFFFFF"
              fillOpacity={0.82}
            />
          )}
        </g>
      );
    });
  };

  const renderMarginalDots = (wing: "fore" | "hind", mirror: boolean) => {
    const dots = marginalDots.filter((d) => d.wing === wing);
    return dots.map((dot) => {
      const cx = mirror ? 200 - dot.cx : dot.cx;
      return (
        <circle
          key={`${mirror ? "r" : "l"}-${dot.id}`}
          cx={cx}
          cy={dot.cy}
          r={dot.r}
          fill={dot.color}
          fillOpacity={0.84}
        />
      );
    });
  };

  return (
    <svg
      viewBox="0 0 200 148"
      className={`${animatedWings ? "animate-butterfly-breath" : ""} ${className}`}
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden={!interactive}
      data-tinted={isPainted ? "true" : "false"}
      data-stage={stage}
      data-spot-count={spots.length}
      data-voronoi-cells={cells.length}
      data-fractal-facets={totalFractalFacets}
    >
      <defs>
        <clipPath id={clipFL}>
          <path d={LEFT_FOREWING_PATH} />
        </clipPath>
        <clipPath id={clipFR}>
          <path d={RIGHT_FOREWING_PATH} />
        </clipPath>
        <clipPath id={clipHL}>
          <path d={LEFT_HINDWING_PATH} />
        </clipPath>
        <clipPath id={clipHR}>
          <path d={RIGHT_HINDWING_PATH} />
        </clipPath>

        {/* Sculptural shadow relief */}
        <filter id={dropFilter} x="-15%" y="-15%" width="130%" height="135%">
          <feDropShadow
            dx="0"
            dy="2.4"
            stdDeviation="2"
            floodColor="#171614"
            floodOpacity={isPainted ? "0.22" : "0.08"}
          />
        </filter>

        {/* Stained-glass specular sheen gradient */}
        <linearGradient id={glassSheen} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.28" />
          <stop offset="48%" stopColor="#FFFFFF" stopOpacity="0.02" />
          <stop offset="100%" stopColor="#171614" stopOpacity="0.14" />
        </linearGradient>

        <radialGradient id={gradFL} cx="38%" cy="46%" r="68%">
          <stop offset="0%" stopColor={washes.foreLeft} stopOpacity={washes.washOpacity * 1.2} />
          <stop offset="72%" stopColor={washes.foreLeft} stopOpacity={washes.washOpacity * 0.72} />
          <stop offset="100%" stopColor={washes.foreLeft} stopOpacity={washes.washOpacity * 0.3} />
        </radialGradient>
        <radialGradient id={gradFR} cx="62%" cy="46%" r="68%">
          <stop offset="0%" stopColor={washes.foreRight} stopOpacity={washes.washOpacity * 1.2} />
          <stop offset="72%" stopColor={washes.foreRight} stopOpacity={washes.washOpacity * 0.72} />
          <stop offset="100%" stopColor={washes.foreRight} stopOpacity={washes.washOpacity * 0.3} />
        </radialGradient>
        <radialGradient id={gradHL} cx="55%" cy="35%" r="68%">
          <stop offset="0%" stopColor={washes.hindLeft} stopOpacity={washes.washOpacity * 1.15} />
          <stop offset="78%" stopColor={washes.hindLeft} stopOpacity={washes.washOpacity * 0.65} />
          <stop offset="100%" stopColor={washes.hindLeft} stopOpacity={washes.washOpacity * 0.24} />
        </radialGradient>
        <radialGradient id={gradHR} cx="45%" cy="35%" r="68%">
          <stop offset="0%" stopColor={washes.hindRight} stopOpacity={washes.washOpacity * 1.15} />
          <stop offset="78%" stopColor={washes.hindRight} stopOpacity={washes.washOpacity * 0.65} />
          <stop offset="100%" stopColor={washes.hindRight} stopOpacity={washes.washOpacity * 0.24} />
        </radialGradient>

        {/* Per-cell bevel radial gradients for stained-glass depth */}
        {cells.map((cell, idx) => (
          <radialGradient key={cell.id} id={`lb-cell-${uid}-${idx}`} cx="42%" cy="38%" r="70%">
            <stop offset="0%" stopColor={cell.highlight} stopOpacity="0.92" />
            <stop offset="56%" stopColor={cell.color} stopOpacity="0.86" />
            <stop offset="100%" stopColor={cell.ring} stopOpacity="0.92" />
          </radialGradient>
        ))}
      </defs>

      <g filter={`url(#${dropFilter})`}>
        {/* LEFT WINGS */}
        <g className={animatedWings ? "lette-wing-fluid-left" : ""}>
          <path
            d={LEFT_FOREWING_PATH}
            fill={isPainted ? `url(#${gradFL})` : "currentColor"}
            fillOpacity={isPainted ? 1 : 0.035}
          />
          <g clipPath={`url(#${clipFL})`}>
            {isPainted && cells.length === 0 && (
              <ellipse
                cx="48"
                cy="48"
                rx="18"
                ry="11"
                transform="rotate(-18 48 48)"
                fill="#00E054"
                fillOpacity="0.16"
              />
            )}
            {renderVoronoiWing("fore", false)}
            {renderSpotsForWing("fore", false)}
            {renderMarginalDots("fore", false)}
            {isPainted && (
              <path
                d={LEFT_FOREWING_PATH}
                fill={`url(#${glassSheen})`}
                style={{ pointerEvents: "none" }}
              />
            )}
          </g>
          <path
            d={LEFT_FOREWING_PATH}
            fill="none"
            stroke="currentColor"
            strokeWidth="1.25"
            strokeLinejoin="round"
          />

          <path
            d={LEFT_HINDWING_PATH}
            fill={isPainted ? `url(#${gradHL})` : "currentColor"}
            fillOpacity={isPainted ? 1 : 0.03}
          />
          <g clipPath={`url(#${clipHL})`}>
            {renderVoronoiWing("hind", false)}
            {renderSpotsForWing("hind", false)}
            {renderMarginalDots("hind", false)}
            {isPainted && (
              <path
                d={LEFT_HINDWING_PATH}
                fill={`url(#${glassSheen})`}
                style={{ pointerEvents: "none" }}
              />
            )}
          </g>
          <path
            d={LEFT_HINDWING_PATH}
            fill="none"
            stroke="currentColor"
            strokeWidth="1.25"
            strokeLinejoin="round"
          />

          <g
            fill="none"
            stroke="currentColor"
            strokeWidth="0.7"
            strokeLinecap="round"
            opacity="0.48"
            style={{ pointerEvents: "none" }}
          >
            <path d="M94,65 C74,47 48,34 20,30" />
            <path d="M92,67 C68,60 44,58 24,64" />
            <path d="M94,76 C76,91 62,106 50,122" />
          </g>
        </g>

        {/* RIGHT WINGS (mirrored Voronoi symmetry) */}
        <g className={animatedWings ? "lette-wing-fluid-right" : ""}>
          <path
            d={RIGHT_FOREWING_PATH}
            fill={isPainted ? `url(#${gradFR})` : "currentColor"}
            fillOpacity={isPainted ? 1 : 0.035}
          />
          <g clipPath={`url(#${clipFR})`}>
            {isPainted && cells.length === 0 && (
              <ellipse
                cx="152"
                cy="48"
                rx="18"
                ry="11"
                transform="rotate(18 152 48)"
                fill="#00E054"
                fillOpacity="0.16"
              />
            )}
            {renderVoronoiWing("fore", true)}
            {renderSpotsForWing("fore", true)}
            {renderMarginalDots("fore", true)}
            {isPainted && (
              <path
                d={RIGHT_FOREWING_PATH}
                fill={`url(#${glassSheen})`}
                style={{ pointerEvents: "none" }}
              />
            )}
          </g>
          <path
            d={RIGHT_FOREWING_PATH}
            fill="none"
            stroke="currentColor"
            strokeWidth="1.25"
            strokeLinejoin="round"
          />

          <path
            d={RIGHT_HINDWING_PATH}
            fill={isPainted ? `url(#${gradHR})` : "currentColor"}
            fillOpacity={isPainted ? 1 : 0.03}
          />
          <g clipPath={`url(#${clipHR})`}>
            {renderVoronoiWing("hind", true)}
            {renderSpotsForWing("hind", true)}
            {renderMarginalDots("hind", true)}
            {isPainted && (
              <path
                d={RIGHT_HINDWING_PATH}
                fill={`url(#${glassSheen})`}
                style={{ pointerEvents: "none" }}
              />
            )}
          </g>
          <path
            d={RIGHT_HINDWING_PATH}
            fill="none"
            stroke="currentColor"
            strokeWidth="1.25"
            strokeLinejoin="round"
          />

          <g
            fill="none"
            stroke="currentColor"
            strokeWidth="0.7"
            strokeLinecap="round"
            opacity="0.48"
            style={{ pointerEvents: "none" }}
          >
            <path d="M106,65 C126,47 152,34 180,30" />
            <path d="M108,67 C132,60 156,58 176,64" />
            <path d="M106,76 C124,91 138,106 150,122" />
          </g>
        </g>
      </g>

      {/* Sculpted thorax, abdomen & curved antennae with jewel tips */}
      <path
        d="M100,48 C97.4,59 97.2,86 100,111 C102.8,86 102.6,59 100,48 Z"
        fill="currentColor"
        fillOpacity="0.9"
      />
      <circle cx="100" cy="45" r="2.8" fill="currentColor" />
      <path
        d="M99,43 C94.5,30 88,22 81,18"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.15"
        strokeLinecap="round"
      />
      <path
        d="M101,43 C105.5,30 112,22 119,18"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.15"
        strokeLinecap="round"
      />
      <circle cx="80" cy="17.5" r="1.7" fill={isPainted ? washes.foreLeft : "currentColor"} />
      <circle cx="120" cy="17.5" r="1.7" fill={isPainted ? washes.foreRight : "currentColor"} />
    </svg>
  );
}
