"use client";

import { useId } from "react";

interface LetteLogoProps {
  className?: string;
}

/**
 * Lette brand mark: the faceless caterpillar formed by three overlapping circles
 * (orange -> green -> sky blue) with two crisp white intersections, curved
 * antennae, and a curled tail.
 */
export function LetteLogo({ className = "h-7 w-12" }: LetteLogoProps) {
  const uid = useId().replace(/:/g, "");
  const clipFirst = `lette-logo-c1-${uid}`;
  const clipSecond = `lette-logo-c2-${uid}`;

  return (
    <svg
      viewBox="-122 -72 262 124"
      className={className}
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <defs>
        <clipPath id={clipFirst}>
          <circle cx="-54" cy="0" r="36" />
        </clipPath>
        <clipPath id={clipSecond}>
          <circle cx="0" cy="0" r="36" />
        </clipPath>
      </defs>

      {/* Curved antennae */}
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

      {/* Curled blue tail */}
      <path
        d="M84,14 C96,18 104,8 99,1 C94,-5 87,3 94,9 C101,15 111,11 114,5"
        fill="none"
        stroke="#40BCF4"
        strokeWidth="4.4"
        strokeLinecap="round"
      />

      {/* Three overlapping circles */}
      <circle cx="-54" cy="0" r="36" fill="#FF8000" />
      <circle cx="0" cy="0" r="36" fill="#00E054" />
      <circle cx="54" cy="0" r="36" fill="#40BCF4" />

      {/* Crisp white lens intersections */}
      <circle cx="0" cy="0" r="36" fill="#FFFFFF" clipPath={`url(#${clipFirst})`} />
      <circle cx="54" cy="0" r="36" fill="#FFFFFF" clipPath={`url(#${clipSecond})`} />
    </svg>
  );
}
