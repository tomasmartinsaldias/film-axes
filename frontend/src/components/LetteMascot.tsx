"use client";

import { useEffect, useId, useState } from "react";

interface LetteMascotProps {
  /** True while the user is actively recording audio for the Copilot. */
  active: boolean;
  /** Normalized microphone input level in [0, 1] for subtle audio-reactive pulse. */
  audioLevel?: number;
}

type MascotGesture = "idle" | "nod" | "surprise" | "glasses3d";

const EXIT_DURATION_MS = 520;

const GESTURE_DURATIONS_MS: Record<Exclude<MascotGesture, "idle">, number> = {
  nod: 2050,
  surprise: 1600,
  glasses3d: 3400,
};

const ALL_GESTURES: Array<Exclude<MascotGesture, "idle">> = ["nod", "surprise", "glasses3d"];

function pickNextGesture(last: MascotGesture): Exclude<MascotGesture, "idle"> {
  const candidates = ALL_GESTURES.filter((g) => g !== last);
  return candidates[Math.floor(Math.random() * candidates.length)];
}

/**
 * Lette mascot rig faithfully ported from Advertisement/lette_bang_motion.html.
 * Enters from the left edge with headphones while recording, performs irregular
 * lightweight gestures (empathetic nod, surprise, 3D glasses), and backs out on stop.
 */
export function LetteMascot({ active, audioLevel = 0 }: LetteMascotProps) {
  const uid = useId().replace(/:/g, "");
  const clipC1 = `lette-clip-c1-${uid}`;
  const clipC2 = `lette-clip-c2-${uid}`;

  const [rendered, setRendered] = useState(active);
  const [visible, setVisible] = useState(active);
  const [gesture, setGesture] = useState<MascotGesture>("idle");

  useEffect(() => {
    if (active) {
      setRendered(true);
      const raf = requestAnimationFrame(() => {
        setVisible(true);
      });
      return () => cancelAnimationFrame(raf);
    }

    setVisible(false);
    setGesture("idle");
    const timer = window.setTimeout(() => {
      setRendered(false);
    }, EXIT_DURATION_MS);
    return () => window.clearTimeout(timer);
  }, [active]);

  // Single lightweight irregular scheduler: fires one-shot gestures at natural, non-periodic gaps.
  useEffect(() => {
    if (!active) {
      setGesture("idle");
      return;
    }

    const prefersReducedMotion =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReducedMotion) return;

    let timerId: number | null = null;
    let cancelled = false;
    let lastGesture: MascotGesture = "idle";

    const scheduleIdle = (delayMs: number) => {
      timerId = window.setTimeout(() => {
        if (cancelled) return;
        const next = pickNextGesture(lastGesture);
        lastGesture = next;
        setGesture(next);

        timerId = window.setTimeout(() => {
          if (cancelled) return;
          setGesture("idle");
          // Calm irregular rest gap between 3.2s and 6.5s
          const nextGap = 3200 + Math.round(Math.random() * 3300);
          scheduleIdle(nextGap);
        }, GESTURE_DURATIONS_MS[next]);
      }, delayMs);
    };

    // Initial gesture shortly after entering, varied randomly without immediate repeats
    scheduleIdle(1100 + Math.round(Math.random() * 900));

    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [active]);

  if (!rendered) return null;

  const clampedLevel = Math.max(0, Math.min(1, audioLevel));
  const pulseScale = 1 + clampedLevel * 0.14;
  const isNodding = gesture === "nod";
  const isSurprised = gesture === "surprise";
  const has3DGlasses = gesture === "glasses3d";

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed bottom-[4.85rem] left-2 z-30 select-none lg:top-1/2 lg:bottom-auto lg:left-0 lg:-translate-y-1/2"
    >
      <div
        data-testid="lette-mascot"
        data-state={visible ? "active" : "exiting"}
        data-gesture={gesture}
        className="transition-transform duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]"
        style={{
          transform: visible ? "translateX(4px)" : "translateX(-125%)",
        }}
      >
        <div className="relative h-16 w-28 sm:h-20 sm:w-32 lg:h-28 lg:w-44 xl:h-32 xl:w-52">
          <svg
            viewBox="-155 -105 310 180"
            className="h-full w-full overflow-visible drop-shadow-[0_12px_20px_rgba(0,0,0,0.45)]"
            xmlns="http://www.w3.org/2000/svg"
          >
            <defs>
              <clipPath id={clipC1}>
                <circle cx="-68" cy="0" r="46" />
              </clipPath>
              <clipPath id={clipC2}>
                <circle cx="0" cy="0" r="46" />
              </clipPath>
            </defs>

            {/* Mirrored horizontally so Lette peeks from the left edge looking right toward the chat */}
            <g transform="scale(-1, 1)">
              {/* Subtle ground shadow */}
              <ellipse cx="4" cy="60" rx="108" ry="8" fill="#05080B" opacity="0.28" />

              {/* 6 thick rounded boot-like feet from lette_bang_motion.html (stationary) */}
              <g>
                <path
                  d="M-88,36 v13 c0,5 -4,7 -10,7 h-6 c-4,0 -6,-2 -6,-5 c0,-3 2,-5 6,-5 h5 v-10 z"
                  fill="#FF8000"
                />
                <path
                  d="M-54,39 v13 c0,5 -4,7 -10,7 h-4 c-4,0 -6,-2 -6,-5 c0,-3 2,-5 6,-5 h3 v-10 z"
                  fill="#FF8000"
                />
                <path
                  d="M-20,39 v13 c0,5 -4,7 -10,7 h-6 c-4,0 -6,-2 -6,-5 c0,-3 2,-5 6,-5 h5 v-10 z"
                  fill="#00E054"
                />
                <path
                  d="M14,39 v13 c0,5 -4,7 -10,7 h-4 c-4,0 -6,-2 -6,-5 c0,-3 2,-5 6,-5 h3 v-10 z"
                  fill="#00E054"
                />
                <path
                  d="M48,39 v13 c0,5 -4,7 -10,7 h-6 c-4,0 -6,-2 -6,-5 c0,-3 2,-5 6,-5 h5 v-10 z"
                  fill="#40BCF4"
                />
                <path
                  d="M82,36 v13 c0,5 -4,7 -10,7 h-4 c-4,0 -6,-2 -6,-5 c0,-3 2,-5 6,-5 h3 v-10 z"
                  fill="#40BCF4"
                />
              </g>

              {/* Body leans gently on one-shot empathetic nod (no remount key so headphones stay put) */}
              <g className={isNodding ? "lette-body-nod-once" : ""}>
                {/* Low curly blue tail */}
                <path
                  d="M108,18 C120,22 128,12 123,4 C118,-2 111,6 118,12 C125,18 135,14 137,8"
                  fill="none"
                  stroke="#40BCF4"
                  strokeWidth="5.2"
                  strokeLinecap="round"
                />

                {/* 3 overlapping flat circles */}
                <circle cx="-68" cy="0" r="46" fill="#FF8000" />
                <circle cx="0" cy="0" r="46" fill="#00E054" />
                <circle cx="68" cy="0" r="46" fill="#40BCF4" />

                {/* Crisp white lens intersections */}
                <circle cx="0" cy="0" r="46" fill="#FFFFFF" clipPath={`url(#${clipC1})`} />
                <circle cx="68" cy="0" r="46" fill="#FFFFFF" clipPath={`url(#${clipC2})`} />

                {/* Head group: nod, surprise, or 3D glasses (no remount key) */}
                <g className={isNodding ? "lette-head-nod-once" : ""}>
                  {/* Thick curved antennae with round tips */}
                  <g className={`lette-antenna ${isSurprised ? "lette-antenna-perk" : ""}`}>
                    <path
                      d="M-81,-42 C-86,-56 -93,-63 -99,-64"
                      fill="none"
                      stroke="#FF8000"
                      strokeWidth="5.2"
                      strokeLinecap="round"
                    />
                    <circle cx="-101" cy="-65" r="7.5" fill="#FF8000" />
                    <path
                      d="M-56,-43 C-52,-56 -47,-63 -42,-65"
                      fill="none"
                      stroke="#FF8000"
                      strokeWidth="5.2"
                      strokeLinecap="round"
                    />
                    <circle cx="-41" cy="-66" r="7.5" fill="#FF8000" />
                  </g>

                  {/* Minimalist face with smooth transition to surprised expression */}
                  <ellipse
                    cx="-95"
                    cy="-2"
                    rx={isSurprised ? 5 : 4.4}
                    ry={isSurprised ? 7.2 : 5.6}
                    fill="#12171B"
                    style={{ transition: "all 260ms cubic-bezier(0.22, 1, 0.36, 1)" }}
                  />
                  <ellipse
                    cx="-60"
                    cy="-2"
                    rx={isSurprised ? 5 : 4.4}
                    ry={isSurprised ? 7.2 : 5.6}
                    fill="#12171B"
                    style={{ transition: "all 260ms cubic-bezier(0.22, 1, 0.36, 1)" }}
                  />

                  {/* Smile (fades out softly during surprise) */}
                  <path
                    d="M-85,4 Q-78,12 -71,4"
                    fill="none"
                    stroke="#12171B"
                    strokeWidth="4.2"
                    strokeLinecap="round"
                    style={{
                      opacity: isSurprised ? 0 : 1,
                      transition: "opacity 200ms ease",
                    }}
                  />

                  {/* Surprised "oh!" mouth (from lette_bang_motion.html) */}
                  <g
                    style={{
                      opacity: isSurprised ? 1 : 0,
                      transform: isSurprised ? "scale(1)" : "scale(0.65)",
                      transformOrigin: "-77.5px 9px",
                      transition: "all 240ms cubic-bezier(0.22, 1, 0.36, 1)",
                    }}
                  >
                    <ellipse cx="-77.5" cy="9" rx="6.5" ry="7.8" fill="#12171B" />
                    <ellipse cx="-77.5" cy="13" rx="3.8" ry="2.4" fill="#FF6B7A" />
                  </g>

                  {/* 3D cinema glasses sliding smoothly from the front onto the face */}
                  <g
                    data-testid="lette-3d-glasses"
                    className={`lette-3d-glasses ${has3DGlasses ? "lette-3d-glasses-on" : ""}`}
                  >
                    {/* Temple arm resting back toward the earcup */}
                    <path d="M-48,-5 L-26,-2" stroke="#1B232B" strokeWidth="3.2" strokeLinecap="round" />
                    {/* Cyan lens (front eye in mirrored view) */}
                    <rect
                      x="-107"
                      y="-11"
                      width="24"
                      height="17"
                      rx="4"
                      fill="#40BCF4"
                      fillOpacity="0.52"
                      stroke="#1B232B"
                      strokeWidth="3.2"
                    />
                    {/* Bridge */}
                    <path d="M-83,-5 Q-77.5,-8 -72,-5" fill="none" stroke="#1B232B" strokeWidth="3.2" />
                    {/* Red lens (back eye in mirrored view) */}
                    <rect
                      x="-72"
                      y="-11"
                      width="24"
                      height="17"
                      rx="4"
                      fill="#E85348"
                      fillOpacity="0.52"
                      stroke="#1B232B"
                      strokeWidth="3.2"
                    />
                    {/* Subtle lens glint */}
                    <path d="M-102,-7 L-97,-2" stroke="#FFFFFF" strokeWidth="1.5" strokeLinecap="round" opacity="0.55" />
                    <path d="M-67,-7 L-62,-2" stroke="#FFFFFF" strokeWidth="1.5" strokeLinecap="round" opacity="0.55" />
                  </g>

                  {/* Studio headphones that drop onto Lette's head while recording */}
                  <g className={visible ? "lette-headphones-in" : ""} data-testid="lette-headphones">
                    <path
                      d="M-112,-14 C-112,-56 -24,-56 -24,-14"
                      fill="none"
                      stroke="#1B232B"
                      strokeWidth="7.5"
                      strokeLinecap="round"
                    />
                    <path
                      d="M-108,-22 C-102,-52 -34,-52 -28,-22"
                      fill="none"
                      stroke="#4B5B69"
                      strokeWidth="2"
                      strokeLinecap="round"
                      opacity="0.7"
                    />
                    <rect x="-121" y="-17" width="14" height="30" rx="7" fill="#1B232B" stroke="#4B5B69" strokeWidth="1.6" />
                    <rect x="-116" y="-11" width="5" height="18" rx="2.5" fill="#40BCF4" opacity="0.85" />
                    <g transform={`translate(-26, -2) scale(${pulseScale.toFixed(3)})`}>
                      <rect x="-6" y="-16" width="16" height="32" rx="8" fill="#1B232B" stroke="#4B5B69" strokeWidth="1.8" />
                      <circle cx="2" cy="0" r="6" fill="#273440" />
                      <circle cx="2" cy="0" r="3.2" fill="#00E054" />
                    </g>
                    <path
                      className="lette-wave-1"
                      d="M-130,-10 C-135,-3 -135,5 -130,12"
                      fill="none"
                      stroke="#40BCF4"
                      strokeWidth="2.4"
                      strokeLinecap="round"
                    />
                    <path
                      className="lette-wave-2"
                      d="M-137,-15 C-144,-5 -144,7 -137,17"
                      fill="none"
                      stroke="#00E054"
                      strokeWidth="2.2"
                      strokeLinecap="round"
                    />
                  </g>
                </g>
              </g>
            </g>
          </svg>
        </div>
      </div>
    </div>
  );
}
