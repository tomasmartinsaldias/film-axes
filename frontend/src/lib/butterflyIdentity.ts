import type {
  LoggedFilmEntry,
  MemoryItem,
  OnboardingConsolidateResponse,
  UserLibraryState,
} from "./types";

export interface GenrePigment {
  key: string;
  label: string;
  color: string;
  wash: string;
  ring: string;
  highlight: string;
}

export interface ButterflyInputs {
  onboarding: OnboardingConsolidateResponse | null;
  library: Pick<UserLibraryState, "saved" | "watched">;
  memory: MemoryItem[];
  reviews: Record<string, LoggedFilmEntry[]>;
}

export type ButterflyEdgeMode = "organic" | "straight" | "fractured";

export interface TraitSourceBreakdown {
  coldStart: number;
  interactions: number;
  agenda: number;
}

export interface ButterflyTrait {
  key: string;
  label: string;
  color: string;
  wash: string;
  ring: string;
  highlight: string;
  score: number;
  share: number;
  dotScale: number;
  breakdown: TraitSourceBreakdown;
  dispersion: number;
  edgeMode: ButterflyEdgeMode;
}

export interface FractalSubFacet {
  id: string;
  level: 1 | 2;
  source: "coldStart" | "interactions" | "agenda";
  pathD: string;
  mirroredPathD: string;
  fill: string;
  opacity: number;
}

export interface VoronoiCell {
  id: string;
  wing: "fore" | "hind";
  genreKey: string;
  label: string;
  color: string;
  wash: string;
  ring: string;
  highlight: string;
  seedX: number;
  seedY: number;
  centroidX: number;
  centroidY: number;
  area: number;
  powerWeight: number;
  edgeMode: ButterflyEdgeMode;
  dispersion: number;
  pathD: string;
  mirroredPathD: string;
  subFacets: FractalSubFacet[];
}

export interface ButterflySpot {
  id: string;
  wing: "fore" | "hind";
  genreKey: string;
  cx: number;
  cy: number;
  r: number;
  rx: number;
  ry: number;
  rotate: number;
  color: string;
  wash: string;
  ring: string;
  opacity: number;
  hasHalo: boolean;
  hasPearl: boolean;
}

export interface ButterflyMarginalDot {
  id: string;
  wing: "fore" | "hind";
  cx: number;
  cy: number;
  r: number;
  color: string;
}

export type ButterflyStage = "unpainted" | "sprout" | "evolving" | "radiant";

export interface ButterflyIdentity {
  seed: number;
  totalSignals: number;
  maturity: number;
  stage: ButterflyStage;
  stageLabel: string;
  sources: {
    coldStart: number;
    interactions: number;
    agenda: number;
  };
  traits: ButterflyTrait[];
  wingWashes: {
    foreLeft: string;
    foreRight: string;
    hindLeft: string;
    hindRight: string;
    washOpacity: number;
  };
  voronoiCells: VoronoiCell[];
  spots: ButterflySpot[];
  marginalDots: ButterflyMarginalDot[];
}

export const GENRE_PALETTE: Record<string, GenrePigment> = {
  Drama: { key: "Drama", label: "Drama", color: "#D63826", wash: "#F2846E", ring: "#7D180E", highlight: "#FF9E8A" },
  Thriller: { key: "Thriller", label: "Thriller", color: "#0F4C5C", wash: "#3E8294", ring: "#072730", highlight: "#77C4D6" },
  "Sci-Fi": { key: "Sci-Fi", label: "Ciencia ficción", color: "#0077CC", wash: "#55B8FA", ring: "#003E73", highlight: "#9CE0FF" },
  Comedy: { key: "Comedy", label: "Comedia", color: "#F2A900", wash: "#FFD166", ring: "#9E6600", highlight: "#FFE59E" },
  Crime: { key: "Crime", label: "Policial y crimen", color: "#9E1B32", wash: "#D95F76", ring: "#540A18", highlight: "#FF9BB0" },
  Horror: { key: "Horror", label: "Terror", color: "#5C1A6B", wash: "#A35BB5", ring: "#2E0838", highlight: "#D99CE8" },
  Romance: { key: "Romance", label: "Romance", color: "#E03A6E", wash: "#F78EB0", ring: "#87143B", highlight: "#FFB8CF" },
  Mystery: { key: "Mystery", label: "Misterio", color: "#2A4D8F", wash: "#6D93D9", ring: "#122652", highlight: "#A6C4FF" },
  Action: { key: "Action", label: "Acción", color: "#F05A1A", wash: "#FA9B6B", ring: "#992E04", highlight: "#FFC2A1" },
  Animation: { key: "Animation", label: "Animación", color: "#0E9F8B", wash: "#5ED4C2", ring: "#05594D", highlight: "#9DF2E5" },
  Fantasy: { key: "Fantasy", label: "Fantasía", color: "#5B44E8", wash: "#9F90FA", ring: "#2B1B94", highlight: "#CBC2FF" },
  Documentary: { key: "Documentary", label: "Documental", color: "#3C7A22", wash: "#7EB863", ring: "#1E450D", highlight: "#B2E39B" },
  Adventure: { key: "Adventure", label: "Aventura", color: "#DE7800", wash: "#FAAD52", ring: "#854300", highlight: "#FFD199" },
  Biography: { key: "Biography", label: "Biografía", color: "#9C552E", wash: "#CF916B", ring: "#572B12", highlight: "#EDBEA1" },
  History: { key: "History", label: "Historia", color: "#B3831E", wash: "#E3BA62", ring: "#694908", highlight: "#F7DC9E" },
  War: { key: "War", label: "Bélico", color: "#556146", wash: "#8E9C7B", ring: "#2B3322", highlight: "#BAC7A9" },
  Western: { key: "Western", label: "Western", color: "#C95F14", wash: "#E89B5F", ring: "#753204", highlight: "#FFC799" },
  Music: { key: "Music", label: "Música", color: "#D12C82", wash: "#F27DBB", ring: "#7A0E47", highlight: "#FFB3DC" },
  Musical: { key: "Musical", label: "Musical", color: "#D12C82", wash: "#F27DBB", ring: "#7A0E47", highlight: "#FFB3DC" },
  "Film-Noir": { key: "Film-Noir", label: "Cine negro", color: "#232C47", wash: "#5E6B94", ring: "#0D1221", highlight: "#98A6CF" },
  Family: { key: "Family", label: "Familiar", color: "#27A86A", wash: "#76DBAA", ring: "#0E6139", highlight: "#B0F2D2" },
  Sport: { key: "Sport", label: "Deporte", color: "#0E8A58", wash: "#5AC99C", ring: "#054D2F", highlight: "#9CEBD0" },
};

const FALLBACK_PIGMENT: GenrePigment = {
  key: "Other",
  label: "Cineclub",
  color: "#D9621F",
  wash: "#F2A679",
  ring: "#7D2C05",
  highlight: "#FFD0B0",
};

const MEMORY_GENRE_KEYWORDS: Array<{ genre: string; terms: string[] }> = [
  { genre: "Sci-Fi", terms: ["ciencia ficción", "ciencia ficcion", "sci-fi", "scifi", "espacial", "distopía"] },
  { genre: "Thriller", terms: ["thriller", "suspenso", "tensión", "paranoia"] },
  { genre: "Drama", terms: ["drama", "dramátic", "intimismo", "íntimo"] },
  { genre: "Comedy", terms: ["comedia", "comedy", "humor", "sátira", "satira"] },
  { genre: "Crime", terms: ["policial", "crimen", "crime", "robos", "mafia", "heist"] },
  { genre: "Horror", terms: ["terror", "horror", "sobrenatural", "slasher"] },
  { genre: "Romance", terms: ["romance", "romántic", "amor"] },
  { genre: "Mystery", terms: ["misterio", "mystery", "enigma", "detective"] },
  { genre: "Action", terms: ["acción", "accion", "action", "persecución"] },
  { genre: "Animation", terms: ["animación", "animacion", "animada", "animation"] },
  { genre: "Fantasy", terms: ["fantasía", "fantasia", "fantasy", "magia"] },
  { genre: "Documentary", terms: ["documental", "documentary", "no ficción"] },
  { genre: "Adventure", terms: ["aventura", "adventure", "viaje", "expedición"] },
  { genre: "Film-Noir", terms: ["cine negro", "film-noir", "noir"] },
  { genre: "Western", terms: ["western", "lejano oeste"] },
  { genre: "War", terms: ["bélico", "belico", "war", "guerra"] },
  { genre: "Musical", terms: ["musical"] },
  { genre: "Music", terms: ["música", "musica", "music"] },
  { genre: "History", terms: ["historia", "históric", "history"] },
  { genre: "Biography", terms: ["biografía", "biografia", "biopic", "biography"] },
  { genre: "Family", terms: ["familiar", "family"] },
  { genre: "Sport", terms: ["deporte", "sport"] },
];

const VORONOI_SEED_ANCHORS: ReadonlyArray<{ wing: "fore" | "hind"; x: number; y: number }> = [
  { wing: "fore", x: 34, y: 34 },
  { wing: "fore", x: 64, y: 34 },
  { wing: "fore", x: 46, y: 58 },
  { wing: "hind", x: 56, y: 98 },
  { wing: "fore", x: 20, y: 50 },
  { wing: "hind", x: 76, y: 96 },
  { wing: "fore", x: 78, y: 56 },
  { wing: "hind", x: 54, y: 120 },
  { wing: "fore", x: 56, y: 74 },
];

const LEFT_WING_BOUNDARY: ReadonlyArray<[number, number]> = [
  [4, 10],
  [99, 10],
  [99, 138],
  [4, 138],
];

type Pt = [number, number];

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function getPigment(genre: string): GenrePigment {
  if (GENRE_PALETTE[genre]) return GENRE_PALETTE[genre];
  const matched = Object.values(GENRE_PALETTE).find(
    (entry) => entry.key.toLowerCase() === genre.trim().toLowerCase(),
  );
  return matched ?? { ...FALLBACK_PIGMENT, key: genre, label: genre };
}

function hashSeed(parts: string[]): number {
  let h = 2166136261;
  const joined = parts.join("|");
  for (let i = 0; i < joined.length; i += 1) {
    h ^= joined.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function canonicalGenreKey(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (GENRE_PALETTE[trimmed]) return trimmed;
  const found = Object.keys(GENRE_PALETTE).find(
    (k) => k.toLowerCase() === trimmed.toLowerCase(),
  );
  return found ?? trimmed;
}

function polygonArea(poly: Pt[]): number {
  if (poly.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < poly.length; i += 1) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    sum += x1 * y2 - x2 * y1;
  }
  return Math.abs(sum) * 0.5;
}

function polygonCentroid(poly: Pt[]): Pt {
  if (poly.length === 0) return [50, 60];
  let cx = 0;
  let cy = 0;
  let signedArea = 0;
  for (let i = 0; i < poly.length; i += 1) {
    const [x0, y0] = poly[i];
    const [x1, y1] = poly[(i + 1) % poly.length];
    const a = x0 * y1 - x1 * y0;
    signedArea += a;
    cx += (x0 + x1) * a;
    cy += (y0 + y1) * a;
  }
  if (Math.abs(signedArea) < 1e-4) {
    const sx = poly.reduce((acc, p) => acc + p[0], 0) / poly.length;
    const sy = poly.reduce((acc, p) => acc + p[1], 0) / poly.length;
    return [sx, sy];
  }
  const factor = 1 / (3 * signedArea);
  return [cx * factor, cy * factor];
}

/**
 * Clips convex polygon by half-plane `a * x + b * y <= c`.
 */
function clipPolygonByHalfPlane(
  poly: Pt[],
  a: number,
  b: number,
  c: number,
): Pt[] {
  if (poly.length === 0) return [];
  const out: Pt[] = [];
  const eps = 1e-6;
  for (let i = 0; i < poly.length; i += 1) {
    const curr = poly[i];
    const prev = poly[(i + poly.length - 1) % poly.length];
    const currVal = a * curr[0] + b * curr[1] - c;
    const prevVal = a * prev[0] + b * prev[1] - c;
    const currInside = currVal <= eps;
    const prevInside = prevVal <= eps;

    if (currInside !== prevInside) {
      const denom = prevVal - currVal;
      const t = Math.abs(denom) < 1e-9 ? 0.5 : prevVal / denom;
      out.push([
        prev[0] + t * (curr[0] - prev[0]),
        prev[1] + t * (curr[1] - prev[1]),
      ]);
    }
    if (currInside) {
      out.push(curr);
    }
  }
  return out;
}

function buildEdgePath(
  vertices: Pt[],
  mode: ButterflyEdgeMode,
  rngSeed: number,
  mirror: boolean,
): string {
  if (vertices.length < 3) return "";
  const pts: Pt[] = vertices.map(([x, y]) => [mirror ? 200 - x : x, y]);
  if (mode === "straight") {
    return (
      pts
        .map(([x, y], idx) => `${idx === 0 ? "M" : "L"}${round1(x)},${round1(y)}`)
        .join(" ") + " Z"
    );
  }

  const rng = mulberry32(rngSeed ^ (mirror ? 0x9e3779b9 : 0));
  const cmds: string[] = [`M${round1(pts[0][0])},${round1(pts[0][1])}`];
  for (let i = 0; i < pts.length; i += 1) {
    const p1 = pts[i];
    const p2 = pts[(i + 1) % pts.length];
    const dx = p2[0] - p1[0];
    const dy = p2[1] - p1[1];
    const len = Math.hypot(dx, dy);
    if (len < 3) {
      cmds.push(`L${round1(p2[0])},${round1(p2[1])}`);
      continue;
    }
    const nx = -dy / len;
    const ny = dx / len;
    const sign = (i % 2 === 0 ? 1 : -1) * (mirror ? -1 : 1);

    if (mode === "organic") {
      const bow = Math.min(3.8, len * 0.16) * (0.65 + rng() * 0.65) * sign;
      const cx = (p1[0] + p2[0]) * 0.5 + nx * bow;
      const cy = (p1[1] + p2[1]) * 0.5 + ny * bow;
      cmds.push(`Q${round1(cx)},${round1(cy)} ${round1(p2[0])},${round1(p2[1])}`);
    } else {
      // Fractured crystalline boundary: 2 jagged micro-vertices per edge
      const amp1 = Math.min(3.4, len * 0.15) * (0.6 + rng() * 0.7) * sign;
      const amp2 = Math.min(2.8, len * 0.13) * (0.5 + rng() * 0.7) * -sign;
      const q1x = p1[0] + dx * 0.34 + nx * amp1;
      const q1y = p1[1] + dy * 0.34 + ny * amp1;
      const q2x = p1[0] + dx * 0.68 + nx * amp2;
      const q2y = p1[1] + dy * 0.68 + ny * amp2;
      cmds.push(
        `L${round1(q1x)},${round1(q1y)} L${round1(q2x)},${round1(q2y)} L${round1(p2[0])},${round1(p2[1])}`,
      );
    }
  }
  cmds.push("Z");
  return cmds.join(" ");
}

function insetPoly(poly: Pt[], center: Pt, factor: number): Pt[] {
  return poly.map(([x, y]) => [
    center[0] + (x - center[0]) * factor,
    center[1] + (y - center[1]) * factor,
  ]);
}

function buildFractalSubFacets(
  cellId: string,
  poly: Pt[],
  centroid: Pt,
  trait: ButterflyTrait,
  intensity: number,
  area: number,
  edgeMode: ButterflyEdgeMode,
  rngSeed: number,
): FractalSubFacet[] {
  if (poly.length < 3) return [];

  const allSources: Array<{
    source: "coldStart" | "interactions" | "agenda";
    weight: number;
    fill: string;
  }> = [
    { source: "coldStart", weight: trait.breakdown.coldStart, fill: trait.highlight },
    { source: "interactions", weight: trait.breakdown.interactions, fill: trait.color },
    { source: "agenda", weight: trait.breakdown.agenda, fill: trait.ring },
  ];
  const activeSources = allSources.filter((s) => s.weight > 0.01);

  if (activeSources.length === 0) {
    activeSources.push({ source: "coldStart", weight: 1, fill: trait.highlight });
  }

  const out: FractalSubFacet[] = [];
  const subEdgeMode: ButterflyEdgeMode = edgeMode === "organic" ? "organic" : "straight";
  const edgeCount = poly.length;

  // Map polygon edges to source sectors proportional to breakdown shares
  const sectorWeights = activeSources.map((s) => s.weight);
  const weightSum = sectorWeights.reduce((a, b) => a + b, 0) || 1;
  const spans: number[] = sectorWeights.map((w) =>
    Math.max(1, Math.round((w / weightSum) * edgeCount)),
  );
  let assigned = spans.reduce((a, b) => a + b, 0);
  while (assigned > edgeCount && spans.some((v) => v > 1)) {
    const maxIdx = spans.indexOf(Math.max(...spans));
    spans[maxIdx] -= 1;
    assigned -= 1;
  }

  let cursor = 0;
  for (let sIdx = 0; sIdx < activeSources.length && cursor < edgeCount; sIdx += 1) {
    const srcInfo = activeSources[sIdx];
    const span =
      sIdx === activeSources.length - 1
        ? edgeCount - cursor
        : Math.max(1, Math.min(spans[sIdx], edgeCount - cursor));
    const sectorPoly: Pt[] = [centroid];
    for (let k = 0; k <= span; k += 1) {
      sectorPoly.push(poly[(cursor + k) % edgeCount]);
    }
    cursor += span;

    if (sectorPoly.length < 3 || polygonArea(sectorPoly) < 8) continue;
    const sc = polygonCentroid(sectorPoly);
    const level1Poly = insetPoly(sectorPoly, sc, 0.84);
    const l1Seed = rngSeed + sIdx * 101;
    const pathD = buildEdgePath(level1Poly, subEdgeMode, l1Seed, false);
    const mirroredPathD = buildEdgePath(level1Poly, subEdgeMode, l1Seed, true);

    out.push({
      id: `${cellId}-l1-${srcInfo.source}`,
      level: 1,
      source: srcInfo.source,
      pathD,
      mirroredPathD,
      fill: srcInfo.fill,
      opacity: round1(0.22 + Math.min(0.32, srcInfo.weight * 0.28)),
    });

    // Level 2 fractal recursion: crystalline core shard inside each rich sub-metric sector
    if (intensity >= 0.22 || area >= 150) {
      const l2Poly = insetPoly(level1Poly, sc, 0.52);
      if (polygonArea(l2Poly) >= 3) {
        const l2Seed = l1Seed + 37;
        out.push({
          id: `${cellId}-l2-${srcInfo.source}`,
          level: 2,
          source: srcInfo.source,
          pathD: buildEdgePath(l2Poly, edgeMode === "fractured" ? "fractured" : "straight", l2Seed, false),
          mirroredPathD: buildEdgePath(l2Poly, edgeMode === "fractured" ? "fractured" : "straight", l2Seed, true),
          fill: sIdx === 0 ? "#FFFFFF" : trait.highlight,
          opacity: round1(0.26 + intensity * 0.28),
        });
      }
    }
  }

  return out;
}

export function computeButterflyIdentity(inputs: ButterflyInputs): ButterflyIdentity {
  const weights: Record<string, number> = {};
  const genreSources: Record<string, TraitSourceBreakdown> = {};
  const dislikedGenres = new Set<string>();
  const seedParts: string[] = [];
  let coldStartSignals = 0;
  let interactionSignals = 0;
  let agendaSignals = 0;

  const addWeight = (
    rawGenre: string,
    delta: number,
    source: keyof TraitSourceBreakdown,
  ) => {
    const key = canonicalGenreKey(rawGenre);
    if (!key) return;
    weights[key] = (weights[key] ?? 0) + delta;
    if (!genreSources[key]) {
      genreSources[key] = { coldStart: 0, interactions: 0, agenda: 0 };
    }
    if (delta > 0) {
      genreSources[key][source] += delta;
    } else {
      dislikedGenres.add(key);
    }
  };

  // Source 1: Cold start (categories, selected anchors, consolidated topics)
  if (inputs.onboarding) {
    for (const cat of inputs.onboarding.selected_categories ?? []) {
      addWeight(cat, 2.2, "coldStart");
      coldStartSignals += 1;
      seedParts.push(`cat:${cat}`);
    }
    for (const anchor of inputs.onboarding.selected_anchors ?? []) {
      coldStartSignals += 1;
      seedParts.push(`anc:${anchor.tconst}`);
      for (const g of anchor.genres ?? []) {
        addWeight(g, 1.4, "coldStart");
      }
    }
    for (const topic of inputs.onboarding.topics ?? []) {
      for (const g of topic.genres ?? []) {
        addWeight(g, 1.1, "coldStart");
      }
    }
  }

  // Source 2: Interaction memory (Explore / Modal feedback + conversational memories)
  for (const entry of Object.values(inputs.library.watched ?? {})) {
    interactionSignals += 1;
    seedParts.push(`w:${entry.film.tconst}:${entry.status}`);
    const weight =
      entry.status === "like" ? 2.6 : entry.status === "seen" ? 1.2 : -0.7;
    for (const g of entry.film.genres ?? []) {
      addWeight(g, weight, "interactions");
    }
  }

  for (const item of inputs.memory ?? []) {
    if (item.id.startsWith("onb-")) continue;
    const text = item.text.toLowerCase();
    let matchedAny = false;
    for (const rule of MEMORY_GENRE_KEYWORDS) {
      if (rule.terms.some((term) => text.includes(term))) {
        addWeight(rule.genre, 1.6, "interactions");
        matchedAny = true;
      }
    }
    if (matchedAny) {
      interactionSignals += 1;
      seedParts.push(`mem:${item.id}`);
    }
  }

  // Source 3: User agenda & diary (Saved films + Copilot logged reviews)
  for (const film of inputs.library.saved ?? []) {
    agendaSignals += 1;
    seedParts.push(`sav:${film.tconst}`);
    for (const g of film.genres ?? []) {
      addWeight(g, 1.8, "agenda");
    }
  }

  for (const [tconst, entries] of Object.entries(inputs.reviews ?? {})) {
    const latest = entries[0];
    if (!latest) continue;
    agendaSignals += 1;
    const rating = latest.rating;
    seedParts.push(`rev:${tconst}:${rating ?? "seen"}`);
    const weight = rating == null ? 1.5 : rating >= 4 ? 3.0 : rating >= 3 ? 1.6 : 0.5;
    for (const g of latest.film?.genres ?? []) {
      addWeight(g, weight, "agenda");
    }
  }

  const totalSignals = coldStartSignals + interactionSignals + agendaSignals;

  const positiveEntries = Object.entries(weights)
    .map(([key, score]) => [key, Math.max(0, score)] as const)
    .filter(([, score]) => score > 0.05)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));

  const topEntries = positiveEntries.slice(0, 6);
  const totalTopScore = topEntries.reduce((sum, [, s]) => sum + s, 0) || 1;
  const maxScore = topEntries[0]?.[1] ?? 1;

  const traits: ButterflyTrait[] = topEntries.map(([key, score]) => {
    const pigment = getPigment(key);
    const ratio = maxScore > 0 ? score / maxScore : 0;
    const rawBrk = genreSources[key] ?? { coldStart: score, interactions: 0, agenda: 0 };
    const brkSum = rawBrk.coldStart + rawBrk.interactions + rawBrk.agenda || 1;
    const breakdown: TraitSourceBreakdown = {
      coldStart: rawBrk.coldStart / brkSum,
      interactions: rawBrk.interactions / brkSum,
      agenda: rawBrk.agenda / brkSum,
    };

    // Normalized Shannon entropy across the 3 sources -> dispersion in [0, 1]
    const probs = [breakdown.coldStart, breakdown.interactions, breakdown.agenda].filter(
      (p) => p > 0,
    );
    const entropy =
      probs.length <= 1
        ? 0
        : -probs.reduce((acc, p) => acc + p * Math.log(p), 0) / Math.log(3);
    const dispersion = Math.max(0, Math.min(1, entropy));
    const intensity = Math.min(1, score / 12);

    const edgeMode: ButterflyEdgeMode =
      intensity >= 0.72 || dislikedGenres.has(key)
        ? "fractured"
        : dispersion >= 0.45
          ? "organic"
          : "straight";

    return {
      key: pigment.key,
      label: pigment.label,
      color: pigment.color,
      wash: pigment.wash,
      ring: pigment.ring,
      highlight: pigment.highlight,
      score: round1(score),
      share: score / totalTopScore,
      dotScale: Math.min(1, Math.max(0.42, 0.42 + ratio * 0.58)),
      breakdown,
      dispersion: Math.round(dispersion * 100) / 100,
      edgeMode,
    };
  });

  const maturity = Math.min(1, totalSignals / 24);
  const stage: ButterflyStage =
    traits.length === 0 || totalSignals === 0
      ? "unpainted"
      : totalSignals < 6
        ? "sprout"
        : totalSignals < 15
          ? "evolving"
          : "radiant";

  const stageLabel =
    stage === "unpainted"
      ? "Sin pintar"
      : stage === "sprout"
        ? "Brote inicial"
        : stage === "evolving"
          ? "En evolución"
          : "Identidad plena";

  const primary = traits[0] ?? FALLBACK_PIGMENT;
  const secondary = traits[1] ?? primary;
  const tertiary = traits[2] ?? secondary;
  const fourth = traits[3] ?? primary;

  const wingWashes = {
    foreLeft: primary.wash,
    foreRight: secondary.wash,
    hindLeft: tertiary.wash,
    hindRight: fourth.wash,
    washOpacity: stage === "unpainted" ? 0.04 : 0.2 + maturity * 0.22,
  };

  seedParts.sort();
  const seed = hashSeed([
    ...seedParts,
    ...traits.map((t) => `${t.key}:${t.score}`),
  ]);
  const rng = mulberry32(seed || 42);

  // ── 1) Weighted Voronoi (Power Diagram) across the left wing domain ──
  const voronoiCells: VoronoiCell[] = [];
  if (stage !== "unpainted" && traits.length > 0) {
    const desiredCount = Math.min(
      VORONOI_SEED_ANCHORS.length,
      Math.max(6, Math.min(9, traits.length * 2)),
    );
    const sites: Array<{
      id: string;
      wing: "fore" | "hind";
      x: number;
      y: number;
      trait: ButterflyTrait;
      powerWeight: number;
    }> = [];

    for (let idx = 0; idx < desiredCount; idx += 1) {
      const anchor = VORONOI_SEED_ANCHORS[idx];
      const trait = traits[idx % traits.length];
      const echoDecay = idx >= traits.length ? 0.8 : 1;
      const intensity = Math.min(1, trait.score / 12);
      const jitterX = (rng() - 0.5) * 6;
      const jitterY = (rng() - 0.5) * 6;
      // Power weight W_i^2 scales with trait intensity & share so stronger genres push neighbors
      const powerRadius = (12 + intensity * 19 + trait.share * 14) * echoDecay;
      sites.push({
        id: `cell-${idx}-${trait.key}`,
        wing: anchor.wing,
        x: Math.max(10, Math.min(90, anchor.x + jitterX)),
        y: Math.max(16, Math.min(126, anchor.y + jitterY)),
        trait,
        powerWeight: powerRadius * powerRadius,
      });
    }

    const computePoly = (siteIdx: number, damping: number): Pt[] => {
      const s = sites[siteIdx];
      let poly: Pt[] = [...LEFT_WING_BOUNDARY];
      for (let j = 0; j < sites.length; j += 1) {
        if (j === siteIdx) continue;
        const o = sites[j];
        // Power diagram half-plane: 2(ox - sx)x + 2(oy - sy)y <= (ox^2 + oy^2 - Wo) - (sx^2 + sy^2 - Ws)
        const a = 2 * (o.x - s.x);
        const b = 2 * (o.y - s.y);
        const c =
          o.x * o.x +
          o.y * o.y -
          o.powerWeight * damping -
          (s.x * s.x + s.y * s.y - s.powerWeight * damping);
        poly = clipPolygonByHalfPlane(poly, a, b, c);
        if (poly.length < 3) break;
      }
      return poly;
    };

    for (let i = 0; i < sites.length; i += 1) {
      const s = sites[i];
      let poly = computePoly(i, 0.55);
      let area = polygonArea(poly);
      // Safety damping if extreme weights swallowed a tiny neighbor cell completely
      if (area < 24 || poly.length < 3) {
        poly = computePoly(i, 0.18);
        area = polygonArea(poly);
      }
      if (area < 12 || poly.length < 3) continue;

      const centroid = polygonCentroid(poly);
      const cellSeed = (seed + (i + 1) * 7919) >>> 0;
      const intensity = Math.min(1, s.trait.score / 12);
      const subFacets = buildFractalSubFacets(
        s.id,
        poly,
        centroid,
        s.trait,
        intensity,
        area,
        s.trait.edgeMode,
        cellSeed,
      );

      voronoiCells.push({
        id: s.id,
        wing: s.wing,
        genreKey: s.trait.key,
        label: s.trait.label,
        color: s.trait.color,
        wash: s.trait.wash,
        ring: s.trait.ring,
        highlight: s.trait.highlight,
        seedX: round1(s.x),
        seedY: round1(s.y),
        centroidX: round1(centroid[0]),
        centroidY: round1(centroid[1]),
        area: round1(area),
        powerWeight: round1(s.powerWeight),
        edgeMode: s.trait.edgeMode,
        dispersion: s.trait.dispersion,
        pathD: buildEdgePath(poly, s.trait.edgeMode, cellSeed, false),
        mirroredPathD: buildEdgePath(poly, s.trait.edgeMode, cellSeed, true),
        subFacets,
      });
    }
  }

  // ── 2) Proportional pigment ocelli spots anchored at Voronoi cell centroids ──
  const spots: ButterflySpot[] = [];
  if (stage !== "unpainted" && voronoiCells.length > 0) {
    const spotsByTrait: Record<string, number> = {};
    for (const cell of voronoiCells) {
      const trait = traits.find((t) => t.key === cell.genreKey) ?? traits[0];
      const idx = spotsByTrait[trait.key] ?? 0;
      spotsByTrait[trait.key] = idx + 1;
      const intensity = Math.min(1, trait.score / 12);
      const decay = idx === 0 ? 1 : Math.max(0.58, 0.9 - idx * 0.14);
      const baseRadius = 3.2 + intensity * 5.8 + trait.share * 4.4;
      const r = Math.min(13.2, Math.max(2.8, baseRadius * decay * (0.9 + rng() * 0.18)));
      const ellipseRatio = 0.82 + rng() * 0.28;

      spots.push({
        id: `${trait.key}-${cell.wing}-${idx}`,
        wing: cell.wing,
        genreKey: trait.key,
        cx: cell.centroidX,
        cy: cell.centroidY,
        r: round1(r),
        rx: round1(r),
        ry: round1(r * ellipseRatio),
        rotate: Math.round((rng() - 0.5) * 44),
        color: trait.color,
        wash: trait.wash,
        ring: trait.ring,
        opacity: Math.round((0.58 + intensity * 0.24) * 100) / 100,
        hasHalo: r >= 6.4,
        hasPearl: r >= 7.8,
      });
    }
  }

  // Delicate marginal pearls along wing borders
  const marginalDots: ButterflyMarginalDot[] = [];
  if (stage !== "unpainted" && traits.length > 0 && maturity >= 0.18) {
    const edgeCoords: Array<{ wing: "fore" | "hind"; cx: number; cy: number }> = [
      { wing: "fore", cx: 16, cy: 30 },
      { wing: "fore", cx: 13, cy: 43 },
      { wing: "fore", cx: 17, cy: 56 },
      { wing: "hind", cx: 43, cy: 112 },
      { wing: "hind", cx: 52, cy: 123 },
    ];
    const limit = Math.max(2, Math.min(edgeCoords.length, Math.round(maturity * edgeCoords.length + 1)));
    for (let i = 0; i < limit; i += 1) {
      const coord = edgeCoords[i];
      const trait = traits[i % traits.length];
      marginalDots.push({
        id: `edge-${i}`,
        wing: coord.wing,
        cx: coord.cx,
        cy: coord.cy,
        r: round1(1.8 + maturity * 1.4),
        color: trait.color,
      });
    }
  }

  return {
    seed,
    totalSignals,
    maturity,
    stage,
    stageLabel,
    sources: {
      coldStart: coldStartSignals,
      interactions: interactionSignals,
      agenda: agendaSignals,
    },
    traits,
    wingWashes,
    voronoiCells,
    spots,
    marginalDots,
  };
}
