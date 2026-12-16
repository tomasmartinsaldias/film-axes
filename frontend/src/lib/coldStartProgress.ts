export const COLD_START_MIN_DUELS = 7;
export const COLD_START_UNCERTAINTY_FLOOR = 0.36;

export interface ColdStartMilestone {
  count: number;
  id: "initial" | "refined" | "fine";
  label: string;
  title: string;
  description: string;
  nextCount: number | null;
  nextLabel: string | null;
}

export const COLD_START_MILESTONES: readonly ColdStartMilestone[] = [
  {
    count: 7,
    id: "initial",
    label: "Perfil inicial",
    title: "Tu perfil inicial está listo",
    description:
      "Ya cubriste los 7 ejes de gusto. Podés ver tus recomendaciones ahora o seguir hasta 20 duelos para afinarlo más.",
    nextCount: 20,
    nextLabel: "Perfil afinado",
  },
  {
    count: 20,
    id: "refined",
    label: "Perfil afinado",
    title: "Alcanzaste un perfil afinado",
    description:
      "Con 20 duelos tu perfil ya está bien calibrado. Podés ver tus recomendaciones o seguir hasta 50 para un perfil fino.",
    nextCount: 50,
    nextLabel: "Perfil fino",
  },
  {
    count: 50,
    id: "fine",
    label: "Perfil fino",
    title: "Alcanzaste un perfil fino",
    description:
      "Con 50 duelos tu perfil tiene alta precisión. Podés ver tus recomendaciones o seguir hasta completar el banco.",
    nextCount: null,
    nextLabel: null,
  },
] as const;

export interface ColdStartStageInfo {
  id: "calibrating" | ColdStartMilestone["id"];
  label: string;
  nextMilestoneCount: number | null;
  nextMilestoneLabel: string | null;
}

/**
 * Normalizes raw posterior uncertainty into relative profile certainty (0..100%),
 * where 1.0 (uninformed prior) -> 0% and 0.36 (full 105-pair bank) -> 100%.
 */
export function computeRelativeCertaintyPct(
  uncertainty: number | null | undefined,
): number | null {
  if (typeof uncertainty !== "number" || !Number.isFinite(uncertainty)) {
    return null;
  }
  const span = 1 - COLD_START_UNCERTAINTY_FLOOR;
  if (span <= 0) return 100;
  const normalized = (1 - uncertainty) / span;
  return Math.round(Math.max(0, Math.min(1, normalized)) * 100);
}

export function getColdStartStage(answeredCount: number): ColdStartStageInfo {
  if (answeredCount >= 50) {
    return {
      id: "fine",
      label: "Perfil fino",
      nextMilestoneCount: null,
      nextMilestoneLabel: null,
    };
  }
  if (answeredCount >= 20) {
    return {
      id: "refined",
      label: "Perfil afinado",
      nextMilestoneCount: 50,
      nextMilestoneLabel: "Perfil fino",
    };
  }
  if (answeredCount >= COLD_START_MIN_DUELS) {
    return {
      id: "initial",
      label: "Perfil inicial",
      nextMilestoneCount: 20,
      nextMilestoneLabel: "Perfil afinado",
    };
  }
  return {
    id: "calibrating",
    label: "Calibrando",
    nextMilestoneCount: COLD_START_MIN_DUELS,
    nextMilestoneLabel: "Perfil inicial",
  };
}

export function getReachedMilestone(
  prevAnswered: number,
  nextAnswered: number,
  dismissed: readonly number[],
): ColdStartMilestone | null {
  if (nextAnswered <= prevAnswered) return null;
  let reached: ColdStartMilestone | null = null;
  for (const milestone of COLD_START_MILESTONES) {
    if (
      prevAnswered < milestone.count &&
      nextAnswered >= milestone.count &&
      !dismissed.includes(milestone.count)
    ) {
      reached = milestone;
    }
  }
  return reached;
}
