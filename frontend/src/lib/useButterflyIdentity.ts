"use client";

import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import {
  computeButterflyIdentity,
  type ButterflyIdentity,
} from "@/lib/butterflyIdentity";
import {
  getCopilotStoreState,
  subscribeCopilotStore,
} from "@/lib/copilotStore";
import { loadFilmReviews, loadOnboardingResult } from "@/lib/storage";
import type { LoggedFilmEntry, OnboardingConsolidateResponse } from "@/lib/types";
import {
  getUserLibraryState,
  hydrateUserLibrary,
  subscribeUserLibrary,
} from "@/lib/userLibraryStore";

/**
 * React hook returning the user's live-evolving Lette butterfly identity,
 * synthesized from cold start onboarding, interaction memory, and user agenda/diary.
 */
export function useButterflyIdentity(): ButterflyIdentity {
  const library = useSyncExternalStore(
    subscribeUserLibrary,
    getUserLibraryState,
    getUserLibraryState,
  );
  const copilotState = useSyncExternalStore(
    subscribeCopilotStore,
    getCopilotStoreState,
    getCopilotStoreState,
  );

  const [onboarding, setOnboarding] =
    useState<OnboardingConsolidateResponse | null>(null);
  const [reviews, setReviews] = useState<Record<string, LoggedFilmEntry[]>>({});

  useEffect(() => {
    hydrateUserLibrary();
  }, []);

  useEffect(() => {
    setOnboarding(loadOnboardingResult());
    setReviews(loadFilmReviews());
  }, [copilotState.busy, copilotState.messages.length, library.saved.length, library.watched]);

  return useMemo(
    () =>
      computeButterflyIdentity({
        onboarding,
        library,
        memory: copilotState.memory,
        reviews,
      }),
    [onboarding, library, copilotState.memory, reviews],
  );
}
