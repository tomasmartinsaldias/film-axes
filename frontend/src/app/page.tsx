"use client";

import { useEffect, useState } from "react";
import { AppHeader } from "@/components/AppHeader";
import { ExploreHomeView } from "@/components/ExploreHomeView";
import { LandingHeroView } from "@/components/LandingHeroView";
import { loadOnboardingResult } from "@/lib/storage";

export default function HomePage() {
  const [hasProfile, setHasProfile] = useState<boolean | null>(null);

  useEffect(() => {
    setHasProfile(Boolean(loadOnboardingResult()));
  }, []);

  if (hasProfile === null) {
    return (
      <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }} />
    );
  }

  if (hasProfile) {
    return (
      <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }}>
        <AppHeader />
        <ExploreHomeView />
      </div>
    );
  }

  return (
    <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }}>
      <LandingHeroView />
    </div>
  );
}
