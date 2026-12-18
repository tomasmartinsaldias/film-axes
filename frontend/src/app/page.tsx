"use client";

import { LandingHeroView } from "@/components/LandingHeroView";

export default function HomePage() {
  return (
    <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }}>
      <LandingHeroView />
    </div>
  );
}
