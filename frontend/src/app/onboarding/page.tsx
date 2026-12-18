"use client";

import { OnboardingFlowView } from "@/components/OnboardingFlowView";

export default function OnboardingPage() {
  return (
    <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }}>
      <OnboardingFlowView />
    </div>
  );
}
