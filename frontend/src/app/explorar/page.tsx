"use client";

import { AppHeader } from "@/components/AppHeader";
import { ExploreHomeView } from "@/components/ExploreHomeView";

export default function ExplorarPage() {
  return (
    <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }}>
      <AppHeader />
      <ExploreHomeView />
    </div>
  );
}
