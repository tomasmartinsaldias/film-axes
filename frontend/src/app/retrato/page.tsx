"use client";

import { AppHeader } from "@/components/AppHeader";
import { RetratoView } from "@/components/RetratoView";

export default function RetratoPage() {
  return (
    <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }}>
      <AppHeader />
      <RetratoView />
    </div>
  );
}
