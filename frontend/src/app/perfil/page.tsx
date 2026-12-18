"use client";

import { AppHeader } from "@/components/AppHeader";
import { ProfileView } from "@/components/ProfileView";

export default function PerfilPage() {
  return (
    <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }}>
      <AppHeader />
      <ProfileView />
    </div>
  );
}
