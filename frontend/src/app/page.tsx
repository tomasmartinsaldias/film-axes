"use client";

import { AppHeader } from "@/components/AppHeader";
import { CopilotChatView } from "@/components/CopilotChatView";

export default function HomePage() {
  return (
    <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }}>
      <AppHeader />
      <CopilotChatView />
    </div>
  );
}
