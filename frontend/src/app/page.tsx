"use client";

import { AppSidebar } from "@/components/AppSidebar";
import { CopilotChatView } from "@/components/CopilotChatView";

export default function HomePage() {
  return (
    <div className="flex min-h-screen w-full flex-col md:flex-row">
      <AppSidebar />
      <CopilotChatView />
    </div>
  );
}
