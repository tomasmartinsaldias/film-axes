"use client";

import { useRouter } from "next/navigation";
import { AppHeader } from "@/components/AppHeader";
import { CopilotChatView } from "@/components/CopilotChatView";

export default function CopilotoPage() {
  const router = useRouter();

  const handleNavigate = (target: "landing" | "explore" | "descubrite" | "profile") => {
    if (target === "landing") router.push("/");
    else if (target === "explore") router.push("/explorar");
    else if (target === "descubrite") router.push("/descubrite");
    else router.push("/perfil");
  };

  return (
    <div className="min-h-screen w-full" style={{ backgroundColor: "var(--color-background)" }}>
      <AppHeader
        activeRoute="copilot"
        hasProfile={true}
        onNavigate={handleNavigate}
      />
      <CopilotChatView onBack={() => router.push("/explorar")} />
    </div>
  );
}
