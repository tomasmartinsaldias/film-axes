"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState, useSyncExternalStore } from "react";
import { deleteProfile, getCopilotStoreState, subscribeCopilotStore } from "@/lib/copilotStore";
import { loadOnboardingResult, loadViewerProfile } from "@/lib/storage";

const BUTTON = "min-h-11 cursor-pointer rounded-full border px-4 text-xs font-semibold disabled:cursor-wait disabled:opacity-60";
const border = { borderColor: "var(--color-border)" };

export function DeleteProfile() {
  const router = useRouter();
  const { busy } = useSyncExternalStore(subscribeCopilotStore, getCopilotStoreState, getCopilotStoreState);
  const [hasProfile, setHasProfile] = useState(false);
  const [confirming, setConfirming] = useState(false);

  useEffect(() => {
    setHasProfile(loadViewerProfile() !== null || loadOnboardingResult() !== null);
  }, [busy]);

  if (!hasProfile) return null;

  if (!confirming) {
    return (
      <button type="button" className={BUTTON} style={border} disabled={busy} onClick={() => setConfirming(true)}>
        Borrar mi perfil
      </button>
    );
  }

  return (
    <div role="group" aria-label="Confirmar borrado del perfil" className="w-full rounded-[var(--radius-md)] border p-4" style={border}>
      <p className="text-sm">
        Se borran tus gustos calibrados o importados, tu retrato, tus carriles y el chat. Tus películas guardadas y marcadas quedan. ¿Borrás el perfil?
      </p>
      <div className="mt-3 flex flex-wrap gap-2">
        <button
          type="button"
          className={BUTTON}
          style={{ backgroundColor: "var(--color-accent)", color: "var(--color-accent-contrast)", borderColor: "var(--color-accent)" }}
          disabled={busy}
          onClick={() => {
            if (deleteProfile()) router.push("/onboarding");
          }}
        >
          Sí, borrar
        </button>
        <button type="button" className={BUTTON} style={border} onClick={() => setConfirming(false)}>
          Cancelar
        </button>
      </div>
    </div>
  );
}
