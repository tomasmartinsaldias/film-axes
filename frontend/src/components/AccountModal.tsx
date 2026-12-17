"use client";

import { CheckCircle2, Cloud, Loader2, LogOut, User, X } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiClientError, authLogin, authRegister } from "@/lib/api";
import type { AccountStatePayload, AuthResponse } from "@/lib/types";

interface AccountModalProps {
  open: boolean;
  username: string | null;
  syncStatus: "idle" | "saving" | "saved" | "error";
  localState: AccountStatePayload;
  onClose: () => void;
  onAuthSuccess: (resp: AuthResponse, mode: "login" | "register") => void;
  onLogout: () => void;
  onManualSync: () => void;
}

export function AccountModal({
  open,
  username,
  syncStatus,
  localState,
  onClose,
  onAuthSuccess,
  onLogout,
  onManualSync,
}: AccountModalProps) {
  const [tab, setTab] = useState<"login" | "register">("login");
  const [userInput, setUserInput] = useState("");
  const [passwordInput, setPasswordInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setErrorMsg(null);
    if (!username) {
      setTab("login");
    }
  }, [open, username]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const passwordChecks = [
    { key: "len", label: "Mínimo 6 caracteres", ok: passwordInput.length >= 6 },
    { key: "upper", label: "Una mayúscula", ok: /[A-Z]/.test(passwordInput) },
    { key: "lower", label: "Una minúscula", ok: /[a-z]/.test(passwordInput) },
    { key: "num", label: "Un número", ok: /\d/.test(passwordInput) },
  ];
  const passwordValidForRegister = passwordChecks.every((c) => c.ok);

  if (!open) return null;

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp =
        tab === "register"
          ? await authRegister(userInput.trim(), passwordInput, localState)
          : await authLogin(userInput.trim(), passwordInput);
      setPasswordInput("");
      onAuthSuccess(resp, tab);
      onClose();
    } catch (err) {
      setErrorMsg(
        err instanceof ApiClientError
          ? err.message
          : "No pudimos conectar con el servidor. Probá de nuevo.",
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: "rgba(0, 0, 0, 0.72)" }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="account-modal-title"
        className="w-full max-w-md border p-5 sm:p-6"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-lg)",
          color: "var(--color-text)",
        }}
      >
        <div
          className="flex items-start justify-between gap-3 border-b pb-4"
          style={{ borderColor: "var(--color-border)" }}
        >
          <div className="space-y-1">
            <h2
              id="account-modal-title"
              className="inline-flex items-center gap-2 text-xl font-semibold tracking-tight"
              style={{ fontFamily: "var(--font-display)" }}
            >
              <User className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
              {username ? `Cuenta · @${username}` : "Tu cuenta"}
            </h2>
            <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
              {username
                ? "Tu perfil, tus likes y Mi lista se sincronizan automáticamente."
                : "Podés seguir como invitado o crear una cuenta simple para no perder tu perfil."}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar cuenta"
            className="border p-2 transition-colors hover:opacity-80"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-sm)",
            }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {username ? (
          <div className="mt-5 space-y-4">
            <div
              className="flex items-center justify-between gap-3 border px-3.5 py-3 text-xs"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <span className="inline-flex items-center gap-2" style={{ color: "var(--color-text)" }}>
                {syncStatus === "saving" ? (
                  <Loader2 className="h-4 w-4 animate-spin" style={{ color: "var(--color-accent)" }} />
                ) : syncStatus === "saved" ? (
                  <CheckCircle2 className="h-4 w-4" style={{ color: "var(--color-accent)" }} />
                ) : (
                  <Cloud className="h-4 w-4" style={{ color: "var(--color-text-muted)" }} />
                )}
                {syncStatus === "saving"
                  ? "Guardando cambios en tu cuenta..."
                  : syncStatus === "error"
                    ? "No se pudo sincronizar ahora."
                    : "Perfil sincronizado"}
              </span>

              <button
                type="button"
                onClick={onManualSync}
                disabled={syncStatus === "saving"}
                className="border px-2.5 py-1 text-[11px] font-medium transition-opacity hover:opacity-90 disabled:opacity-50"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                Sincronizar ahora
              </button>
            </div>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  onLogout();
                  onClose();
                }}
                className="inline-flex items-center gap-1.5 border px-3.5 py-2 text-xs font-medium transition-colors hover:opacity-90"
                style={{
                  backgroundColor: "var(--color-surface-raised)",
                  borderColor: "var(--color-border)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <LogOut className="h-3.5 w-3.5" />
                Cerrar sesión
              </button>
            </div>
          </div>
        ) : (
          <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 space-y-4">
            <div
              role="tablist"
              aria-label="Modo de cuenta"
              className="grid grid-cols-2 gap-1 border p-1"
              style={{
                backgroundColor: "var(--color-background)",
                borderColor: "var(--color-border)",
                borderRadius: "var(--radius-md)",
              }}
            >
              <button
                type="button"
                role="tab"
                aria-selected={tab === "login"}
                onClick={() => {
                  setTab("login");
                  setErrorMsg(null);
                }}
                className="py-1.5 text-xs font-semibold transition-colors"
                style={{
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: tab === "login" ? "var(--color-accent)" : "transparent",
                  color: tab === "login" ? "var(--color-accent-contrast)" : "var(--color-text-muted)",
                }}
              >
                Iniciar sesión
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={tab === "register"}
                onClick={() => {
                  setTab("register");
                  setErrorMsg(null);
                }}
                className="py-1.5 text-xs font-semibold transition-colors"
                style={{
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: tab === "register" ? "var(--color-accent)" : "transparent",
                  color: tab === "register" ? "var(--color-accent-contrast)" : "var(--color-text-muted)",
                }}
              >
                Crear cuenta
              </button>
            </div>

            <div className="space-y-3">
              <label className="block space-y-1 text-xs">
                <span style={{ color: "var(--color-text-muted)" }}>Usuario</span>
                <input
                  type="text"
                  required
                  autoComplete="username"
                  value={userInput}
                  onChange={(e) => setUserInput(e.target.value)}
                  placeholder="Ej: ian o tu email"
                  className="w-full border px-3 py-2 text-sm outline-none"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                />
              </label>

              <label className="block space-y-1 text-xs">
                <span style={{ color: "var(--color-text-muted)" }}>Contraseña</span>
                <input
                  type="password"
                  required
                  autoComplete={tab === "register" ? "new-password" : "current-password"}
                  value={passwordInput}
                  onChange={(e) => setPasswordInput(e.target.value)}
                  placeholder={tab === "register" ? "Mín. 6 chars, mayús., minús. y número" : "Tu contraseña"}
                  className="w-full border px-3 py-2 text-sm outline-none"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                    color: "var(--color-text)",
                    borderRadius: "var(--radius-sm)",
                  }}
                />
              </label>

              {tab === "register" && (
                <ul
                  aria-label="Requisitos de contraseña"
                  className="grid grid-cols-2 gap-x-3 gap-y-1 border px-3 py-2 text-[11px]"
                  style={{
                    backgroundColor: "var(--color-background)",
                    borderColor: "var(--color-border)",
                    borderRadius: "var(--radius-sm)",
                  }}
                >
                  {passwordChecks.map((rule) => (
                    <li
                      key={rule.key}
                      className="inline-flex items-center gap-1.5"
                      style={{
                        color: rule.ok ? "var(--color-accent)" : "var(--color-text-muted)",
                      }}
                    >
                      <CheckCircle2 className="h-3 w-3 shrink-0" />
                      <span>{rule.label}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            {errorMsg && (
              <p
                role="alert"
                className="border px-3 py-2 text-xs"
                style={{
                  backgroundColor: "var(--color-background)",
                  borderColor: "var(--color-accent)",
                  color: "var(--color-text)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                {errorMsg}
              </p>
            )}

            <div className="flex items-center justify-between gap-3 pt-1">
              <button
                type="button"
                onClick={onClose}
                className="text-xs font-medium hover:underline"
                style={{ color: "var(--color-text-muted)" }}
              >
                Seguir como invitado
              </button>
              <button
                type="submit"
                disabled={busy || (tab === "register" && !passwordValidForRegister)}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold transition-opacity hover:opacity-90 disabled:opacity-50"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {tab === "register" ? "Crear y guardar" : "Entrar"}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
