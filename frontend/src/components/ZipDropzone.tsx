"use client";

import { AlertCircle, ArrowLeft, Compass, FileArchive, Lock, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { ApiClientError, importLetterboxd } from "@/lib/api";
import type { ImportLetterboxdResponse } from "@/lib/types";

const MAX_ZIP_BYTES = 20 * 1024 * 1024;

interface ZipDropzoneProps {
  onSuccess: (response: ImportLetterboxdResponse) => void;
  onStartColdStart: () => void;
  onBack: () => void;
}

export function ZipDropzone({ onSuccess, onStartColdStart, onBack }: ZipDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [selectedName, setSelectedName] = useState<string | null>(null);
  const [errorInfo, setErrorInfo] = useState<{ code: string; message: string } | null>(null);

  const processFile = async (file: File | null) => {
    if (!file || busy) return;
    setErrorInfo(null);

    if (!file.name.toLowerCase().endsWith(".zip")) {
      setErrorInfo({
        code: "invalid_extension",
        message: "Necesitamos el archivo .zip completo tal como lo descarga Letterboxd (no un CSV suelto).",
      });
      return;
    }

    if (file.size > MAX_ZIP_BYTES) {
      setErrorInfo({
        code: "file_too_large",
        message: "El archivo supera el límite de 20 MB.",
      });
      return;
    }

    setSelectedName(file.name);
    setBusy(true);
    try {
      const response = await importLetterboxd(file);
      onSuccess(response);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setErrorInfo({ code: err.code, message: err.message });
      } else {
        setErrorInfo({
          code: "network_error",
          message: "No pudimos procesar el archivo. Verificá que el backend esté corriendo.",
        });
      }
    } finally {
      setBusy(false);
      if (inputRef.current) {
        inputRef.current.value = "";
      }
    }
  };

  return (
    <section className="mx-auto max-w-3xl space-y-6" aria-busy={busy}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-1">
          <h1
            className="text-2xl font-semibold tracking-tight sm:text-3xl"
            style={{ fontFamily: "var(--font-display)" }}
          >
            Importá tu historial de Letterboxd
          </h1>
          <p className="text-sm" style={{ color: "var(--color-text-muted)" }}>
            Calculamos tus desvíos respecto al consenso, tus reseñas y ordenamos tu watchlist.
          </p>
        </div>
        <button
          type="button"
          onClick={onBack}
          disabled={busy}
          className="inline-flex items-center gap-1.5 border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            color: "var(--color-text)",
            borderRadius: "var(--radius-md)",
          }}
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Volver
        </button>
      </div>

      <div
        className="space-y-5 border p-5 sm:p-6"
        style={{
          backgroundColor: "var(--color-surface)",
          borderColor: "var(--color-border)",
          borderRadius: "var(--radius-lg)",
        }}
      >
        <ol className="grid gap-3 text-sm sm:grid-cols-3">
          <li
            className="space-y-1 border p-3"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <p className="font-semibold" style={{ color: "var(--color-text)" }}>
              1. Entrá a tus datos
            </p>
            <p className="text-xs leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
              Abrí{" "}
              <span className="tabular-nums" style={{ color: "var(--color-text)" }}>
                letterboxd.com/settings/data/
              </span>{" "}
              desde tu cuenta.
            </p>
          </li>
          <li
            className="space-y-1 border p-3"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <p className="font-semibold" style={{ color: "var(--color-text)" }}>
              2. Exportá el archivo
            </p>
            <p className="text-xs leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
              Tocá <strong>Export your data</strong> y guardá el archivo{" "}
              <code className="tabular-nums">.zip</code>.
            </p>
          </li>
          <li
            className="space-y-1 border p-3"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <p className="font-semibold" style={{ color: "var(--color-text)" }}>
              3. Subilo acá
            </p>
            <p className="text-xs leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
              Usamos ratings, diario, reseñas, corazones y watchlist sin guardar nada en servidor.
            </p>
          </li>
        </ol>

        <div
          onDragOver={(event) => {
            event.preventDefault();
            if (!busy) setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            const file = event.dataTransfer.files?.[0] ?? null;
            void processFile(file);
          }}
          className="flex flex-col items-center justify-center gap-3 border border-dashed px-6 py-10 text-center transition-colors"
          style={{
            backgroundColor: dragging ? "var(--color-surface-raised)" : "var(--color-background)",
            borderColor: dragging ? "var(--color-accent)" : "var(--color-border)",
            borderRadius: "var(--radius-md)",
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".zip,application/zip"
            aria-label="Seleccionar archivo zip de Letterboxd"
            className="sr-only"
            onChange={(event) => void processFile(event.target.files?.[0] ?? null)}
          />

          <div
            className="flex h-12 w-12 items-center justify-center border"
            style={{
              backgroundColor: "var(--color-surface)",
              borderColor: "var(--color-border)",
              borderRadius: "var(--radius-md)",
              color: "var(--color-accent)",
            }}
          >
            {busy ? <FileArchive className="h-6 w-6 animate-pulse" /> : <Upload className="h-6 w-6" />}
          </div>

          {busy ? (
            <div className="space-y-1">
              <p className="text-sm font-semibold" style={{ color: "var(--color-text)" }}>
                Procesando {selectedName ?? "exportación"} en memoria...
              </p>
              <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                Cruzamos tus notas y reseñas contra los 7 ejes (suele tardar entre 1,5 y 3 segundos).
              </p>
            </div>
          ) : (
            <div className="space-y-2">
              <p className="text-sm font-medium" style={{ color: "var(--color-text)" }}>
                Arrastrá tu archivo <span className="tabular-nums">.zip</span> de Letterboxd acá
              </p>
              <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                Máximo 20 MB · Se necesitan al menos 10 películas reconocidas con variación en tus notas o corazones.
              </p>
              <div className="pt-2">
                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  className="inline-flex items-center gap-2 px-4 py-2 text-sm font-semibold transition-opacity hover:opacity-90"
                  style={{
                    backgroundColor: "var(--color-accent)",
                    color: "var(--color-accent-contrast)",
                    borderRadius: "var(--radius-md)",
                  }}
                >
                  <Upload className="h-4 w-4" />
                  Elegir archivo .zip
                </button>
              </div>
            </div>
          )}
        </div>

        <p className="flex items-center gap-2 text-xs" style={{ color: "var(--color-text-muted)" }}>
          <Lock className="h-3.5 w-3.5 shrink-0" style={{ color: "var(--color-accent)" }} />
          Privacidad por diseño: el archivo se lee en RAM, se descarta al instante y solo queda tu vector anónimo en este navegador.
        </p>

        {errorInfo && (
          <div
            role="alert"
            className="space-y-3 border p-4 text-sm"
            style={{
              backgroundColor: "var(--color-surface-raised)",
              borderColor: "var(--color-accent)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <div className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" style={{ color: "var(--color-accent)" }} />
              <div className="space-y-1">
                <p className="font-medium" style={{ color: "var(--color-text)" }}>
                  {errorInfo.message}
                </p>
                {errorInfo.code === "not_enough_signal" && (
                  <p className="text-xs" style={{ color: "var(--color-text-muted)" }}>
                    Podés armar tu perfil igual en ~30 segundos respondiendo los duelos binarios.
                  </p>
                )}
              </div>
            </div>

            {errorInfo.code === "not_enough_signal" && (
              <button
                type="button"
                onClick={onStartColdStart}
                className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold transition-opacity hover:opacity-90"
                style={{
                  backgroundColor: "var(--color-accent)",
                  color: "var(--color-accent-contrast)",
                  borderRadius: "var(--radius-md)",
                }}
              >
                <Compass className="h-3.5 w-3.5" />
                Ir al test rápido de duelos
              </button>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
