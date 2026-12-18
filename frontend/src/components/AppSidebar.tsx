"use client";

import { MessageCircle } from "lucide-react";
import Link from "next/link";
import { LetteMark } from "./LetteMark";

/**
 * Barra lateral de Lette. En pantallas angostas pasa a ser una barra superior
 * con solo la marca. Las pantallas de Letterboxd y retrato se suman acá cuando existan.
 */
export function AppSidebar() {
  return (
    <aside
      className="flex h-14 shrink-0 items-center border-b px-5 md:sticky md:top-0 md:h-screen md:w-60 md:flex-col md:items-stretch md:border-r md:border-b-0 md:px-6 md:py-8"
      style={{ borderColor: "var(--color-border)", backgroundColor: "var(--color-surface)" }}
    >
      <div className="flex items-center gap-3">
        <LetteMark className="h-8 w-auto md:h-9" />
        <span
          className="text-2xl leading-none font-extrabold uppercase"
          style={{
            fontFamily: "var(--font-display)",
            fontStretch: "62%",
            letterSpacing: "0.02em",
          }}
        >
          Lette
        </span>
      </div>

      <nav aria-label="Secciones" className="mt-10 hidden md:block">
        <Link
          href="/"
          aria-current="page"
          className="flex items-center gap-3 border-b-2 py-2 text-sm font-bold tracking-wide uppercase"
          style={{ borderColor: "var(--color-border-strong)", fontStretch: "75%" }}
        >
          <MessageCircle className="h-4 w-4" aria-hidden="true" />
          Copiloto
        </Link>
      </nav>
    </aside>
  );
}
