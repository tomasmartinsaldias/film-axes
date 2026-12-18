import type { Metadata } from "next";
import "@fontsource-variable/fraunces";
import "@fontsource-variable/plus-jakarta-sans";
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/500.css";
import "@fontsource/ibm-plex-sans/600.css";
import "@fontsource/ibm-plex-sans/700.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "@fontsource/ibm-plex-mono/600.css";
import "@fontsource/courier-prime/400.css";
import "@fontsource/courier-prime/700.css";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "Lette — Copiloto de cine basado en datos",
  description:
    "Encontrá películas por lo que cuentan a partir de datos verificables del catálogo.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html
      lang="es"
      data-theme="lette"
      data-color-scheme="light"
      suppressHydrationWarning
    >
      <body className="min-h-screen antialiased">
        <div className="flex min-h-screen flex-col">
          <main className="w-full flex-1">{children}</main>
        </div>
      </body>
    </html>
  );
}
