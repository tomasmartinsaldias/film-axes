import type { Metadata } from "next";
import "@fontsource-variable/archivo/wdth.css";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "Lette — copiloto de cine",
  description:
    "Un copiloto de cine que entiende de qué trata cada película a partir de datos y te cuenta por qué te la propone.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="es">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
