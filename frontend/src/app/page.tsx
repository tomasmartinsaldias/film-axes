import { ArrowRight, Compass, SlidersHorizontal, Upload } from "lucide-react";

export default function HomePage() {
  return (
    <div className="space-y-10">
      <section className="max-w-3xl space-y-5">
        <h1
          className="text-4xl leading-tight font-semibold tracking-tight sm:text-5xl"
          style={{ fontFamily: "var(--font-display)", letterSpacing: "-0.025em" }}
        >
          Elegí películas por tu sensibilidad, no por lo que está de moda.
        </h1>
        <p className="text-base leading-relaxed sm:text-lg" style={{ color: "var(--color-text-muted)" }}>
          En lugar de encerrarte en géneros planos o rankings de popularidad, ubicamos tu gusto en
          siete ejes estéticos y narrativos y te explicamos exactamente por qué aparece cada título.
        </p>

        <div className="flex flex-wrap gap-3 pt-2">
          <div
            className="inline-flex items-center gap-2 px-5 py-3 text-sm font-semibold"
            style={{
              backgroundColor: "var(--color-accent)",
              color: "var(--color-accent-contrast)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <Compass className="h-4 w-4" />
            Test rápido de 30 segundos
            <ArrowRight className="h-4 w-4" />
          </div>
          <div
            className="inline-flex items-center gap-2 border px-5 py-3 text-sm font-medium"
            style={{
              backgroundColor: "var(--color-surface)",
              borderColor: "var(--color-border)",
              color: "var(--color-text)",
              borderRadius: "var(--radius-md)",
            }}
          >
            <Upload className="h-4 w-4" />
            Importar exportación de Letterboxd
          </div>
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-3">
        <article
          className="space-y-2 border p-5"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            borderRadius: "var(--radius-lg)",
          }}
        >
          <SlidersHorizontal className="h-5 w-5" style={{ color: "var(--color-pole-positive)" }} />
          <h2 className="text-lg font-semibold" style={{ fontFamily: "var(--font-display)" }}>
            7 ejes interpretables
          </h2>
          <p className="text-sm leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
            Artificio, mito, tracción, opacidad, catarsis, tono lúdico y escala. Ningún polo es
            mejor que otro: miden tu forma de mirar cine.
          </p>
        </article>

        <article
          className="space-y-2 border p-5"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            borderRadius: "var(--radius-lg)",
          }}
        >
          <Compass className="h-5 w-5" style={{ color: "var(--color-pole-negative)" }} />
          <h2 className="text-lg font-semibold" style={{ fontFamily: "var(--font-display)" }}>
            Tres carriles de descubrimiento
          </h2>
          <p className="text-sm leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
            Zona óptima, fuera de tu radar para rescatar joyas ocultas y un paso afuera para abrir
            tu mapa sin perder afinidad.
          </p>
        </article>

        <article
          className="space-y-2 border p-5"
          style={{
            backgroundColor: "var(--color-surface)",
            borderColor: "var(--color-border)",
            borderRadius: "var(--radius-lg)",
          }}
        >
          <Upload className="h-5 w-5" style={{ color: "var(--color-accent)" }} />
          <h2 className="text-lg font-semibold" style={{ fontFamily: "var(--font-display)" }}>
            Privacidad sin login
          </h2>
          <p className="text-sm leading-relaxed" style={{ color: "var(--color-text-muted)" }}>
            Tu perfil vive en tu navegador. Si importás Letterboxd, el zip se procesa en memoria y
            se descarta en el acto.
          </p>
        </article>
      </section>
    </div>
  );
}
