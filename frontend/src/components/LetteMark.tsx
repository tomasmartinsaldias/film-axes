import { useId } from "react";

interface LetteMarkProps {
  className?: string;
  /** Texto accesible; sin él, la marca se oculta a lectores de pantalla. */
  title?: string;
}

/**
 * La oruga de Lette: tres gelatinas (ámbar, verde, celeste) que se superponen y
 * dejan las intersecciones blancas, con antenas y colita enrulada. Sin cara.
 */
export function LetteMark({ className, title }: LetteMarkProps) {
  const uid = useId().replace(/:/g, "");
  const c1 = `lm-c1-${uid}`;
  const c2 = `lm-c2-${uid}`;
  const c3 = `lm-c3-${uid}`;

  return (
    <svg
      viewBox="0 0 84 44"
      className={className}
      role={title ? "img" : undefined}
      aria-label={title}
      aria-hidden={title ? undefined : true}
      focusable="false"
    >
      <defs>
        <clipPath id={c1}>
          <circle cx="20" cy="26" r="13" />
        </clipPath>
        <clipPath id={c2}>
          <circle cx="38" cy="26" r="13" />
        </clipPath>
        <clipPath id={c3}>
          <circle cx="56" cy="26" r="13" />
        </clipPath>
      </defs>
      <circle cx="20" cy="26" r="13" fill="var(--gel-amber)" />
      <circle cx="38" cy="26" r="13" fill="var(--gel-green)" />
      <circle cx="56" cy="26" r="13" fill="var(--gel-sky)" />
      <circle cx="38" cy="26" r="13" fill="#fff" clipPath={`url(#${c1})`} />
      <circle cx="56" cy="26" r="13" fill="#fff" clipPath={`url(#${c2})`} />
      <g
        fill="none"
        stroke="var(--color-text)"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M14 14 C11 8 8 6 5 6" />
        <path d="M22 13 C23 7 26 4 29 3" />
        <path d="M69 31 C75 31 78 26 75 22 C72 18 67 21 69 24 C70 26 73 25 72 23" />
      </g>
    </svg>
  );
}
