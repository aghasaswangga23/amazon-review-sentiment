import type { ReactNode } from "react";
import { markerStyle } from "../lib/format";

export type Mark = { start: number; end: number; score: number };

type Props = {
  value: string;
  onChange: (value: string) => void;
  marks: Mark[];
  placeholder?: string;
};

// Both layers must share these exact text metrics so the marks line up.
const TEXT = "font-serif text-[1.3rem] leading-[2.1rem] sm:text-[1.45rem] sm:leading-[2.35rem] px-6 py-5 sm:px-8 sm:py-7 whitespace-pre-wrap break-words";

/**
 * A textarea with a highlight layer behind it. The textarea keeps native
 * editing (caret, selection, IME, undo); the layer underneath paints a
 * marker stroke behind each word the model weighed.
 */
export function ReviewEditor({ value, onChange, marks, placeholder }: Props) {
  const max = Math.max(...marks.map((m) => Math.abs(m.score)), 1e-9);
  const parts: ReactNode[] = [];
  let cursor = 0;
  marks.forEach((m, i) => {
    if (m.start > cursor) parts.push(value.slice(cursor, m.start));
    const visible = Math.abs(m.score) / max >= 0.05;
    parts.push(
      visible ? (
        <mark key={i} className="marker text-transparent" style={markerStyle(m.score, max)}>
          {value.slice(m.start, m.end)}
        </mark>
      ) : (
        value.slice(m.start, m.end)
      ),
    );
    cursor = m.end;
  });
  parts.push(value.slice(cursor));

  return (
    <div className="grid">
      <div aria-hidden="true" className={`${TEXT} pointer-events-none select-none text-transparent [grid-area:1/1]`}>
        {parts}
        {/* keeps the height right when the text ends with a newline */}
        {"​"}
      </div>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        spellCheck={false}
        aria-label="Review text"
        className={`${TEXT} min-h-[15rem] resize-none overflow-hidden bg-transparent text-ink caret-ink outline-none placeholder:text-sub/60 [grid-area:1/1]`}
      />
    </div>
  );
}
