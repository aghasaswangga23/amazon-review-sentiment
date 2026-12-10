/**
 * Text preprocessing that mirrors ml/train.py and scikit-learn's TfidfVectorizer.
 * The parity test (tests/parity.test.ts) checks this against Python output.
 */

// Python's str.isspace() set (what `\s` matches in a Python str regex).
const WS = "\\t\\n\\v\\f\\r \\x1c-\\x1f\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
// Python's `\w` for str patterns: letters, numbers, underscore.
const W = "\\p{L}\\p{N}_";

const TAG_RE = /<[^>]+>/g;
const BR_RE = new RegExp(`(?<![${W}])br(?![${W}])`, "giu");
const WS_RUN_RE = new RegExp(`[${WS}]+`, "gu");
const TRIM_RE = new RegExp(`^[${WS}]+|[${WS}]+$`, "gu");
// sklearn token_pattern (?u)\b\w\w+\b == maximal runs of 2+ word characters
const TOKEN_RE = new RegExp(`[${W}]{2,}`, "gu");

const NAMED_ENTITIES: Record<string, string> = {
  amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " ",
  ndash: "–", mdash: "—", lsquo: "‘", rsquo: "’",
  ldquo: "“", rdquo: "”", hellip: "…", copy: "©",
  reg: "®", trade: "™", deg: "°", frac12: "½",
  eacute: "é", egrave: "è", agrave: "à", aacute: "á",
  ccedil: "ç", ntilde: "ñ", uuml: "ü", ouml: "ö",
  auml: "ä", iacute: "í", oacute: "ó", uacute: "ú",
};

/** Subset of Python's html.unescape covering numeric and common named entities. */
export function unescapeHtml(text: string): string {
  return text.replace(/&(#[0-9]+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*);/g, (match, body: string) => {
    if (body[0] === "#") {
      const code = body[1] === "x" || body[1] === "X" ? parseInt(body.slice(2), 16) : parseInt(body.slice(1), 10);
      if (!Number.isFinite(code) || code <= 0 || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) {
        return "�";
      }
      return String.fromCodePoint(code);
    }
    return NAMED_ENTITIES[body] ?? match;
  });
}

/** Same steps as clean_text() in ml/train.py. */
export function cleanText(raw: string): string {
  let text = unescapeHtml(String(raw));
  text = text.replace(TAG_RE, " ");
  text = text.replace(BR_RE, " ");
  return text.replace(WS_RUN_RE, " ").replace(TRIM_RE, "");
}

export type Token = { text: string; start: number; end: number };

/** Tokens with character offsets into `text` (case preserved, for highlighting). */
export function tokenizeWithOffsets(text: string): Token[] {
  const tokens: Token[] = [];
  for (const match of text.matchAll(TOKEN_RE)) {
    const start = match.index ?? 0;
    tokens.push({ text: match[0], start, end: start + match[0].length });
  }
  return tokens;
}

export function tokenize(text: string): string[] {
  return text.toLowerCase().match(TOKEN_RE) ?? [];
}
