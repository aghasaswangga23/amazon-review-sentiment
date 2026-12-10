import { describe, expect, it } from "vitest";
import { cleanText, tokenize } from "../src/model/preprocess";

describe("cleanText", () => {
  it("decodes entities, strips tags and stray br tokens", () => {
    expect(cleanText("Tasty&quot;!<br /><br />Would buy br again &amp; again")).toBe(
      'Tasty"! Would buy again & again',
    );
  });

  it("keeps words that merely contain br", () => {
    expect(cleanText("brown bread brbr")).toBe("brown bread brbr");
  });

  it("collapses whitespace including non-breaking spaces", () => {
    expect(cleanText("  a  b \n\t c  ")).toBe("a b c");
  });
});

describe("tokenize", () => {
  it("matches sklearn's (?u)\\b\\w\\w+\\b on lowercase text", () => {
    expect(tokenize("Don't BUY 2x a 3.5oz snake_case Café")).toEqual([
      "don",
      "buy",
      "2x",
      "5oz",
      "snake_case",
      "café",
    ]);
  });
});
