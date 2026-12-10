/**
 * Checks that the TypeScript classifier reproduces scikit-learn exactly.
 * parity_cases.json is written by ml/train.py: raw review texts plus the
 * probabilities scikit-learn gave them.
 */
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { SentimentClassifier, type ExportedModel } from "../src/model/classifier";

const root = resolve(__dirname, "..");
const modelPath = resolve(root, "public/model/model.json");
const fixturePath = resolve(root, "tests/parity_cases.json");
const trained = existsSync(modelPath) && existsSync(fixturePath);

type Fixtures = { model_name: string; cases: { text: string; proba: number[]; label: number }[] };
const model = trained ? (JSON.parse(readFileSync(modelPath, "utf8")) as ExportedModel) : null;
const fixtures: Fixtures = trained ? JSON.parse(readFileSync(fixturePath, "utf8")) : { model_name: "", cases: [] };
const clf = model ? new SentimentClassifier(model) : (null as unknown as SentimentClassifier);

// Before the first `python ml/train.py` run there is no model to compare.
describe.skipIf(!trained)("browser model matches scikit-learn", () => {
  it("uses the same model the fixtures were generated with", () => {
    expect(clf.name).toBe(fixtures.model_name);
  });

  it.each(fixtures.cases.map((c, i) => [i, c] as const))("case %i", (_i, c) => {
    const pred = clf.predict(c.text);
    expect(pred.label).toBe(c.label);
    pred.probabilities.forEach((p, k) => expect(p.probability).toBeCloseTo(c.proba[k], 5));
  });
});

describe.skipIf(!trained)("explanations", () => {
  it("token scores add up to the class score minus the intercept", () => {
    for (const { text } of fixtures.cases.slice(0, 50)) {
      const pred = clf.predict(text);
      const exp = clf.explain(text, pred.label);
      const tokenSum = exp.tokens.reduce((s, t) => s + t.score, 0);
      const x = clf.vectorize(pred.cleanText);
      let expected = 0;
      for (const [j, v] of x) expected += v * model!.coef[pred.label][j];
      expect(tokenSum).toBeCloseTo(expected, 8);
    }
  });

  it("token offsets point at the right text", () => {
    const exp = clf.explain("It was <b>Great</b>!! Really GREAT coffee.");
    for (const t of exp.tokens) expect(exp.cleanText.slice(t.start, t.end)).toBe(t.text);
  });
});
