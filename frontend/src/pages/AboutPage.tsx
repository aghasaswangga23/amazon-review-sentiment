import type { ReactNode } from "react";
import { REPO_URL } from "../components/AppShell";

const pipeline = [
  ["Clean", "Decode HTML entities, strip the <br /> tags scattered through the text, tidy whitespace."],
  ["Deduplicate", "The same review is often listed under several product variants. Keep one copy, so no review ends up in both training and test data."],
  ["Label", "Turn stars into sentiment: 1–2 Negative, 3 Neutral, 4–5 Positive."],
  ["Vectorise", "TF-IDF over single words and two-word phrases, 20,000 terms, keeping negations like not and never."],
  ["Compare", "Three baselines and three candidates, ranked on a validation split by macro F1."],
  ["Ship", "Export the winner's weights to JSON; the browser rebuilds the same maths in TypeScript, checked by tests."],
];

export function AboutPage() {
  return (
    <div>
      <div className="max-w-3xl">
        <h1 className="h-page">Why this exists, and what it can’t do.</h1>
        <p className="mt-5 font-serif text-xl leading-9 text-ink">
          A food shop gets more reviews than anyone can read. The stars say how a customer felt, roughly; the words say
          why. Keyword rules like “contains <em>bad</em>” fall over on “not bad at all”. Tastebud reads the words
          instead, sorts reviews into Negative, Neutral or Positive, and shows which words tipped each decision.
        </p>
      </div>

      <div className="mt-12">
        <Block title="Why language processing fits">
          <p>
            The signal is in free text, there is far too much of it to read by hand, and labelled examples already exist
            because every review comes with a star rating. A model can learn how wording maps to sentiment from those
            ratings, then apply it to text with no stars at all, such as support messages or social posts.
          </p>
        </Block>

        <Block title="How it was built">
          <ol className="space-y-5">
            {pipeline.map(([title, body], i) => (
              <li key={title} className="grid grid-cols-[2rem_minmax(0,1fr)] gap-3">
                <span className="font-serif text-lg font-semibold text-sub">{i + 1}</span>
                <div>
                  <p className="font-semibold text-ink">{title}</p>
                  <p className="mt-0.5 text-sub">{body}</p>
                </div>
              </li>
            ))}
          </ol>
        </Block>

        <Block title="The data">
          <p>
            Amazon Fine Food Reviews: about 568,000 reviews written between 1999 and 2012, collected by Julian McAuley
            and Jure Leskovec at Stanford and shared on Kaggle for research and teaching. Only the review text and the
            star score are used. User IDs and names are never read.
          </p>
          <ul className="mt-4 list-disc space-y-1.5 pl-5 text-sub">
            <li>Very lopsided: most reviews are five stars, and three-star reviews are scarce.</li>
            <li>Stars are a noisy label. People write warm words and give three stars, or complain and give four.</li>
            <li>English only, food only, and over a decade old, so newer slang and products are unfamiliar.</li>
          </ul>
        </Block>

        <Block title="Trade-offs I chose">
          <dl className="space-y-5">
            <Choice term="A small linear model instead of a transformer">
              A fine-tuned transformer would probably read Neutral reviews better. This model is about the size of a
              photo, answers in under a millisecond, works offline, costs nothing to host, and every prediction can be
              explained exactly from its weights.
            </Choice>
            <Choice term="Macro F1 instead of accuracy">
              Answering “Positive” every time is about 78% accurate and completely useless. Macro F1 gives the three
              classes equal say.
            </Choice>
            <Choice term="Balanced class weights">
              The model finds more Neutral and Negative reviews, at the cost of a little precision on Positive ones.
            </Choice>
            <Choice term="Word pairs, not sentences">
              It sees words and two-word phrases, so it misses sarcasm, word order and long-range turns like “I wanted
              to love this, but…”.
            </Choice>
          </dl>
        </Block>

        <Block title="Privacy">
          <p>
            The model downloads once and then runs on your device. Reviews you type and CSV files you open are never sent
            to a server.
          </p>
        </Block>

        <Block title="Who made it">
          <p>
            Built by Muhammad Aghas Aswangga Nazira Kumala, Computer Science (Intelligent Systems) at BINUS University.
            It began as a team project for an NLP course; this version is my own rebuild and extension, with a new
            training pipeline, baselines, in-browser inference, explanations, batch scoring and tests.{" "}
            <a href={REPO_URL} className="font-medium text-ink underline decoration-rule underline-offset-4 hover:decoration-ink">
              Read the code
            </a>
            .
          </p>
        </Block>
      </div>
    </div>
  );
}

function Block({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="grid gap-4 border-t border-rule py-10 md:grid-cols-[15rem_minmax(0,1fr)] md:gap-10">
      <h2 className="h-section">{title}</h2>
      <div className="max-w-[68ch] text-[0.95rem] leading-7 text-ink">{children}</div>
    </section>
  );
}

function Choice({ term, children }: { term: string; children: ReactNode }) {
  return (
    <div>
      <dt className="font-semibold text-ink">{term}</dt>
      <dd className="mt-0.5 text-sub">{children}</dd>
    </div>
  );
}
