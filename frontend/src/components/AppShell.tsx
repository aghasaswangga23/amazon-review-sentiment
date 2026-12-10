import { NavLink } from "react-router-dom";
import type { ReactNode } from "react";

const navItems = [
  { to: "/", label: "Try it" },
  { to: "/batch", label: "Batch" },
  { to: "/analysis", label: "How it performs" },
  { to: "/about", label: "About" },
];

export const REPO_URL = "https://github.com/aghasaswangga23/amazon-review-sentiment";

export function AppShell({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-screen flex-col bg-paper text-ink">
      {import.meta.env.VITE_PREVIEW_NOTE ? (
        <p className="bg-neu-tint px-5 py-2 text-center text-sm text-neu-deep">{import.meta.env.VITE_PREVIEW_NOTE}</p>
      ) : null}
      <header className="mx-auto flex w-full max-w-6xl flex-wrap items-center justify-between gap-x-8 gap-y-3 px-5 pb-2 pt-6 sm:px-8">
        <NavLink to="/" className="group flex items-baseline gap-2">
          <span className="font-serif text-2xl font-semibold tracking-tight text-ink">Tastebud</span>
          <span className="hidden text-sm text-sub sm:inline">reads food reviews for sentiment</span>
        </NavLink>
        <nav className="-mx-2 flex overflow-x-auto text-sm font-medium">
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                [
                  "whitespace-nowrap rounded-full px-3 py-1.5 transition",
                  isActive ? "bg-ink text-white" : "text-sub hover:text-ink",
                ].join(" ")
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-5 py-8 sm:px-8 sm:py-10">{children}</main>

      <footer className="mx-auto w-full max-w-6xl px-5 sm:px-8">
        <div className="flex flex-wrap justify-between gap-2 border-t border-rule py-6 text-sm text-sub">
        <p>Made by Muhammad Aghas Aswangga Nazira Kumala</p>
        <a href={REPO_URL} className="font-medium text-ink underline decoration-rule underline-offset-4 hover:decoration-ink">
          Source code on GitHub
        </a>
        </div>
      </footer>
    </div>
  );
}
