/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Figtree Variable"', "ui-sans-serif", "system-ui", "sans-serif"],
        serif: ['"Literata Variable"', "Georgia", "serif"],
      },
      colors: {
        paper: "#F3F5F0",
        surface: "#FFFFFF",
        ink: "#1F2A24",
        sub: "#5B6B62",
        rule: "#D9DFD6",
        pos: { DEFAULT: "#2F8F5B", tint: "#E3F1E8", deep: "#1E6B42" },
        neg: { DEFAULT: "#D2452F", tint: "#F9E3DE", deep: "#A8301E" },
        neu: { DEFAULT: "#C99A1E", tint: "#F6EDCF", deep: "#8A6810" },
      },
    },
  },
  plugins: [],
};
