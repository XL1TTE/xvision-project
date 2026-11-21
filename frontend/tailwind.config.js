/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: [
    "./index.html",
    "./src/**/*.{vue,js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        dark: {
          bg: '#090a0f',
          surface: '#12141c',
          elevated: '#1b1e2b',
          border: '#262a3d',
        },
        light: {
          bg: '#090a0f',
          surface: '#12141c',
          border: '#262a3d',
        },
        primary: '#3b82f6',
        accent: '#10b981',
        neon: '#00ffcc',
      },
      fontFamily: {
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
    },
  },
  plugins: [],
}
