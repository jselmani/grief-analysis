/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
      },
      colors: {
        ink: {
          50: '#f8f8f8',
          100: '#f2f2f2',
          200: '#e5e5e5',
          300: '#cccccc',
          500: '#888888',
          700: '#555555',
          900: '#222222',
          950: '#111111',
        },
        signal: {
          safe: '#2d5a2d',
          warn: '#8b6914',
          danger: '#8b0000',
        },
      },
      maxWidth: {
        prose: '720px',
      },
    },
  },
  plugins: [],
};
