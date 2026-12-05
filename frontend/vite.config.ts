import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development, /api is proxied to the FastAPI server so cookies stay same-origin.
export default defineConfig({
  plugins: [react()],
  build: {
    // Keep the charting library in its own file so the login page and the shell
    // do not download it, and so it caches separately from app code.
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return undefined;
          if (/[\/](recharts|d3-|victory-vendor|decimal\.js-light|internmap|react-smooth|recharts-scale)/.test(id)) return "charts";
          if (/[\/](react|react-dom|react-router|scheduler)[\/]/.test(id)) return "react";
          return undefined;
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.API_PROXY ?? "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
