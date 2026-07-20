import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev: Vite serves the app privately on 127.0.0.1:5173 and proxies API + OpenAPI
// to the FastAPI backend on 127.0.0.1:8090.
// Build: outputs to ../dashboard/web, which FastAPI serves at / (with SPA fallback).
// Legacy vanilla SPA stays at /legacy. PRIVATE only — no tunnel.
export default defineConfig({
  base: "/",
  plugins: [react(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8090", changeOrigin: true },
      "/openapi.json": { target: "http://127.0.0.1:8090", changeOrigin: true },
    },
  },
  build: { outDir: "../dashboard/web", emptyOutDir: true },
});
