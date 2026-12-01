import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
const apiTarget = env.SALUD_API ?? "http://127.0.0.1:8000";

// Local only for now: the dev server listens on localhost and forwards /api to the FastAPI backend (port 8000).
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    // SALUD_API points the proxy at another local backend (e.g. one on the test database); default port 8000.
    proxy: { "/api": apiTarget },
  },
});
