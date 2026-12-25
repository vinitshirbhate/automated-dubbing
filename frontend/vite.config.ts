import { reactRouter } from "@react-router/dev/vite";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

const apiProxy = {
  "/api": {
    target: process.env.DUB_API_TARGET || "http://127.0.0.1:8000",
    changeOrigin: true,
    rewrite: (path: string) => path.replace(/^\/api(?=\/|$)/, ""),
  },
};

export default defineConfig({
  plugins: [tailwindcss(), reactRouter()],
  server: { proxy: apiProxy },
  preview: { proxy: apiProxy },
  resolve: {
    tsconfigPaths: true,
  },
});
