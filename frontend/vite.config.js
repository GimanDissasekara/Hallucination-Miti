import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Saved runs are served by the backend from generated_meshes/ via /api/library
// (proxied below), not from the bundle. public/outputs/ is only still there for
// meshes the batch CLI mirrored in with --frontend-public.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    open: true,
    // Proxy API + SSE to the FastAPI backend (server/app.py on :8000).
    proxy: {
      '/api': {
        // 127.0.0.1, not localhost: uvicorn binds 0.0.0.0 (IPv4-only), but on
        // this machine "localhost" resolves to ::1 first, so the proxy would
        // connect-refuse and surface as an empty-body 500 to the frontend.
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        // keep SSE streams open
        configure: (proxy) => {
          proxy.on('proxyReq', (proxyReq) => proxyReq.setHeader('Connection', 'keep-alive'))
        },
      },
    },
  },
})
