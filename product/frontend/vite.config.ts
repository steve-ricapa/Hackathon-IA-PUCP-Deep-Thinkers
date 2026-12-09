import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  define: { CESIUM_BASE_URL: JSON.stringify('/cesium/') },
  server: { proxy: { '/api': 'http://localhost:8000' } },
})
