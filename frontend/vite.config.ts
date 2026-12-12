import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:5001',
      '/media': 'http://localhost:5001',
      '/thumbnails': 'http://localhost:5001',
      '/health': 'http://localhost:5001',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
