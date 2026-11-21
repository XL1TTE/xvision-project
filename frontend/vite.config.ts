import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { resolve } from 'path'

const port = Number(process.env.PORT) || 5173

const rawTarget =
  process.env.services__xvisor_server__http__0 ||
  process.env.services__server__http__0 ||
  process.env.BACKEND_URL ||
  'http://127.0.0.1:8000'

const backendTarget = rawTarget.startsWith('http') ? rawTarget : `http://${rawTarget}`
const wsTarget = backendTarget.replace(/^http/, 'ws')

export default defineConfig({
  plugins: [vue()],
  server: {
    host: '0.0.0.0',
    port,
    strictPort: false,
    proxy: {
      '/api': {
        target: backendTarget,
        changeOrigin: true,
      },
      '/ws': {
        target: wsTarget,
        ws: true,
      },
    },
  },
  build: {
    outDir: resolve(__dirname, '../src/xvision/web/static'),
    emptyOutDir: true,
  },
})
