<script setup lang="ts">
import { ref } from 'vue'
import { exportReidStandalone, artifactDownloadUrl } from '../services/api'
import { Download, Loader2 } from 'lucide-vue-next'

const isExporting = ref(false)
const result = ref<{ name: string; size: number } | null>(null)
const errorMsg = ref<string | null>(null)

async function run() {
  isExporting.value = true
  errorMsg.value = null
  try {
    const res: any = await exportReidStandalone()
    result.value = res.reid
  } catch (err: any) {
    errorMsg.value = err.message || 'ReID export failed'
  } finally {
    isExporting.value = false
  }
}
</script>

<template>
  <div class="space-y-3">
    <button
      @click="run"
      :disabled="isExporting"
      class="w-full py-2.5 rounded-xl text-xs font-bold transition flex items-center justify-center gap-2 cursor-pointer
        bg-blue-600 hover:bg-blue-500 text-white shadow-md shadow-blue-600/20 disabled:opacity-40"
    >
      <Loader2 v-if="isExporting" class="w-4 h-4 animate-spin" />
      <Download v-else class="w-4 h-4" />
      {{ isExporting ? 'Exporting ReID Encoder...' : 'Export person_reid.onnx' }}
    </button>
    <div
      v-if="errorMsg"
      class="p-3 bg-rose-50 border border-rose-200 text-rose-700 dark:bg-rose-950/60 dark:border-rose-800 dark:text-rose-300 rounded-xl text-xs"
    >
      {{ errorMsg }}
    </div>
    <div
      v-if="result"
      class="border p-3.5 rounded-xl flex items-center justify-between bg-slate-50 border-slate-200 dark:bg-slate-950 dark:border-slate-800"
    >
      <div>
        <p class="text-xs font-bold text-slate-900 dark:text-slate-200">{{ result.name }}</p>
        <p class="text-[11px] text-slate-500">{{ (result.size / (1024 * 1024)).toFixed(1) }} MB · 576D embeddings</p>
      </div>
      <a
        :href="artifactDownloadUrl('global', result.name)"
        class="px-3 py-1.5 border rounded-lg text-xs font-semibold text-blue-600 dark:text-blue-400 transition flex items-center gap-1.5
          bg-white hover:bg-slate-50 border-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 dark:border-slate-700"
      >
        <Download class="w-3.5 h-3.5" /> Download
      </a>
    </div>
  </div>
</template>
