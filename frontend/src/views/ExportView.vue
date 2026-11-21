<script setup lang="ts">
import { ref } from 'vue'
import type { SessionMetadata, ExportResult } from '../types'
import { runExport, artifactDownloadUrl } from '../services/api'
import { Download, FileBox, Loader2 } from 'lucide-vue-next'
import StandaloneReidCard from '../components/StandaloneReidCard.vue'

const props = defineProps<{
  activeSession: SessionMetadata | null
}>()

const isExporting = ref(false)
const exportResult = ref<ExportResult | null>(null)
const errorMsg = ref<string | null>(null)

async function handleExport() {
  if (!props.activeSession) return
  isExporting.value = true
  exportResult.value = null
  errorMsg.value = null

  try {
    exportResult.value = await runExport({
      session_id: props.activeSession.session_id,
      include_reid: false,
    })
  } catch (err: any) {
    errorMsg.value = err.message || 'Export failed'
  } finally {
    isExporting.value = false
  }
}

function fmtSize(bytes: number | undefined): string {
  if (!bytes) return '-'
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB'
}
</script>

<template>
  <div class="space-y-6">
    <div>
      <h2 class="text-xl font-bold text-slate-900 dark:text-white">Model Export to ONNX</h2>
      <p class="text-xs text-slate-500 dark:text-slate-400">
        Export the trained detector for external applications. Exports live at the server boundary —
        download over HTTP.
      </p>
    </div>

    <div
      class="border rounded-2xl p-6 shadow-sm max-w-2xl space-y-6 transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border"
    >
      <div class="border-b pb-4 border-light-border dark:border-dark-border">
        <h3 class="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">Active Session to Export:</h3>
        <p v-if="activeSession" class="text-xs font-mono font-bold text-blue-600 dark:text-blue-400 mt-1">
          {{ activeSession.session_id }} ({{ activeSession.name }} · {{ activeSession.architecture }})
        </p>
        <p v-else class="text-xs text-rose-500 dark:text-rose-400 mt-1 italic">
          Please select an active session first in Sessions tab.
        </p>
      </div>

      <div v-if="errorMsg" class="p-3 bg-rose-50 border border-rose-200 text-rose-700 dark:bg-rose-950/60 dark:border-rose-800 dark:text-rose-300 rounded-xl text-xs">
        {{ errorMsg }}
      </div>

      <button
        @click="handleExport"
        :disabled="isExporting || !activeSession"
        :class="isExporting || !activeSession
          ? 'opacity-40 cursor-not-allowed bg-slate-300 dark:bg-slate-800 text-slate-500'
          : 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-md shadow-emerald-600/20 cursor-pointer'"
        class="w-full py-2.5 rounded-xl text-xs font-bold transition flex items-center justify-center gap-2"
      >
        <Loader2 v-if="isExporting" class="w-4 h-4 animate-spin" />
        <FileBox v-else class="w-4 h-4" />
        {{ isExporting ? 'Exporting Neural Networks...' : 'Export Detector ONNX' }}
      </button>

      <!-- Results Card -->
      <div v-if="exportResult" class="pt-4 border-t space-y-3 border-light-border dark:border-dark-border">
        <h4 class="text-xs font-bold text-emerald-600 dark:text-emerald-400 uppercase tracking-wider">Export Successful!</h4>

        <div
          v-if="exportResult.detector"
          class="border p-3.5 rounded-xl flex items-center justify-between
          bg-slate-50 border-slate-200 dark:bg-slate-950 dark:border-slate-800"
        >
          <div>
            <p class="text-xs font-bold text-slate-900 dark:text-slate-200">{{ exportResult.detector.name }}</p>
            <p class="text-[11px] text-slate-500">{{ fmtSize(exportResult.detector.size) }} · YOLO detector, NMS-baked</p>
          </div>
          <a
            v-if="activeSession"
            :href="artifactDownloadUrl(activeSession.session_id, exportResult.detector.name)"
            class="px-3 py-1.5 border rounded-lg text-xs font-semibold text-blue-600 dark:text-blue-400 transition flex items-center gap-1.5
              bg-white hover:bg-slate-50 border-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 dark:border-slate-700"
          >
            <Download class="w-3.5 h-3.5" /> Download
          </a>
        </div>

        <div
          v-if="exportResult.reid"
          class="border p-3.5 rounded-xl flex items-center justify-between
          bg-slate-50 border-slate-200 dark:bg-slate-950 dark:border-slate-800"
        >
          <div>
            <p class="text-xs font-bold text-slate-900 dark:text-slate-200">{{ exportResult.reid.name }}</p>
            <p class="text-[11px] text-slate-500">{{ fmtSize(exportResult.reid.size) }} · MobileNetV3 576D Embedder</p>
          </div>
          <a
            v-if="activeSession"
            :href="artifactDownloadUrl(activeSession.session_id, exportResult.reid.name)"
            class="px-3 py-1.5 border rounded-lg text-xs font-semibold text-blue-600 dark:text-blue-400 transition flex items-center gap-1.5
              bg-white hover:bg-slate-50 border-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 dark:border-slate-700"
          >
            <Download class="w-3.5 h-3.5" /> Download
          </a>
        </div>
      </div>
    </div>

    <!-- Standalone ReID export (not session-bound) -->
    <div
      class="border rounded-2xl p-6 shadow-sm max-w-2xl space-y-4 transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border"
    >
      <div>
        <h3 class="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">Default ReID Encoder</h3>
        <p class="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Export a fresh torchvision-pretrained person ReID encoder (never trained here) for users
          without their own model. Written server-side into the global exports directory.
        </p>
      </div>
      <StandaloneReidCard />
    </div>
  </div>
</template>
