<script setup lang="ts">
import { ref, computed, watch, nextTick } from 'vue'
import type { DetectionBox } from '../types'
import { Eye, ChevronLeft, ChevronRight, Image as ImageIcon } from 'lucide-vue-next'

export interface SampleFrameItem {
  frameIdx: number
  dataPath: string
  predictions: DetectionBox[]
  groundTruth: { box: [number, number, number, number] }[] | [number, number, number, number][]
}

const props = defineProps<{
  frames: SampleFrameItem[]
}>()

const selectedIdx = ref(0)
const canvasRef = ref<HTMLCanvasElement | null>(null)
const showPredictions = ref(true)
const showGroundTruth = ref(true)
const imageLoaded = ref(false)
const errorLoading = ref(false)

let baseImage: HTMLImageElement | null = null
let imageRequestId = 0

const currentFrame = computed<SampleFrameItem | null>(() => {
  if (!props.frames || props.frames.length === 0) return null
  const idx = Math.max(0, Math.min(selectedIdx.value, props.frames.length - 1))
  return props.frames[idx]
})

function prevFrame() {
  if (selectedIdx.value > 0) {
    selectedIdx.value--
  }
}

function nextFrame() {
  if (selectedIdx.value < props.frames.length - 1) {
    selectedIdx.value++
  }
}

function selectFrame(idx: number) {
  selectedIdx.value = idx
}

function redrawCanvas() {
  if (!canvasRef.value || !baseImage || !imageLoaded.value || !currentFrame.value) return
  const canvas = canvasRef.value
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  canvas.width = baseImage.naturalWidth
  canvas.height = baseImage.naturalHeight

  ctx.drawImage(baseImage, 0, 0)

  if (showGroundTruth.value && currentFrame.value.groundTruth) {
    ctx.lineWidth = 3
    ctx.strokeStyle = '#10b981'
    ctx.fillStyle = '#10b981'
    ctx.font = 'bold 14px monospace'

    for (const gt of currentFrame.value.groundTruth) {
      // entries arrive either as [x1, y1, x2, y2] arrays or {box: [...]} objects
      const box = Array.isArray(gt) ? gt : (gt as any).box
      if (!box) continue
      const [x1, y1, x2, y2] = box
      const w = x2 - x1
      const h = y2 - y1
      ctx.strokeRect(x1, y1, w, h)
      ctx.fillText('GT: Person', x1, Math.max(16, y1 - 4))
    }
  }

  if (showPredictions.value && currentFrame.value.predictions) {
    ctx.lineWidth = 3
    ctx.strokeStyle = '#38bdf8'
    ctx.fillStyle = '#38bdf8'
    ctx.font = 'bold 14px monospace'

    for (const pred of currentFrame.value.predictions) {
      const [x1, y1, x2, y2] = pred.box
      const w = x2 - x1
      const h = y2 - y1
      ctx.strokeRect(x1, y1, w, h)
      const label = `Pred: ${(pred.score ? pred.score * 100 : 100).toFixed(0)}%`
      ctx.fillText(label, x1, Math.max(16, y1 - 4))
    }
  }
}

function loadFocusedImage() {
  const frame = currentFrame.value
  const requestId = ++imageRequestId
  baseImage = null
  if (canvasRef.value) {
    const ctx = canvasRef.value.getContext('2d')
    ctx?.clearRect(0, 0, canvasRef.value.width, canvasRef.value.height)
  }
  if (!frame || !frame.dataPath) {
    imageLoaded.value = false
    errorLoading.value = false
    return
  }

  imageLoaded.value = false
  errorLoading.value = false

  const img = new Image()
  img.crossOrigin = 'anonymous'
  img.src = `/api/sample-frame?data_path=${encodeURIComponent(frame.dataPath)}&frame_idx=${frame.frameIdx}`

  img.onload = () => {
    if (requestId !== imageRequestId) return
    baseImage = img
    imageLoaded.value = true
    nextTick(redrawCanvas)
  }

  img.onerror = () => {
    if (requestId !== imageRequestId) return
    errorLoading.value = true
  }
}

watch(
  () => [currentFrame.value?.dataPath, currentFrame.value?.frameIdx] as const,
  () => {
    loadFocusedImage()
  },
  { immediate: true }
)

watch(
  () => props.frames,
  (frames) => {
    selectedIdx.value = frames.length === 0
      ? 0
      : Math.min(selectedIdx.value, frames.length - 1)
  },
  { deep: true }
)

watch(
  () => [
    showPredictions.value,
    showGroundTruth.value,
    currentFrame.value?.predictions,
    currentFrame.value?.groundTruth,
  ],
  () => {
    redrawCanvas()
  },
  { deep: true }
)
</script>

<template>
  <div
    v-if="frames.length > 0 && currentFrame"
    class="border rounded-2xl p-5 transition-colors space-y-4
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border"
  >
    <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b pb-3 border-light-border dark:border-dark-border">
      <div class="flex items-center space-x-2.5">
        <div class="w-7 h-7 rounded-lg bg-blue-600/10 text-blue-600 dark:text-blue-400 flex items-center justify-center">
          <Eye class="w-4 h-4" />
        </div>
        <div>
          <h4 class="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-2">
            Validation Batch Inspector
            <span class="text-[10px] px-2 py-0.5 rounded-full font-mono bg-blue-100 text-blue-700 dark:bg-blue-950 dark:text-blue-300 whitespace-nowrap">
              Frame #{{ currentFrame.frameIdx }}
            </span>
          </h4>
          <span class="text-[11px] text-slate-400 font-mono">
            Preview {{ selectedIdx + 1 }} of {{ frames.length }}
          </span>
        </div>
      </div>

      <div class="flex items-center gap-4">
        <div class="flex items-center space-x-3 text-xs font-medium">
          <label class="flex items-center space-x-1.5 cursor-pointer text-emerald-600 dark:text-emerald-400 select-none">
            <input type="checkbox" v-model="showGroundTruth" class="rounded text-emerald-500 focus:ring-0" />
            <span class="text-[11px]">Ground Truth ({{ currentFrame.groundTruth?.length || 0 }})</span>
          </label>

          <label class="flex items-center space-x-1.5 cursor-pointer text-sky-600 dark:text-sky-400 select-none">
            <input type="checkbox" v-model="showPredictions" class="rounded text-sky-500 focus:ring-0" />
            <span class="text-[11px]">Predictions ({{ currentFrame.predictions?.length || 0 }})</span>
          </label>
        </div>

        <div class="flex items-center gap-1 border-l pl-3 border-light-border dark:border-dark-border">
          <button
            @click="prevFrame"
            :disabled="selectedIdx === 0"
            class="p-1 rounded-lg border bg-slate-100 hover:bg-slate-200 text-slate-700 disabled:opacity-30 disabled:cursor-not-allowed dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-200 dark:border-slate-700 transition"
          >
            <ChevronLeft class="w-4 h-4" />
          </button>
          <button
            @click="nextFrame"
            :disabled="selectedIdx === frames.length - 1"
            class="p-1 rounded-lg border bg-slate-100 hover:bg-slate-200 text-slate-700 disabled:opacity-30 disabled:cursor-not-allowed dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-200 dark:border-slate-700 transition"
          >
            <ChevronRight class="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>

    <div
      class="relative w-full aspect-video rounded-xl overflow-hidden flex items-center justify-center border
        bg-slate-950 border-slate-900 shadow-inner"
    >
      <canvas ref="canvasRef" class="max-w-full max-h-full object-contain"></canvas>

      <div v-if="!imageLoaded && !errorLoading" class="absolute text-xs text-slate-400 italic">
        Loading frame #{{ currentFrame.frameIdx }}...
      </div>

      <div v-if="errorLoading" class="absolute text-xs text-rose-400 italic">
        Failed to load frame image.
      </div>
    </div>

    <div class="space-y-2 pt-1">
      <div class="text-[10px] font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
        <ImageIcon class="w-3.5 h-3.5" />
        <span>Sample Frames (Click to focus):</span>
      </div>

      <div class="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-8 gap-2">
        <button
          v-for="(item, idx) in frames"
          :key="item.frameIdx"
          @click="selectFrame(idx)"
          class="group relative rounded-xl border overflow-hidden p-1.5 transition text-left flex flex-col justify-between"
          :class="selectedIdx === idx
            ? 'ring-2 ring-blue-500 border-blue-500 bg-blue-50/50 dark:bg-blue-950/30'
            : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700 bg-slate-50 dark:bg-slate-900/50'"
        >
          <div class="w-full aspect-video rounded-lg overflow-hidden bg-slate-900 relative">
            <img
              :src="`/api/sample-frame?data_path=${encodeURIComponent(item.dataPath)}&frame_idx=${item.frameIdx}`"
              class="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
              loading="lazy"
            />
            <span class="absolute bottom-1 right-1 px-1.5 py-0.5 rounded text-[8px] font-mono font-bold bg-black/70 text-white whitespace-nowrap max-w-full truncate">
              #{{ item.frameIdx }}
            </span>
          </div>

          <div class="mt-1 flex items-center justify-between text-[9px] font-mono text-slate-500 dark:text-slate-400">
            <span class="text-sky-500 font-bold">{{ item.predictions.length }} pred</span>
            <span class="text-emerald-500 font-bold">{{ item.groundTruth.length }} gt</span>
          </div>
        </button>
      </div>
    </div>
  </div>
</template>
