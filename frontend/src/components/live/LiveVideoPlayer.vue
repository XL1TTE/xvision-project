<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'

defineProps<{
  frameUrl: string | null
  isStreaming: boolean
  isLoading?: boolean
  statusStage?: string
  statusMessage?: string
  sourceLabel?: string
  fps: number
  activeTracks: number
  error: string | null
}>()

const isFullscreen = ref(false)
const containerRef = ref<HTMLElement | null>(null)

// Keep the local flag in sync with the real fullscreen state, which can
// also change via the Esc key or browser UI — not just this component.
function onFullscreenChange() {
  isFullscreen.value = document.fullscreenElement === containerRef.value
}

onMounted(() => document.addEventListener('fullscreenchange', onFullscreenChange))
onBeforeUnmount(() => document.removeEventListener('fullscreenchange', onFullscreenChange))

function toggleFullscreen() {
  if (!containerRef.value) return
  if (document.fullscreenElement) {
    document.exitFullscreen()
  } else {
    containerRef.value.requestFullscreen().catch((err) => {
      console.error('Fullscreen request failed:', err)
    })
  }
}

defineExpose({ toggleFullscreen })
</script>

<template>
  <div
    ref="containerRef"
    class="flex-1 relative bg-black rounded-lg border border-neutral-800 overflow-hidden flex items-center justify-center min-h-[420px]"
  >
    <template v-if="frameUrl">
      <img :src="frameUrl" alt="Live Stream Feed" class="w-full h-full object-contain select-none" />
    </template>

    <div
      v-else-if="isLoading || (statusStage && !['IDLE', 'STOPPED', 'ERROR'].includes(statusStage))"
      class="flex flex-col items-center justify-center gap-4 select-none px-6 text-center z-20"
    >
      <div class="relative w-16 h-16 flex items-center justify-center">
        <div class="absolute inset-0 rounded-full border-2 border-neon/20 border-t-neon animate-spin"></div>
        <div
          class="w-10 h-10 rounded-full bg-neon/10 flex items-center justify-center text-neon font-mono text-xs font-bold animate-pulse"
        >
          XV
        </div>
      </div>
      <div class="space-y-1.5">
        <div class="flex items-center justify-center gap-2">
          <span class="inline-block w-2 h-2 rounded-full bg-neon animate-ping"></span>
          <p class="font-mono text-sm font-semibold tracking-wider text-white">
            [ {{ statusStage || 'INITIALIZING' }} ]
          </p>
        </div>
        <p
          class="font-mono text-xs text-neutral-400 max-w-md bg-neutral-900/80 px-3 py-1.5 rounded border border-neutral-800"
        >
          {{ statusMessage || 'Warming ONNX models...' }}
        </p>
      </div>
    </div>

    <div v-else class="flex flex-col items-center justify-center text-gray-500 gap-3 select-none">
      <div class="w-16 h-16 rounded-full border border-neutral-800 flex items-center justify-center bg-neutral-900/60">
        <svg class="w-8 h-8 text-neutral-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path
            stroke-linecap="round"
            stroke-linejoin="round"
            stroke-width="1.5"
            d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z"
          />
        </svg>
      </div>
      <p class="font-mono text-sm tracking-wide text-neutral-400">STANDBY - NO ACTIVE STREAM</p>
      <span class="text-xs text-neutral-600 font-mono">Select a source below and press CONNECT</span>
    </div>

    <div
      v-if="error"
      class="absolute top-4 left-1/2 -translate-x-1/2 bg-red-950/80 border border-red-500/50 text-red-300 px-4 py-2 rounded text-xs font-mono backdrop-blur z-30"
    >
      {{ error }}
    </div>

    <div
      v-if="frameUrl"
      class="absolute top-4 left-4 z-30 font-mono text-[11px] text-neon bg-black/70 backdrop-blur px-3 py-2 rounded border border-neon/30 pointer-events-none space-y-0.5"
    >
      <div>&gt; SRC: {{ (sourceLabel || 'STREAM').toUpperCase() }}</div>
      <div>&gt; DETECTOR: ONNX_RUNNING</div>
      <div>&gt; FPS: {{ fps.toFixed(1) }}</div>
      <div>&gt; ACTIVE_TRACKS: {{ activeTracks }}</div>
    </div>

    <div
      v-if="isStreaming"
      class="absolute top-4 right-4 z-30 flex items-center gap-2 bg-black/70 px-3 py-1 rounded-full border border-red-500/40 backdrop-blur"
    >
      <div class="w-2.5 h-2.5 rounded-full bg-red-500 animate-pulse"></div>
      <span class="font-mono text-xs text-red-400 font-bold tracking-widest">LIVE</span>
    </div>

    <div
      class="absolute inset-0 pointer-events-none opacity-20 bg-[linear-gradient(to_right,#80808012_1px,transparent_1px),linear-gradient(to_bottom,#80808012_1px,transparent_1px)] bg-[size:24px_24px]"
    ></div>
  </div>
</template>
