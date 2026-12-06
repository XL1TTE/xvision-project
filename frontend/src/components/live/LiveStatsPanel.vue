<script setup lang="ts">
import type { TrackData } from '../../composables/useVideoStream'

const props = defineProps<{
  fps: number
  inferenceFps: number
  activeTracks: number
  frameCount: number
  tracks: TrackData[]
  activeDetector?: string | null
  activeReid?: string | null
}>()

const colorFor = (id: number): string => {
  const palette = ['#f44336', '#2196f3', '#4caf50', '#ff9800', '#9c27b0', '#00bcd4', '#ffeb3b', '#e91e63']
  return palette[id % palette.length]
}
</script>

<template>
  <aside class="w-80 border-l border-neutral-800 bg-neutral-900/40 flex flex-col overflow-y-auto overflow-x-hidden shrink-0">
    <!-- Telemetry Cards -->
    <div class="p-4 border-b border-neutral-800">
      <h2 class="text-xs font-bold text-neutral-400 uppercase tracking-widest mb-3 flex items-center gap-2">
        <span class="w-2 h-2 rounded-full bg-neon"></span>
        Telemetry Metrics
      </h2>

      <div class="grid grid-cols-2 gap-2.5">
        <div class="bg-black/70 border border-neutral-800 p-3 rounded">
          <div class="text-[10px] text-neutral-500 font-mono mb-1">PIPELINE FPS</div>
          <div class="text-2xl font-mono text-neon font-bold">{{ fps.toFixed(1) }}</div>
        </div>
        <div class="bg-black/70 border border-neutral-800 p-3 rounded">
          <div class="text-[10px] text-neutral-500 font-mono mb-1">INFERENCE FPS</div>
          <div class="text-2xl font-mono text-white font-bold">{{ inferenceFps.toFixed(1) }}</div>
        </div>
        <div class="bg-black/70 border border-neutral-800 p-3 rounded">
          <div class="text-[10px] text-neutral-500 font-mono mb-1">ACTIVE TARGETS</div>
          <div class="text-2xl font-mono text-white font-bold">{{ activeTracks }}</div>
        </div>
        <div class="bg-black/70 border border-neutral-800 p-3 rounded">
          <div class="text-[10px] text-neutral-500 font-mono mb-1">PROCESSED FRAMES</div>
          <div class="text-lg font-mono text-neutral-300 font-semibold">{{ frameCount.toLocaleString() }}</div>
        </div>
      </div>
    </div>

    <!-- AI Engine -->
    <div class="p-4 border-b border-neutral-800">
      <h2 class="text-xs font-bold text-neutral-400 uppercase tracking-widest mb-3 flex items-center gap-2">
        <span class="w-2 h-2 rounded-full bg-blue-400"></span>
        AI Inference Engine
      </h2>

      <div class="space-y-2">
        <div class="flex items-center justify-between bg-black/60 p-2.5 border border-neutral-800 rounded">
          <div class="flex flex-col min-w-0 pr-2">
            <span class="text-xs font-mono text-neutral-200">Detector Model</span>
            <span class="text-[10px] text-neon font-mono truncate" :title="activeDetector || 'Not loaded'">
              {{ activeDetector || 'None' }}
            </span>
          </div>
          <span
            class="text-[10px] px-2 py-0.5 rounded font-mono shrink-0"
            :class="activeDetector
              ? 'bg-emerald-950 text-emerald-400 border border-emerald-800/60'
              : 'bg-neutral-800 text-neutral-400'"
          >
            {{ activeDetector ? 'ONNX' : 'OFF' }}
          </span>
        </div>
        <div class="flex items-center justify-between bg-black/60 p-2.5 border border-neutral-800 rounded">
          <div class="flex flex-col min-w-0 pr-2">
            <span class="text-xs font-mono text-neutral-200">ReID Extractor</span>
            <span class="text-[10px] text-neon font-mono truncate" :title="activeReid || 'Geometry-only BoT-SORT'">
              {{ activeReid || 'Disabled' }}
            </span>
          </div>
          <span
            class="text-[10px] px-2 py-0.5 rounded font-mono shrink-0"
            :class="activeReid
              ? 'bg-emerald-950 text-emerald-400 border border-emerald-800/60'
              : 'bg-neutral-800 text-neutral-400'"
          >
            {{ activeReid ? 'ONNX' : 'OFF' }}
          </span>
        </div>
      </div>
    </div>

    <!-- Tracked Objects -->
    <div class="min-h-0 p-4 border-b border-neutral-800">
      <h2 class="text-xs font-bold text-neutral-400 uppercase tracking-widest mb-3 flex items-center gap-2">
        <span class="w-2 h-2 rounded-full bg-purple-400"></span>
        Tracked Objects ({{ tracks.length }})
      </h2>

      <div v-if="tracks.length === 0" class="font-mono text-[11px] text-neutral-500 py-2">
        NO_ACTIVE_TARGETS
      </div>
      <div
        v-else
        role="region"
        aria-label="Tracked objects"
        tabindex="0"
        class="max-h-64 overflow-y-auto overflow-x-hidden overscroll-contain pr-1 space-y-1.5 font-mono text-[11px]"
      >
        <div
          v-for="track in tracks"
          :key="track.id"
          class="flex items-center justify-between bg-black/60 border border-neutral-800 rounded px-2.5 py-1.5"
        >
          <div class="flex items-center gap-2 min-w-0">
            <span class="w-2.5 h-2.5 rounded-sm shrink-0" :style="{ background: colorFor(track.id) }"></span>
            <span class="text-neutral-200 truncate">#{{ track.id }}</span>
          </div>
          <span class="text-neutral-500 shrink-0">{{ track.score.toFixed(2) }}</span>
        </div>
      </div>
    </div>
  </aside>
</template>
