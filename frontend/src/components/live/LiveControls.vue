<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { ArtifactEntry } from '../../types'

const props = defineProps<{
  isStreaming: boolean
  isLoading: boolean
  statusStage?: string
  statusMessage?: string
  youtubeAvailable: boolean
  artifacts: ArtifactEntry[]
}>()

const emit = defineEmits<{
  (e: 'start', payload: { source: { type: 'file' | 'youtube'; path?: string; url?: string }; detector_path: string; reid_path: string | null; score_threshold: number }): void
  (e: 'stop'): void
  (e: 'uploadVideo', file: File): void
  (e: 'uploadArtifact', file: File, slot: 'detect' | 'embed' | null): void
  (e: 'fullscreen'): void
}>()

type SourceKind = 'file' | 'youtube'
const sourceKind = ref<SourceKind>('file')
const youtubeUrl = ref('')
const uploadedVideoPath = ref<string | null>(null)
const uploadedVideoName = ref<string | null>(null)
const detectorPath = ref<string | null>(null)
const reidPath = ref<string | null>(null)
const scoreThreshold = ref(0.25)

const videoInputRef = ref<HTMLInputElement | null>(null)
const artifactInputRef = ref<HTMLInputElement | null>(null)

// which slot "+ LOAD FROM DISK" targets; null = classify automatically
const uploadTarget = ref<'detect' | 'embed' | null>(null)

function loadIntoSlot(slot: 'detect' | 'embed') {
  uploadTarget.value = slot
  artifactInputRef.value?.click()
}

watch(
  () => props.artifacts,
  (list) => {
    if (!detectorPath.value) {
      const first = list.find((a) => a.role === 'detect')
      if (first) detectorPath.value = first.path
    }
  },
  { immediate: true },
)

const detectorOptions = computed(() => props.artifacts.filter((a) => a.role === 'detect'))
const reidOptions = computed(() => props.artifacts.filter((a) => a.role === 'embed'))

function pickSource(kind: SourceKind) {
  if (props.isStreaming || props.isLoading) return
  sourceKind.value = kind
}

function handleVideoPicked(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (file) emit('uploadVideo', file)
  input.value = ''
}

function handleArtifactPicked(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (file) emit('uploadArtifact', file, uploadTarget.value)
  uploadTarget.value = null
  input.value = ''
}

defineExpose({
  setUploadedVideo(path: string, name: string) {
    uploadedVideoPath.value = path
    uploadedVideoName.value = name
    sourceKind.value = 'file'
  },
  setDetector(path: string, name: string) {
    detectorPath.value = path
  },
  setReid(path: string, name: string) {
    reidPath.value = path
  },
})

function handleConnect() {
  const source =
    sourceKind.value === 'file'
      ? { type: 'file' as const, path: uploadedVideoPath.value || undefined }
      : { type: 'youtube' as const, url: youtubeUrl.value.trim() }
  if (!detectorPath.value) return
  if (source.type === 'file' && !source.path) return
  if (source.type === 'youtube' && !source.url) return
  emit('start', {
    source,
    detector_path: detectorPath.value,
    reid_path: reidPath.value,
    score_threshold: scoreThreshold.value,
  })
}
</script>

<template>
  <div class="bg-neutral-900/90 rounded-lg border border-neutral-800 p-4 shrink-0 flex flex-col gap-3">
    <!-- Source grid -->
    <div class="grid grid-cols-2 gap-2">
      <button
        type="button"
        class="rounded border p-3 text-left font-mono text-xs transition-all cursor-pointer"
        :class="sourceKind === 'file'
          ? 'border-neon bg-neon/10 text-neon shadow-[0_0_8px_rgba(0,255,204,0.15)]'
          : 'border-neutral-800 bg-black/50 text-neutral-400 hover:border-neutral-700 hover:text-neutral-300'"
        :disabled="isStreaming || isLoading"
        @click="pickSource('file')"
      >
        <div class="flex items-center gap-2 font-semibold tracking-wider">
          <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16V4m0 0L3 8m4-4l4 4m6 8v4m0 0h4m-4 0l-4-4m4 4l4-4" />
          </svg>
          FILE
        </div>
        <p class="mt-1 truncate text-[11px] text-current/80">
          {{ uploadedVideoName || 'Upload a video file (max 256 MB)' }}
        </p>
      </button>

      <button
        type="button"
        class="rounded border p-3 text-left font-mono text-xs transition-all"
        :class="[
          sourceKind === 'youtube'
            ? 'border-neon bg-neon/10 text-neon shadow-[0_0_8px_rgba(0,255,204,0.15)]'
            : 'border-neutral-800 bg-black/50 text-neutral-400 hover:border-neutral-700 hover:text-neutral-300',
          !youtubeAvailable ? 'opacity-40 cursor-not-allowed' : 'cursor-pointer',
        ]"
        :disabled="isStreaming || isLoading || !youtubeAvailable"
        :title="youtubeAvailable ? '' : 'Install xvision[youtube] to enable YouTube sources'"
        @click="pickSource('youtube')"
      >
        <div class="flex items-center gap-2 font-semibold tracking-wider">
          <svg class="w-4 h-4 fill-current" viewBox="0 0 24 24">
            <path d="M23.498 6.186a3.016 3.016 0 0 0-2.122-2.136C19.505 3.545 12 3.545 12 3.545s-7.505 0-9.377.505A3.017 3.017 0 0 0 .502 6.186C0 8.07 0 12 0 12s0 3.93.502 5.814a3.016 3.016 0 0 0 2.122 2.136c1.871.505 9.376.505 9.376.505s7.505 0 9.377-.505a3.015 3.015 0 0 0 2.122-2.136C24 15.93 24 12 24 12s0-3.93-.502-5.814zM9.545 15.568V8.432L15.818 12l-6.273 3.568z"/>
          </svg>
          YOUTUBE URL
        </div>
        <p class="mt-1 truncate text-[11px] text-current/80">
          {{ youtubeAvailable ? 'Stream a YouTube video or live feed' : 'Module unavailable' }}
        </p>
      </button>
    </div>

    <!-- Source input row -->
    <div class="flex items-center gap-3">
      <template v-if="sourceKind === 'file'">
        <button
          type="button"
          class="bg-neutral-800/80 hover:bg-neutral-700 text-neutral-200 font-mono text-xs py-2.5 px-4 rounded-md border border-neutral-700 transition-colors cursor-pointer disabled:opacity-50"
          :disabled="isLoading || isStreaming"
          @click="videoInputRef?.click()"
        >
          {{ uploadedVideoName ? 'REPLACE FILE' : 'CHOOSE FILE' }}
        </button>
        <span class="font-mono text-[11px] text-neutral-500 truncate">
          {{ uploadedVideoPath || 'No file selected' }}
        </span>
        <input ref="videoInputRef" type="file" accept="video/*" class="hidden" @change="handleVideoPicked" />
      </template>

      <template v-else>
        <div class="flex-1 relative">
          <div class="absolute inset-y-0 left-0 flex items-center pl-3 pointer-events-none text-red-500">
            <svg class="w-5 h-5 fill-current" viewBox="0 0 24 24">
              <path d="M23.498 6.186a3.016 3.016 0 0 0-2.122-2.136C19.505 3.545 12 3.545 12 3.545s-7.505 0-9.377.505A3.017 3.017 0 0 0 .502 6.186C0 8.07 0 12 0 12s0 3.93.502 5.814a3.016 3.016 0 0 0 2.122 2.136c1.871.505 9.376.505 9.376.505s7.505 0 9.377-.505a3.015 3.015 0 0 0 2.122-2.136C24 15.93 24 12 24 12s0-3.93-.502-5.814zM9.545 15.568V8.432L15.818 12l-6.273 3.568z"/>
            </svg>
          </div>
          <input
            v-model="youtubeUrl"
            type="text"
            :disabled="isLoading || isStreaming"
            class="bg-black/80 border border-neutral-700 text-neutral-200 text-sm rounded-md block w-full pl-11 pr-3 py-2.5 focus:ring-1 focus:ring-neon focus:border-neon font-mono transition-colors disabled:opacity-50"
            placeholder="Enter YouTube Video URL (e.g. https://www.youtube.com/watch?v=...)"
            @keydown.enter="handleConnect"
          />
        </div>
      </template>

      <button
        v-if="!isStreaming"
        :disabled="isLoading"
        class="bg-neon hover:bg-neon/80 text-black font-semibold py-2.5 px-6 rounded-md transition-all text-sm flex items-center gap-2 disabled:opacity-50 font-mono tracking-wider shadow-[0_0_15px_rgba(0,255,204,0.3)] cursor-pointer disabled:cursor-not-allowed"
        @click="handleConnect"
      >
        {{ isLoading ? (statusStage || 'CONNECTING...') : 'CONNECT' }}
      </button>

      <button
        v-else
        class="bg-red-500 hover:bg-red-600 text-white font-semibold py-2.5 px-6 rounded-md transition-all text-sm flex items-center gap-2 font-mono tracking-wider shadow-[0_0_15px_rgba(239,68,68,0.3)] cursor-pointer"
        @click="emit('stop')"
      >
        DISCONNECT
      </button>
    </div>

    <!-- Artifacts row -->
    <div class="grid grid-cols-[1fr_1fr_auto_auto] gap-2 items-end font-mono text-xs">
      <label class="flex flex-col gap-1">
        <span class="text-[10px] text-neutral-500 uppercase tracking-widest flex items-center justify-between">
          <span>DETECTOR (ONNX)</span>
          <button type="button" class="text-neon hover:underline cursor-pointer" @click="loadIntoSlot('detect')">+ load</button>
        </span>
        <select
          v-model="detectorPath"
          :disabled="isStreaming || isLoading"
          class="bg-black/80 border border-neutral-700 rounded-md px-2 py-2 text-neutral-200 focus:ring-1 focus:ring-neon focus:border-neon disabled:opacity-50"
        >
          <option v-if="detectorOptions.length === 0" :value="null">No detector found</option>
          <option v-for="a in detectorOptions" :key="a.path" :value="a.path">{{ a.name }}</option>
        </select>
      </label>

      <label class="flex flex-col gap-1">
        <span class="text-[10px] text-neutral-500 uppercase tracking-widest flex items-center justify-between">
          <span>REID (OPTIONAL)</span>
          <button type="button" class="text-neon hover:underline cursor-pointer" @click="loadIntoSlot('embed')">+ load</button>
        </span>
        <select
          v-model="reidPath"
          :disabled="isStreaming || isLoading"
          class="bg-black/80 border border-neutral-700 rounded-md px-2 py-2 text-neutral-200 focus:ring-1 focus:ring-neon focus:border-neon disabled:opacity-50"
        >
          <option :value="null">None (geometry-only BoT-SORT)</option>
          <option v-for="a in reidOptions" :key="a.path" :value="a.path">{{ a.name }}</option>
        </select>
      </label>

      <label class="flex flex-col gap-1">
        <span class="text-[10px] text-neutral-500 uppercase tracking-widest">SCORE {{ scoreThreshold.toFixed(2) }}</span>
        <input
          type="range"
          min="5"
          max="95"
          :value="scoreThreshold * 100"
          class="w-24 h-8 accent-neon cursor-pointer"
          :disabled="isStreaming || isLoading"
          @input="scoreThreshold = Number(($event.target as HTMLInputElement).value) / 100"
        />
      </label>

      <input ref="artifactInputRef" type="file" accept=".onnx" class="hidden" @change="handleArtifactPicked" />
    </div>

    <!-- Real-time Status Notice -->
    <div
      v-if="isLoading || (statusStage && !['IDLE', 'STOPPED'].includes(statusStage))"
      class="flex items-center gap-2 px-3 py-1.5 rounded bg-black/60 border border-neutral-800 text-xs font-mono text-neutral-300"
    >
      <span class="w-2 h-2 rounded-full bg-neon animate-pulse"></span>
      <span class="text-neon font-semibold">[{{ statusStage || 'CONNECTING' }}]</span>
      <span class="text-neutral-400 truncate">{{ statusMessage || 'Opening stream...' }}</span>
    </div>

    <!-- Fullscreen -->
    <div class="flex justify-end text-xs font-mono">
      <button
        class="p-2 text-neutral-400 hover:text-white hover:bg-neutral-800 rounded transition-colors cursor-pointer"
        title="Toggle Fullscreen"
        @click="emit('fullscreen')"
      >
        <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5l-5-5m5 5v-4m0 4h-4" />
        </svg>
      </button>
    </div>
  </div>
</template>
