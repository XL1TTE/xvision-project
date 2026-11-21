<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useVideoStream } from '../composables/useVideoStream'
import { startLive, stopLive, uploadArtifact, uploadTrainingData } from '../services/api'
import { useArtifacts, useArtifactsInvalidator, useLiveCapabilities } from '../services/queries'

import LiveVideoPlayer from '../components/live/LiveVideoPlayer.vue'
import LiveControls from '../components/live/LiveControls.vue'
import LiveStatsPanel from '../components/live/LiveStatsPanel.vue'

const {
  isConnected,
  isStreaming,
  frameUrl,
  statusStage,
  statusMessage,
  telemetry,
  error,
  connect,
  resetStream,
} = useVideoStream()

const videoPlayerRef = ref<InstanceType<typeof LiveVideoPlayer> | null>(null)
const controlsRef = ref<InstanceType<typeof LiveControls> | null>(null)
const isLoading = ref(false)
const uploadNote = ref<string | null>(null)

const activeDetector = ref<string | null>(null)
const activeReid = ref<string | null>(null)
const activeSourceLabel = ref('STREAM')

const capabilities = useLiveCapabilities()
const youtubeAvailable = computed(() => capabilities.data.value?.youtube ?? false)
const artifactsQuery = useArtifacts()
const invalidateArtifacts = useArtifactsInvalidator()
const artifacts = computed(() => artifactsQuery.data.value ?? [])

const displayError = computed(() => uploadNote.value ?? error.value)

onMounted(() => {
  connect()
})

async function handleUploadVideo(file: File) {
  uploadNote.value = `Uploading ${file.name}...`
  try {
    const res = await uploadTrainingData(file, 'videos')
    controlsRef.value?.setUploadedVideo(res.path, file.name)
    uploadNote.value = null
  } catch (err: any) {
    uploadNote.value = null
    error.value = err.message || 'Video upload failed'
  }
}

async function handleUploadArtifact(file: File, slot: 'detect' | 'embed' | null) {
  try {
    const entry = await uploadArtifact(file)
    await invalidateArtifacts()
    if (entry.role === 'detect') {
      activeDetector.value = entry.name
      controlsRef.value?.setDetector(entry.path, entry.name)
    }
    if (entry.role === 'embed') {
      activeReid.value = entry.name
      controlsRef.value?.setReid(entry.path, entry.name)
    }
  } catch (err: any) {
    error.value = err.message || 'Artifact upload failed'
  }
}

async function handleStart(payload: {
  source: { type: 'file' | 'youtube'; path?: string; url?: string }
  detector_path: string
  reid_path: string | null
  score_threshold: number
}) {
  isLoading.value = true
  error.value = null
  statusStage.value = 'CONNECTING'
  statusMessage.value = 'Opening stream...'
  try {
    activeSourceLabel.value = payload.source.type === 'file' ? 'LOCAL_FILE' : 'YOUTUBE'
    activeDetector.value = payload.detector_path.split(/[\\/]/).pop() || null
    activeReid.value = payload.reid_path ? payload.reid_path.split(/[\\/]/).pop() || null : null
    await startLive(payload)
  } catch (err: any) {
    error.value = err.message || 'Stream initiation error'
    resetStream()
  } finally {
    isLoading.value = false
  }
}

async function handleStop() {
  isLoading.value = true
  resetStream()
  try {
    await stopLive()
  } catch (err: any) {
    console.error('Stop stream error:', err)
  } finally {
    isLoading.value = false
  }
}

function handleFullscreen() {
  videoPlayerRef.value?.toggleFullscreen()
}
</script>

<template>
  <div class="flex-1 flex overflow-hidden">
    <!-- Video Area and Controls -->
    <div class="flex-1 flex flex-col min-w-0 p-4 gap-3">
      <LiveVideoPlayer
        ref="videoPlayerRef"
        :frame-url="frameUrl"
        :is-streaming="isStreaming"
        :is-loading="isLoading"
        :status-stage="statusStage"
        :status-message="statusMessage"
        :source-label="activeSourceLabel"
        :fps="telemetry.fps"
        :active-tracks="telemetry.active_tracks"
        :error="displayError"
      />

      <LiveControls
        ref="controlsRef"
        :is-streaming="isStreaming"
        :is-loading="isLoading"
        :status-stage="statusStage"
        :status-message="statusMessage"
        :youtube-available="youtubeAvailable"
        :artifacts="artifacts"
        @start="handleStart"
        @stop="handleStop"
        @upload-video="handleUploadVideo"
        @upload-artifact="(file, slot) => handleUploadArtifact(file, slot)"
        @fullscreen="handleFullscreen"
      />
    </div>

    <LiveStatsPanel
      :fps="telemetry.fps"
      :inference-fps="telemetry.inference_fps"
      :active-tracks="telemetry.active_tracks"
      :frame-count="telemetry.frame_count"
      :tracks="telemetry.tracks"
      :active-detector="activeDetector"
      :active-reid="activeReid"
    />
  </div>
</template>
