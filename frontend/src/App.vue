<script setup lang="ts">
import { ref, onMounted, computed } from 'vue'
import { fetchDevice, fetchSessions, fetchTaskStatus, stopActiveTask } from './services/api'
import type {
  DeviceInfo,
  SessionMetadata,
  StepEndEvent,
  EpochStartEvent,
  EvalBatchEvent,
  EvaluationMetrics,
  LogEntry,
  SampleDetectionsEvent,
} from './types'

import ConsoleDrawer from './components/ConsoleDrawer.vue'
import NewSessionModal from './components/NewSessionModal.vue'

import SessionsView from './views/SessionsView.vue'
import TrainingView from './views/TrainingView.vue'
import TestingView from './views/TestingView.vue'
import ExportView from './views/ExportView.vue'
import LiveView from './views/LiveView.vue'

const activeTab = ref('training')
const isConsoleOpen = ref(false)

const device = ref<DeviceInfo>({ model: 'Detecting...', vram: null, is_cuda: false })
const sessions = ref<SessionMetadata[]>([])
const activeSession = ref<SessionMetadata | null>(null)
const showCreateModal = ref(false)

// Real-time Engine States
const isTraining = ref(false)
const isTesting = ref(false)
const isStopping = ref(false)
const isForgeConnected = ref(false)
const isLiveConnected = ref(false)

const currentStage = ref<{ stage: string; description: string } | null>(null)
const currentStep = ref<StepEndEvent | null>(null)
const currentEpoch = ref<EpochStartEvent | null>(null)

const testBatch = ref<EvalBatchEvent | null>(null)
const testResults = ref<EvaluationMetrics | null>(null)
const testError = ref<string | null>(null)

// Live Frame Inspector State
const sampleDetectionsList = ref<Array<{
  frameIdx: number
  dataPath: string
  predictions: any[]
  groundTruth: any[]
}>>([])

// Persistent Console Logs
const logs = ref<LogEntry[]>([])

const tabs = computed(() => {
  const base = [
    { id: 'sessions', label: 'SESSIONS' },
    { id: 'training', label: 'TRAINING' },
    { id: 'testing', label: 'BENCHMARK' },
    { id: 'export', label: 'EXPORT' },
  ]
  // The Live tab disappears reactively while a forge task runs (GPU exclusivity).
  if (!isTraining.value && !isTesting.value) {
    base.push({ id: 'live', label: 'LIVE' })
  }
  return base
})

function addLog(type: 'info' | 'stage' | 'train' | 'test' | 'checkpoint' | 'warn' | 'error', text: string) {
  const now = new Date()
  const timeStr = now.toTimeString().split(' ')[0]
  logs.value.push({
    id: `${Date.now()}_${Math.random().toString(36).substring(2, 6)}`,
    timestamp: timeStr,
    type,
    text,
  })
}

async function loadData() {
  try {
    device.value = await fetchDevice()
    sessions.value = await fetchSessions()
    if (activeSession.value) {
      const refreshed = sessions.value.find((s) => s.session_id === activeSession.value?.session_id)
      if (refreshed) {
        activeSession.value = refreshed
      }
    } else if (sessions.value.length > 0) {
      activeSession.value = sessions.value[0]
    }
    addLog('info', `Connected to backend. Detected device: ${device.value.model}`)

    const status = await fetchTaskStatus()
    if (status.is_running) {
      if (status.active_task === 'train') {
        isTraining.value = true
        activeTab.value = 'training'
      }
      if (status.active_task === 'test') isTesting.value = true
      addLog('warn', `Reconnected to background task: [${status.active_task}] for session ${status.session_id}`)
    } else {
      isTraining.value = false
      isTesting.value = false
      isStopping.value = false
      currentStage.value = null
    }
  } catch (err: any) {
    addLog('error', `Failed to initialize session data: ${err.message}`)
  }
}

function handleSessionSelect(session: SessionMetadata) {
  activeSession.value = session
  addLog('info', `Switched active session to [${session.session_id.substring(0, 8)}] (${session.name})`)
}

function handleSessionCreated(session: SessionMetadata) {
  sessions.value.unshift(session)
  activeSession.value = session
  addLog('info', `Created new session: ${session.session_id} (${session.name})`)
}

// Optimistic state reset the moment a job launches — its own events drive the UI after this.
function handleStarting(taskLabel: string) {
  currentStep.value = null
  currentEpoch.value = null
  currentStage.value = null
  isStopping.value = false
  if (taskLabel === 'test') {
    testResults.value = null
    testBatch.value = null
    sampleDetectionsList.value = []
  } else if (taskLabel === 'train') {
    testResults.value = null
  }
  addLog('info', `Launch accepted — waiting for engine events for [${taskLabel}]...`)
}

async function handleStopTask() {
  isStopping.value = true
  addLog('warn', 'Sending stop signal... Awaiting emergency checkpoint.')
  try {
    await stopActiveTask()
    isStopping.value = false
    isTraining.value = false
    isTesting.value = false
    currentStage.value = null
    await loadData()
  } catch (err: any) {
    addLog('error', `Stop command failed: ${err.message}`)
    isStopping.value = false
  }
}

// Forge WebSocket Connection & Real-time Event Dispatcher
function connectForgeWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const ws = new WebSocket(`${protocol}//${window.location.host}/ws/forge`)

  ws.onopen = () => {
    isForgeConnected.value = true
    addLog('info', 'Forge telemetry channel connected.')
  }

  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data)
      const eventType = data.type || data.event

      switch (eventType) {
        case 'stage_start':
          currentStage.value = { stage: data.stage, description: data.description }
          addLog('stage', `Stage: ${data.description}...`)
          break

        case 'stage_end':
          addLog('stage', `Completed: ${data.description} (${data.duration_ms.toFixed(1)}ms)`)
          break

        case 'train_start':
          isTraining.value = true
          isStopping.value = false
          currentStep.value = null
          addLog('train', `Training started: ${data.architecture} on ${data.device} • This run: ${data.total_epochs} epoch(s) (weights at epoch ${data.resumed_from_epoch})`)
          break

        case 'epoch_start':
          currentEpoch.value = data
          addLog('train', `Epoch ${data.epoch}/${data.total_epochs} (LR at epoch start: ${data.lr.toExponential(2)}; live batch LR updates below)`)
          break

        case 'step_end':
          currentStep.value = data
          break

        case 'epoch_end':
          addLog('train', `Epoch ${data.epoch}/${data.total_epochs} finished | Avg Loss: ${data.avg_loss.toFixed(4)} in ${data.duration_sec.toFixed(1)}s`)
          break

        case 'checkpoint_saved':
          addLog('checkpoint', `Saved checkpoint: ${data.path} (loss: ${data.loss.toFixed(4)})${data.is_best ? ' ★ NEW BEST' : ''}`)
          break

        case 'cancelled':
          isTraining.value = false
          isTesting.value = false
          isStopping.value = false
          currentStage.value = null
          addLog('warn', `Job cancelled: ${data.reason}. Stage: ${data.stage}`)
          if (data.emergency_checkpoint) {
            addLog('checkpoint', `Emergency checkpoint preserved: ${data.emergency_checkpoint}`)
          }
          loadData()
          break

        case 'train_end':
          isTraining.value = false
          isStopping.value = false
          currentStage.value = null
          addLog('train', `Training ${data.status}. Completed ${data.epochs_completed} epoch(s) this run.`)
          loadData()
          break

        case 'eval_start':
          isTesting.value = true
          isStopping.value = false
          testResults.value = null
          testError.value = null
          testBatch.value = null
          sampleDetectionsList.value = []
          addLog('test', `Evaluating ${data.total_samples} samples on ${data.device}...`)
          break

        case 'eval_batch':
          testBatch.value = data
          break

        case 'eval_end':
          isTesting.value = false
          isStopping.value = false
          testResults.value = data
          testError.value = null
          addLog('test', `Benchmark complete: AP@0.50: ${(data.ap_50 * 100).toFixed(1)}% | mAP: ${(data.map_50_95 * 100).toFixed(1)}% | Prec: ${(data.precision_50 * 100).toFixed(1)}% | Rec: ${(data.recall_50 * 100).toFixed(1)}%`)
          break

        case 'error':
        case 'eval_error':
          isTraining.value = false
          isTesting.value = false
          isStopping.value = false
          testError.value = data.message
          addLog('error', `Engine Error: ${data.message} (${data.error_type})`)
          loadData()
          break

        case 'worker_started':
          addLog('info', `Worker started: [${data.task_type}] session ${data.session_id.substring(0, 8)}`)
          break

        case 'worker_exit':
          isTraining.value = false
          isTesting.value = false
          isStopping.value = false
          currentStage.value = null
          addLog('info', `Worker exited (code ${data.exit_code}).`)
          loadData()
          break

        case 'sample_detections':
          const existingIdx = sampleDetectionsList.value.findIndex((f) => f.frameIdx === data.frame_idx)
          const newFrame = {
            frameIdx: data.frame_idx,
            dataPath: data.data_path,
            predictions: data.predictions || [],
            groundTruth: data.ground_truth || [],
          }
          if (existingIdx >= 0) {
            sampleDetectionsList.value[existingIdx] = newFrame
          } else {
            sampleDetectionsList.value.push(newFrame)
            sampleDetectionsList.value.sort((a, b) => a.frameIdx - b.frameIdx)
          }
          addLog('info', `Inspection sample received: Frame #${data.frame_idx} (${newFrame.predictions.length} detections)`)
          break
      }
    } catch {}
  }

  ws.onclose = () => {
    isForgeConnected.value = false
    addLog('error', 'Forge WebSocket disconnected. Retrying in 2s...')
    setTimeout(connectForgeWebSocket, 2000)
  }
}

onMounted(() => {
  loadData()
  connectForgeWebSocket()
})
</script>

<template>
  <div class="flex flex-col h-screen w-screen overflow-hidden font-sans antialiased bg-dark-bg text-slate-200 select-none">
    <!-- Top Navigation Header -->
    <header class="h-14 border-b border-neutral-800 bg-neutral-900/80 backdrop-blur flex items-center justify-between px-5 shrink-0 z-40">
      <div class="flex items-center gap-3">
        <div class="w-8 h-8 rounded bg-gradient-to-tr from-[#00ffcc] to-blue-600 flex items-center justify-center font-bold text-black font-mono text-sm">
          XV
        </div>
        <h1 class="text-base font-bold text-white tracking-wider flex items-center gap-2 font-mono">
          XVISION
          <span class="text-[10px] text-neutral-400 font-normal py-0.5 px-1.5 border border-neutral-800 rounded bg-black">
            FORGE_VISION
          </span>
        </h1>

        <!-- Tab Bar -->
        <nav class="ml-6 flex items-center gap-1 font-mono text-xs">
          <button
            v-for="tab in tabs"
            :key="tab.id"
            class="px-3 py-1.5 rounded transition-colors tracking-wider"
            :class="activeTab === tab.id
              ? 'bg-neon/10 text-neon border border-neon/40'
              : 'text-neutral-400 hover:text-white hover:bg-neutral-800 border border-transparent'"
            @click="activeTab = tab.id"
          >
            {{ tab.label }}
          </button>
        </nav>
      </div>

      <div class="flex items-center gap-5 text-xs font-mono">
        <div class="flex items-center gap-2">
          <div class="w-2 h-2 rounded-full transition-colors" :class="isForgeConnected ? 'bg-neon animate-pulse' : 'bg-red-500'"></div>
          <span :class="isForgeConnected ? 'text-neon' : 'text-red-400'">
            {{ isForgeConnected ? 'FORGE_WSS_ONLINE' : 'FORGE_WSS_OFFLINE' }}
          </span>
        </div>
        <div class="flex items-center gap-2">
          <div class="w-2 h-2 rounded-full transition-colors" :class="isLiveConnected ? 'bg-neon animate-pulse' : 'bg-neutral-600'"></div>
          <span :class="isLiveConnected ? 'text-neon' : 'text-neutral-500'">LIVE_WSS</span>
        </div>

        <div class="w-px h-4 bg-neutral-800"></div>

        <div class="text-neutral-400">
          {{ device.model }}<template v-if="device.vram"> · {{ device.vram }}GB</template>
        </div>
      </div>
    </header>

    <!-- Main Viewport -->
    <div class="flex-1 flex flex-col min-w-0 overflow-hidden">
      <main class="flex-1 overflow-y-auto" :class="activeTab === 'live' ? '' : 'p-6 max-w-7xl mx-auto w-full'">
        <SessionsView
          v-if="activeTab === 'sessions'"
          :sessions="sessions"
          :active-session="activeSession"
          :is-training="isTraining"
          :is-testing="isTesting"
          @select="handleSessionSelect"
          @open-create="showCreateModal = true"
        />

        <!-- v-show keeps the wizards' local state (uploads, step, form) across tab switches -->
        <TrainingView
          v-show="activeTab === 'training'"
          :active-session="activeSession"
          :is-training="isTraining"
          :is-stopping="isStopping"
          :current-stage="currentStage"
          :current-step="currentStep"
          :current-epoch="currentEpoch"
          :logs="logs"
          @starting="handleStarting('train')"
          @stop="handleStopTask"
          @clear-logs="logs = []"
        />

        <TestingView
          v-show="activeTab === 'testing'"
          :active-session="activeSession"
          :results="testResults"
          :test-batch="testBatch"
          :is-testing="isTesting"
          :is-stopping="isStopping"
          :current-stage="currentStage"
          :error="testError"
          :sample-frames="sampleDetectionsList"
          :logs="logs"
          @starting="handleStarting('test')"
          @stop="handleStopTask"
          @clear-logs="logs = []"
          @clear-error="testError = null"
        />

        <ExportView v-if="activeTab === 'export'" :active-session="activeSession" />

        <LiveView v-if="activeTab === 'live'" />
      </main>
    </div>

    <!-- Slide-over Console Drawer -->
    <ConsoleDrawer v-model:isOpen="isConsoleOpen" :logs="logs" @clear="logs = []" />

    <!-- Console toggle (bottom-right) -->
    <button
      class="fixed bottom-5 right-5 z-40 bg-neutral-900/90 hover:bg-neutral-800 border border-neutral-700 text-neutral-300 hover:text-white font-mono text-xs px-3 py-2 rounded shadow-lg transition-colors cursor-pointer"
      @click="isConsoleOpen = !isConsoleOpen"
    >
      CONSOLE [{{ logs.length }}]
    </button>

    <!-- Modal: New Session -->
    <NewSessionModal v-if="showCreateModal" @close="showCreateModal = false" @created="handleSessionCreated" />
  </div>
</template>
