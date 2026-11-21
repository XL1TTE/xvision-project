<script setup lang="ts">
import { ref, watch, nextTick, onMounted, computed } from 'vue'
import type { SessionMetadata, EvaluationMetrics, EvalBatchEvent, LogEntry } from '../types'
import type { SampleFrameItem } from '../components/FrameInspector.vue'
import { startTesting, uploadTrainingData, listUploads } from '../services/api'
import type { UploadEntry } from '../services/api'
import FrameInspector from '../components/FrameInspector.vue'
import {
  BarChart3,
  Square,
  Loader2,
  FolderOpen,
  FileText,
  CheckCircle2,
  ArrowRight,
  ArrowLeft,
  Database,
  Tag,
  RefreshCw,
  FolderArchive,
  Terminal,
  Copy,
  Trash2,
} from 'lucide-vue-next'

const props = defineProps<{
  activeSession: SessionMetadata | null
  results: EvaluationMetrics | null
  testBatch: EvalBatchEvent | null
  isTesting: boolean
  isStopping: boolean
  currentStage: { stage: string; description: string } | null
  error?: string | null
  sampleFrames: SampleFrameItem[]
  logs: LogEntry[]
}>()

const isBusy = computed(
  () => props.isTesting || (props.currentStage !== null && props.currentStage.stage !== '')
)

const emit = defineEmits<{
  (e: 'stop'): void
  (e: 'clear-logs'): void
  (e: 'clear-error'): void
  (e: 'starting'): void
}>()

const wizardStep = ref<number>(1)

const form = ref({
  data_path: '',
  data_name: '',
  annotations_path: '',
  annotations_name: '',
  confidence_threshold: 0.5,
  batch_size: 4,
  workers: 2,
})

const isUploadingData = ref(false)
const isUploadingAnn = ref(false)
const uploadProgress = ref(0)
const dataInputRef = ref<HTMLInputElement | null>(null)
const annInputRef = ref<HTMLInputElement | null>(null)

const recentDatasets = ref<UploadEntry[]>([])
const recentAnnotations = ref<UploadEntry[]>([])

async function refreshUploads() {
  recentDatasets.value = await listUploads('datasets')
  recentAnnotations.value = await listUploads('annotations')
}

onMounted(refreshUploads)

function selectRecentUpload(entry: UploadEntry) {
  if (recentDatasets.value.some((u) => u.path === entry.path)) {
    form.value.data_path = entry.path
    form.value.data_name = entry.name
  } else if (recentAnnotations.value.some((u) => u.path === entry.path)) {
    form.value.annotations_path = entry.path
    form.value.annotations_name = entry.name
  }
  localError.value = null
}
const localError = ref<string | null>(null)
const consoleAutoScroll = ref(true)
const consoleContainerRef = ref<HTMLDivElement | null>(null)
const copied = ref(false)

async function handleUploadData(file: File) {
  isUploadingData.value = true
  uploadProgress.value = 0
  localError.value = null
  try {
    const res = await uploadTrainingData(file, 'datasets', (percent) => (uploadProgress.value = percent))
    form.value.data_path = res.path
    form.value.data_name = file.name
    refreshUploads()
  } catch (err: any) {
    localError.value = err.message || 'Dataset upload failed'
  } finally {
    isUploadingData.value = false
  }
}

async function handleUploadAnnotations(file: File) {
  isUploadingAnn.value = true
  localError.value = null
  try {
    const res = await uploadTrainingData(file, 'annotations')
    form.value.annotations_path = res.path
    form.value.annotations_name = file.name
    refreshUploads()
  } catch (err: any) {
    localError.value = err.message || 'Annotations upload failed'
  } finally {
    isUploadingAnn.value = false
  }
}

function onDataDrop(e: DragEvent) {
  const files = e.dataTransfer?.files
  if (files && files.length > 0) handleUploadData(files[0])
}

function onAnnDrop(e: DragEvent) {
  const files = e.dataTransfer?.files
  if (files && files.length > 0) handleUploadAnnotations(files[0])
}

function goToStep(step: number) {
  localError.value = null
  if (step === 2 && !form.value.data_path) {
    localError.value = 'Please upload a dataset source first.'
    return
  }
  if (step === 3 && (!form.value.data_path || !form.value.annotations_path)) {
    localError.value = 'Both the test dataset and the annotations file are required.'
    return
  }
  wizardStep.value = step
}

async function handleStart() {
  if (!props.activeSession) {
    localError.value = 'Please select an active session first.'
    return
  }
  if (!form.value.data_path || !form.value.annotations_path) {
    localError.value = 'Both the test dataset and the annotations file are required.'
    return
  }
  localError.value = null
  emit('clear-error')
  emit('starting')

  try {
    wizardStep.value = 4
    await startTesting({
      session_id: props.activeSession.session_id,
      data_path: form.value.data_path,
      annotations_path: form.value.annotations_path,
      confidence_threshold: form.value.confidence_threshold,
      batch_size: form.value.batch_size,
      workers: 2,
    })
  } catch (err: any) {
    localError.value = err.message || 'Failed to start benchmark'
  }
}

function copyConsoleLogs() {
  const text = props.logs.map((l) => `[${l.timestamp}] [${l.type}] ${l.text}`).join('\n')
  navigator.clipboard.writeText(text)
  copied.value = true
  setTimeout(() => (copied.value = false), 2000)
}
</script>

<template>
  <div class="space-y-6">
    <!-- Top Step Bar -->
    <div class="border rounded-2xl p-4 transition-colors flex flex-col sm:flex-row sm:items-center justify-between gap-4
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
      <div>
        <h2 class="text-lg font-bold text-slate-900 dark:text-white flex items-center gap-2">
          Benchmark Forge
          <span
            v-if="isTesting"
            class="text-[10px] px-2 py-0.5 rounded-full font-mono font-bold"
            :class="isStopping ? 'bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-400' : 'bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-400'"
          >
            {{ isStopping ? 'INTERRUPTING...' : 'EVALUATION ACTIVE' }}
          </span>
        </h2>
        <p class="text-xs text-slate-500 dark:text-slate-400">
          Metric scorecard, detection samples and frame inspection
        </p>
      </div>

      <div class="flex items-center gap-1.5 p-1 rounded-xl border bg-slate-100 border-slate-200 dark:bg-slate-900 dark:border-slate-800">
        <button
          @click="goToStep(1)"
          :disabled="isTesting"
          class="px-3 py-1.5 rounded-lg text-xs font-semibold font-mono transition flex items-center gap-1.5 cursor-pointer"
          :class="wizardStep === 1
            ? 'bg-blue-600 text-white shadow-sm'
            : (form.data_path ? 'text-emerald-600 dark:text-emerald-400 hover:bg-slate-200 dark:hover:bg-slate-800' : 'text-slate-400')"
        >
          <CheckCircle2 v-if="form.data_path" class="w-3.5 h-3.5" />
          <Database v-else class="w-3.5 h-3.5" />
          <span>1. Dataset</span>
        </button>

        <button
          @click="goToStep(2)"
          :disabled="isTesting || !form.data_path"
          class="px-3 py-1.5 rounded-lg text-xs font-semibold font-mono transition flex items-center gap-1.5"
          :class="wizardStep === 2
            ? 'bg-blue-600 text-white shadow-sm'
            : (form.annotations_path ? 'text-emerald-600 dark:text-emerald-400 hover:bg-slate-200 dark:hover:bg-slate-800' : 'text-slate-400')"
        >
          <CheckCircle2 v-if="form.annotations_path" class="w-3.5 h-3.5" />
          <Tag v-else class="w-3.5 h-3.5" />
          <span>2. Annotations</span>
        </button>

        <button
          @click="goToStep(3)"
          :disabled="isTesting || !form.data_path || !form.annotations_path"
          class="px-3 py-1.5 rounded-lg text-xs font-semibold font-mono transition flex items-center gap-1.5 cursor-pointer"
          :class="wizardStep === 3 ? 'bg-blue-600 text-white shadow-sm' : 'text-slate-400 hover:bg-slate-200 dark:hover:bg-slate-800'"
        >
          <RefreshCw class="w-3.5 h-3.5" />
          <span>3. Parameters</span>
        </button>

        <button
          @click="wizardStep = 4"
          class="px-3 py-1.5 rounded-lg text-xs font-semibold font-mono transition flex items-center gap-1.5 cursor-pointer"
          :class="wizardStep === 4 ? 'bg-blue-600 text-white shadow-sm' : 'text-slate-400 hover:bg-slate-200 dark:hover:bg-slate-800'"
        >
          <Terminal class="w-3.5 h-3.5" />
          <span>4. Results</span>
        </button>
      </div>
    </div>

    <!-- Error Banner -->
    <div v-if="localError" class="p-3 bg-rose-50 border border-rose-200 text-rose-700 dark:bg-rose-950/60 dark:border-rose-800 dark:text-rose-300 rounded-xl text-xs flex items-center justify-between">
      <span>{{ localError }}</span>
      <button @click="localError = null" class="text-rose-500 font-bold ml-2">&#10005;</button>
    </div>

    <!-- STEP 1: dataset upload -->
    <div v-if="wizardStep === 1" class="border rounded-2xl p-8 space-y-6 shadow-sm transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border max-w-3xl mx-auto">
      <div class="text-center space-y-1">
        <h3 class="text-base font-bold text-slate-900 dark:text-white">Step 1: Upload Test Dataset</h3>
        <p class="text-xs text-slate-500 dark:text-slate-400">
          Provide a video file (.mp4/.avi/.mov/.mkv) or a compressed archive (.zip)
        </p>
      </div>

      <div
        @dragover.prevent
        @dragleave.prevent
        @drop.prevent="onDataDrop"
        class="border-2 border-dashed rounded-2xl p-10 text-center transition-all cursor-pointer flex flex-col items-center justify-center space-y-3"
        :class="isUploadingData
          ? 'border-blue-500 bg-blue-50/50 dark:bg-blue-950/30'
          : 'border-slate-300 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-950/40 hover:border-blue-400'"
        @click="dataInputRef?.click()"
      >
        <div class="w-12 h-12 rounded-2xl bg-blue-600/10 text-blue-600 dark:text-blue-400 flex items-center justify-center">
          <FolderArchive class="w-6 h-6" />
        </div>
        <div v-if="isUploadingData" class="w-64">
          <p class="text-sm font-semibold text-slate-800 dark:text-slate-200 mb-2">
            Uploading... {{ uploadProgress }}%
          </p>
          <div class="w-full rounded-full h-1.5 overflow-hidden bg-slate-800">
            <div class="bg-blue-500 h-full rounded-full transition-all" :style="{ width: `${uploadProgress}%` }"></div>
          </div>
        </div>
        <div v-else>
          <p class="text-sm font-semibold text-slate-800 dark:text-slate-200">
            Drag & Drop test video or archive here
          </p>
          <p class="text-xs text-slate-400 mt-1">or click to choose a file (up to 2 GB)</p>
        </div>
      </div>
      <input
        ref="dataInputRef"
        type="file"
        accept=".mp4,.avi,.mov,.mkv,.zip,.tar,.gz"
        class="hidden"
        @change="(e: Event) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) handleUploadData(f); (e.target as HTMLInputElement).value = '' }"
      />

      <div v-if="recentDatasets.length > 0" class="space-y-1.5">
        <label class="block text-xs font-medium text-slate-600 dark:text-slate-400">Previously uploaded datasets:</label>
        <div class="border rounded-xl overflow-hidden bg-slate-950 dark:border-slate-800 max-h-40 overflow-y-auto">
          <button
            v-for="u in recentDatasets"
            :key="u.path"
            type="button"
            class="w-full text-left px-4 py-2 text-xs font-mono flex items-center justify-between transition-colors cursor-pointer"
            :class="form.data_path === u.path ? 'bg-blue-950/40 text-emerald-400' : 'text-slate-300 hover:bg-slate-800/60'"
            @click="selectRecentUpload(u)"
          >
            <span class="truncate">{{ u.name }}</span>
            <span class="text-[10px] text-slate-500 shrink-0 ml-2">{{ (u.size / (1024 * 1024)).toFixed(1) }} MB</span>
          </button>
        </div>
      </div>

      <div v-if="form.data_path" class="p-3 rounded-xl border bg-slate-50 border-slate-200 dark:bg-slate-900 dark:border-slate-800 flex items-center justify-between text-xs">
        <div class="flex items-center gap-2 truncate">
          <CheckCircle2 class="w-4 h-4 text-emerald-500 shrink-0" />
          <span class="font-mono text-emerald-600 dark:text-emerald-400 font-bold">{{ form.data_name }}</span>
        </div>
        <button type="button" @click="form.data_path = ''; form.data_name = ''" class="text-slate-400 hover:text-rose-500 ml-2">&#10005;</button>
      </div>

      <div class="pt-4 flex justify-end">
        <button
          @click="goToStep(2)"
          :disabled="!form.data_path"
          class="px-6 py-2.5 rounded-xl text-xs font-bold transition flex items-center gap-2 cursor-pointer
            bg-blue-600 hover:bg-blue-500 text-white shadow-md shadow-blue-600/20 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <span>Continue to Annotations</span>
          <ArrowRight class="w-4 h-4" />
        </button>
      </div>
    </div>

    <!-- STEP 2: annotations upload -->
    <div v-if="wizardStep === 2" class="border rounded-2xl p-8 space-y-6 shadow-sm transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border max-w-3xl mx-auto">
      <div class="text-center space-y-1">
        <h3 class="text-base font-bold text-slate-900 dark:text-white">Step 2: Upload Annotations File</h3>
        <p class="text-xs text-slate-500 dark:text-slate-400">
          Provide ground truth labels in MS-COCO JSON or MOT Challenge TXT format
        </p>
      </div>

      <div
        @dragover.prevent
        @dragleave.prevent
        @drop.prevent="onAnnDrop"
        class="border-2 border-dashed rounded-2xl p-10 text-center transition-all cursor-pointer flex flex-col items-center justify-center space-y-3"
        :class="isUploadingAnn
          ? 'border-indigo-500 bg-indigo-50/50 dark:bg-indigo-950/30'
          : 'border-slate-300 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-950/40 hover:border-indigo-400'"
        @click="annInputRef?.click()"
      >
        <div class="w-12 h-12 rounded-2xl bg-indigo-600/10 text-indigo-600 dark:text-indigo-400 flex items-center justify-center">
          <FileText class="w-6 h-6" />
        </div>
        <div v-if="isUploadingAnn">
          <p class="text-sm font-semibold text-slate-800 dark:text-slate-200">Uploading...</p>
        </div>
        <div v-else>
          <p class="text-sm font-semibold text-slate-800 dark:text-slate-200">
            Drag & Drop annotations file here
          </p>
          <p class="text-xs text-slate-400 mt-1">Accepts *.json (COCO) or *.txt (MOT Challenge)</p>
        </div>
      </div>
      <input
        ref="annInputRef"
        type="file"
        accept=".json,.txt,.csv"
        class="hidden"
        @change="(e: Event) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) handleUploadAnnotations(f); (e.target as HTMLInputElement).value = '' }"
      />

      <div v-if="recentAnnotations.length > 0" class="space-y-1.5">
        <label class="block text-xs font-medium text-slate-600 dark:text-slate-400">Previously uploaded annotations:</label>
        <div class="border rounded-xl overflow-hidden bg-slate-950 dark:border-slate-800 max-h-40 overflow-y-auto">
          <button
            v-for="u in recentAnnotations"
            :key="u.path"
            type="button"
            class="w-full text-left px-4 py-2 text-xs font-mono flex items-center justify-between transition-colors cursor-pointer"
            :class="form.annotations_path === u.path ? 'bg-indigo-950/40 text-emerald-400' : 'text-slate-300 hover:bg-slate-800/60'"
            @click="selectRecentUpload(u)"
          >
            <span class="truncate">{{ u.name }}</span>
            <span class="text-[10px] text-slate-500 shrink-0 ml-2">{{ (u.size / 1024).toFixed(1) }} KB</span>
          </button>
        </div>
      </div>

      <div v-if="form.annotations_path" class="p-3 rounded-xl border bg-slate-50 border-slate-200 dark:bg-slate-900 dark:border-slate-800 flex items-center justify-between text-xs">
        <div class="flex items-center gap-2 truncate">
          <CheckCircle2 class="w-4 h-4 text-emerald-500 shrink-0" />
          <span class="font-mono text-emerald-600 dark:text-emerald-400 font-bold">{{ form.annotations_name }}</span>
        </div>
        <button type="button" @click="form.annotations_path = ''; form.annotations_name = ''" class="text-slate-400 hover:text-rose-500 ml-2">&#10005;</button>
      </div>

      <div class="pt-4 flex justify-between">
        <button
          @click="goToStep(1)"
          class="px-4 py-2.5 rounded-xl text-xs font-semibold border transition flex items-center gap-1.5 cursor-pointer
            bg-slate-100 hover:bg-slate-200 text-slate-700 border-slate-200
            dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-300 dark:border-slate-700"
        >
          <ArrowLeft class="w-4 h-4" />
          <span>Back to Dataset</span>
        </button>

        <button
          @click="goToStep(3)"
          :disabled="!form.annotations_path"
          class="px-6 py-2.5 rounded-xl text-xs font-bold transition flex items-center gap-2 cursor-pointer
            bg-blue-600 hover:bg-blue-500 text-white shadow-md shadow-blue-600/20 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <span>Configure Parameters</span>
          <ArrowRight class="w-4 h-4" />
        </button>
      </div>
    </div>

    <!-- STEP 3: parameters -->
    <div v-if="wizardStep === 3" class="border rounded-2xl p-8 space-y-6 shadow-sm transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border max-w-3xl mx-auto">
      <div class="text-center space-y-1">
        <h3 class="text-base font-bold text-slate-900 dark:text-white">Step 3: Evaluation Parameters & Launch</h3>
        <p class="text-xs text-slate-500 dark:text-slate-400">
          Configure the detection confidence and batch throughput
        </p>
      </div>

      <div class="p-4 rounded-xl border bg-slate-50 border-slate-200 dark:bg-slate-950 dark:border-slate-800 text-xs space-y-2">
        <div class="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Pipeline Inputs Recap:</div>
        <div class="flex items-center justify-between text-slate-700 dark:text-slate-300 font-mono text-[11px]">
          <span class="truncate max-w-md">Dataset: <strong>{{ form.data_name }}</strong></span>
          <span class="text-emerald-500 font-bold">&#10003; Ready</span>
        </div>
        <div class="flex items-center justify-between text-slate-700 dark:text-slate-300 font-mono text-[11px]">
          <span class="truncate max-w-md">Labels: <strong>{{ form.annotations_name }}</strong></span>
          <span class="text-emerald-500 font-bold">&#10003; Ready</span>
        </div>
      </div>

      <div class="grid grid-cols-2 gap-4">
        <div>
          <label class="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">Confidence Threshold:</label>
          <input
            v-model.number="form.confidence_threshold"
            type="number"
            step="0.05"
            min="0.01"
            max="0.95"
            class="w-full border rounded-xl px-3 py-2 text-xs font-mono bg-slate-50 border-slate-200 text-slate-800 dark:bg-slate-950 dark:border-slate-800 dark:text-slate-200"
          />
        </div>

        <div>
          <label class="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">Batch Size:</label>
          <input
            v-model.number="form.batch_size"
            type="number"
            min="1"
            class="w-full border rounded-xl px-3 py-2 text-xs font-mono bg-slate-50 border-slate-200 text-slate-800 dark:bg-slate-950 dark:border-slate-800 dark:text-slate-200"
          />
        </div>
      </div>

      <div class="pt-4 flex justify-between">
        <button
          @click="goToStep(2)"
          class="px-4 py-2.5 rounded-xl text-xs font-semibold border transition flex items-center gap-1.5 cursor-pointer
            bg-slate-100 hover:bg-slate-200 text-slate-700 border-slate-200
            dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-300 dark:border-slate-700"
        >
          <ArrowLeft class="w-4 h-4" />
          <span>Back to Annotations</span>
        </button>

        <button
          @click="handleStart"
          :disabled="!activeSession"
          class="px-8 py-2.5 rounded-xl text-xs font-bold transition flex items-center gap-2 cursor-pointer
            bg-blue-600 hover:bg-blue-500 text-white shadow-lg shadow-blue-600/30 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <BarChart3 class="w-4 h-4" />
          <span>Launch Benchmark Pipeline</span>
        </button>
      </div>
    </div>

    <!-- STEP 4: results (unchanged content, rendered below when active) -->
    <template v-if="wizardStep === 4">
      <!-- Top Action Strip -->
      <div class="flex items-center justify-between border rounded-2xl p-4
        bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
        <div class="flex items-center gap-3">
          <div
            class="w-3 h-3 rounded-full shrink-0"
            :class="isTesting ? (isStopping ? 'bg-amber-500 animate-pulse' : 'bg-emerald-500 shadow-[0_0_8px_#10b981]') : 'bg-slate-400'"
          ></div>
          <div>
            <div class="text-xs font-bold text-slate-800 dark:text-slate-100">
              {{ isTesting ? (isStopping ? 'Interrupting Evaluation...' : 'Live Evaluation') : isBusy ? 'Working: ' + (currentStage?.description || currentStage?.stage) : 'Benchmark Completed / Idle' }}
            </div>
            <div class="text-[11px] text-slate-400 font-mono">
              {{ isTesting ? 'Evaluating samples...' : isBusy ? 'Stage: ' + (currentStage?.stage || '...') : 'Ready for the next benchmark run' }}
            </div>
          </div>
        </div>

        <div class="flex items-center gap-3">
          <button
            v-if="!isTesting"
            @click="wizardStep = 1"
            class="px-3.5 py-1.5 rounded-xl text-xs font-semibold border transition flex items-center gap-1.5 cursor-pointer
              bg-slate-100 hover:bg-slate-200 text-slate-700 border-slate-200
              dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-300 dark:border-slate-700"
          >
            <RefreshCw class="w-3.5 h-3.5" />
            <span>New Benchmark Run</span>
          </button>

          <button
            v-if="isTesting"
            @click="emit('stop')"
            :disabled="isStopping"
            class="px-4 py-2 rounded-xl text-xs font-bold transition flex items-center gap-2
              bg-rose-600 hover:bg-rose-500 text-white shadow-md shadow-rose-600/25 disabled:opacity-50"
          >
            <Loader2 v-if="isStopping" class="w-4 h-4 animate-spin" />
            <Square v-else class="w-3.5 h-3.5 fill-white" />
            <span>{{ isStopping ? 'Stopping...' : 'Stop Evaluation' }}</span>
          </button>
        </div>
      </div>

      <!-- Error Banner -->
      <div v-if="error" class="p-3 bg-rose-50 border border-rose-200 text-rose-700 dark:bg-rose-950/60 dark:border-rose-800 dark:text-rose-300 rounded-xl text-xs flex items-center justify-between">
        <span>{{ error }}</span>
        <button @click="emit('clear-error')" class="text-rose-500 font-bold ml-2">&#10005;</button>
      </div>

      <!-- Scorecard -->
      <div class="grid grid-cols-2 sm:grid-cols-5 gap-4">
        <div class="border p-4 rounded-2xl shadow-sm transition-colors bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="text-xs font-medium text-slate-500">AP@0.50</div>
          <div class="text-2xl font-bold font-mono mt-2" :class="results && results.ap_50 >= 0.7 ? 'text-emerald-500' : results && results.ap_50 >= 0.4 ? 'text-amber-500' : 'text-rose-500'">
            {{ results ? (results.ap_50 * 100).toFixed(1) + '%' : '-' }}
          </div>
        </div>
        <div class="border p-4 rounded-2xl shadow-sm transition-colors bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="text-xs font-medium text-slate-500">AP@0.75</div>
          <div class="text-2xl font-bold font-mono mt-2" :class="results && results.ap_75 >= 0.7 ? 'text-emerald-500' : results && results.ap_75 >= 0.4 ? 'text-amber-500' : 'text-rose-500'">
            {{ results ? (results.ap_75 * 100).toFixed(1) + '%' : '-' }}
          </div>
        </div>
        <div class="border p-4 rounded-2xl shadow-sm transition-colors bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="text-xs font-medium text-slate-500">mAP 50:95</div>
          <div class="text-2xl font-bold font-mono mt-2" :class="results && results.map_50_95 >= 0.7 ? 'text-emerald-500' : results && results.map_50_95 >= 0.4 ? 'text-amber-500' : 'text-rose-500'">
            {{ results ? (results.map_50_95 * 100).toFixed(1) + '%' : '-' }}
          </div>
        </div>
        <div class="border p-4 rounded-2xl shadow-sm transition-colors bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="text-xs font-medium text-slate-500">Precision</div>
          <div class="text-2xl font-bold font-mono text-blue-500 mt-2">
            {{ results ? (results.precision_50 * 100).toFixed(1) + '%' : '-' }}
          </div>
        </div>
        <div class="border p-4 rounded-2xl shadow-sm transition-colors bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="text-xs font-medium text-slate-500">Recall</div>
          <div class="text-2xl font-bold font-mono text-indigo-500 mt-2">
            {{ results ? (results.recall_50 * 100).toFixed(1) + '%' : '-' }}
          </div>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <!-- Counts + Batch progress -->
        <div class="border rounded-2xl p-5 shadow-sm transition-colors space-y-4
          bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <h3 class="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">Run Telemetry</h3>

          <div class="grid grid-cols-2 gap-3 text-xs font-mono">
            <div class="bg-black/70 border border-neutral-800 p-3 rounded">
              <div class="text-[10px] text-neutral-500 mb-1">PREDICTIONS</div>
              <div class="text-xl font-bold text-neon">{{ results?.total_predictions ?? '-' }}</div>
            </div>
            <div class="bg-black/70 border border-neutral-800 p-3 rounded">
              <div class="text-[10px] text-neutral-500 mb-1">GROUND TRUTHS</div>
              <div class="text-xl font-bold text-white">{{ results?.total_ground_truths ?? '-' }}</div>
            </div>
            <div class="bg-black/70 border border-neutral-800 p-3 rounded col-span-2">
              <div class="text-[10px] text-neutral-500 mb-1">EVAL BATCH</div>
              <div class="text-sm font-bold text-neutral-300">
                {{ testBatch ? `batch ${testBatch.batch}/${testBatch.total_batches} &middot; ${testBatch.detections_found} detections &middot; ${testBatch.duration_ms.toFixed(0)}ms` : '-' }}
              </div>
            </div>
          </div>

          <!-- Console -->
          <div class="flex items-center justify-between">
            <h3 class="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 flex items-center gap-1.5">
              <Terminal class="w-4 h-4 text-blue-500" /> Engine Console
            </h3>
            <div class="flex items-center gap-2 text-xs">
              <button @click="copyConsoleLogs" class="px-2 py-1 rounded-lg text-[10px] font-medium text-slate-500 hover:text-white transition flex items-center gap-1 cursor-pointer">
                {{ copied ? 'Copied' : 'Copy' }}
              </button>
              <button @click="emit('clear-logs')" class="p-1 rounded-lg text-slate-400 hover:text-rose-400 transition cursor-pointer">
                <Trash2 class="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          <div ref="consoleContainerRef" class="h-60 overflow-y-auto p-3 rounded-xl font-mono text-[11px] leading-relaxed space-y-1.5 bg-slate-950 text-slate-200 border border-slate-800">
            <div v-for="log in logs" :key="log.id" class="flex items-start space-x-2">
              <span class="text-slate-500 shrink-0 text-[10px]">[{{ log.timestamp }}]</span>
              <span class="break-all" :class="log.type === 'error' ? 'text-rose-400' : log.type === 'warn' ? 'text-amber-400' : 'text-slate-300'">
                {{ log.text }}
              </span>
            </div>
            <div v-if="logs.length === 0" class="text-slate-600 italic py-6 text-center text-xs">
              Waiting for evaluation events...
            </div>
          </div>
        </div>

        <!-- Frame Inspector -->
        <div class="border rounded-2xl p-5 shadow-sm transition-colors
          bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <h3 class="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 mb-3">Frame Inspector</h3>
          <FrameInspector :frames="sampleFrames" />
        </div>
      </div>
    </template>
  </div>
</template>
