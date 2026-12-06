<script setup lang="ts">
import { ref, computed, watch, nextTick, onMounted } from 'vue'
import type { SessionMetadata, StepEndEvent, EpochStartEvent, LogEntry } from '../types'
import { startTraining, uploadTrainingData, listUploads } from '../services/api'
import type { UploadEntry } from '../services/api'
import LossChart from '../components/LossChart.vue'
import {
  Play,
  Square,
  Loader2,
  FolderArchive,
  FileText,
  Cpu,
  Clock,
  Activity,
  BarChart2,
  CheckCircle2,
  ArrowRight,
  ArrowLeft,
  Database,
  Tag,
  RefreshCw,
  SlidersHorizontal,
  Terminal,
  Trash2,
  Copy,
  Upload,
} from 'lucide-vue-next'

const props = defineProps<{
  activeSession: SessionMetadata | null
  isTraining: boolean
  isStopping: boolean
  currentStage: { stage: string; description: string } | null
  currentStep: StepEndEvent | null
  currentEpoch: EpochStartEvent | null
  logs: LogEntry[]
}>()

const emit = defineEmits<{
  (e: 'stop'): void
  (e: 'clear-logs'): void
  (e: 'starting'): void
}>()

// Wizard Steps: 1: Dataset, 2: Annotations, 3: Hyperparameters, 4: Live Execution
const wizardStep = ref<number>(1)

const form = ref({
  data_path: '',
  data_name: '',
  annotations_path: '',
  annotations_name: '',
  epochs: 5,
  batch_size: 4,
  lr: 0.001,
  workers: 2,
  resume: false,
})

const isUploadingData = ref(false)
const isUploadingAnn = ref(false)
const uploadProgress = ref(0)
const localError = ref<string | null>(null)
const consoleAutoScroll = ref(true)
const consoleContainerRef = ref<HTMLDivElement | null>(null)
const copied = ref(false)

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

// Continuing loads weights with a fresh optimizer/schedule — a lower LR avoids
// the temporary loss bump of a full-speed restart.
watch(
  () => form.value.resume,
  (resume) => {
    if (resume && form.value.lr > 0.001) form.value.lr = 0.001
  },
)

watch(
  () => props.isTraining,
  (training) => {
    if (training) {
      wizardStep.value = 4
    }
  },
  { immediate: true }
)

watch(
  () => props.logs.length,
  () => {
    if (consoleAutoScroll.value && wizardStep.value === 4) {
      nextTick(() => {
        if (consoleContainerRef.value) {
          consoleContainerRef.value.scrollTop = consoleContainerRef.value.scrollHeight
        }
      })
    }
  }
)

async function handleUploadData(file: File) {
  isUploadingData.value = true
  uploadProgress.value = 0
  localError.value = null
  try {
    const res = await uploadTrainingData(file, 'datasets', (p) => (uploadProgress.value = p))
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
    localError.value = 'Both the dataset and the annotations file are required.'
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
    localError.value = 'Both the dataset and the annotations file are required.'
    return
  }
  localError.value = null

  // optimistic reset: the run's own events drive the UI from here on
  emit('starting')

  try {
    wizardStep.value = 4
    await startTraining({
      session_id: props.activeSession.session_id,
      data_path: form.value.data_path,
      annotations_path: form.value.annotations_path,
      epochs: form.value.epochs,
      batch_size: form.value.batch_size,
      learning_rate: form.value.lr,
      resume: form.value.resume,
      workers: 2,
    })
  } catch (err: any) {
    localError.value = err.message || 'Failed to start training'
  }
}

function copyConsoleLogs() {
  const text = props.logs.map((l) => `[${l.timestamp}] [${l.type}] ${l.text}`).join('\n')
  navigator.clipboard.writeText(text)
  copied.value = true
  setTimeout(() => (copied.value = false), 2000)
}

const progressPercent = computed(() => {
  if (!props.currentStep) return 0
  const total = props.currentStep.total_epochs * props.currentStep.total_batches
  if (total === 0) return 0
  const completed = (props.currentStep.epoch - 1) * props.currentStep.total_batches + props.currentStep.batch
  return Math.min(100, Math.round((completed / total) * 100))
})
</script>

<template>
  <div class="space-y-6">
    <!-- Top Step Bar / Breadcrumbs -->
    <div class="border rounded-2xl p-4 transition-colors flex flex-col sm:flex-row sm:items-center justify-between gap-4
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
      <div>
        <h2 class="text-lg font-bold text-slate-900 dark:text-white flex items-center gap-2">
          Model Training Forge
          <span
            v-if="isTraining"
            class="text-[10px] px-2 py-0.5 rounded-full font-mono font-bold"
            :class="isStopping ? 'bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-400' : 'bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-400'"
          >
            {{ isStopping ? 'INTERRUPTING...' : 'TRAINING ACTIVE' }}
          </span>
        </h2>
        <p class="text-xs text-slate-500 dark:text-slate-400">
          Step-by-step dataset ingestion, annotation linkage, and real-time model execution
        </p>
      </div>

      <!-- Interactive Step Selector Stepper -->
      <div class="flex items-center gap-1.5 p-1 rounded-xl border bg-slate-100 border-slate-200 dark:bg-slate-900 dark:border-slate-800">
        <button
          @click="goToStep(1)"
          :disabled="isTraining"
          class="px-3 py-1.5 rounded-lg text-xs font-semibold font-mono transition flex items-center gap-1.5"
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
          :disabled="isTraining || !form.data_path"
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
          :disabled="isTraining || !form.data_path || !form.annotations_path"
          class="px-3 py-1.5 rounded-lg text-xs font-semibold font-mono transition flex items-center gap-1.5"
          :class="wizardStep === 3
            ? 'bg-blue-600 text-white shadow-sm'
            : 'text-slate-400 hover:bg-slate-200 dark:hover:bg-slate-800'"
        >
          <SlidersHorizontal class="w-3.5 h-3.5" />
          <span>3. Parameters</span>
        </button>

        <button
          @click="wizardStep = 4"
          class="px-3 py-1.5 rounded-lg text-xs font-semibold font-mono transition flex items-center gap-1.5"
          :class="wizardStep === 4
            ? 'bg-blue-600 text-white shadow-sm'
            : 'text-slate-400 hover:bg-slate-200 dark:hover:bg-slate-800'"
        >
          <Activity class="w-3.5 h-3.5" />
          <span>4. Live Monitor</span>
        </button>
      </div>
    </div>

    <!-- Error Banner -->
    <div v-if="localError" class="p-3 bg-rose-50 border border-rose-200 text-rose-700 dark:bg-rose-950/60 dark:border-rose-800 dark:text-rose-300 rounded-xl text-xs flex items-center justify-between">
      <span>{{ localError }}</span>
      <button @click="localError = null" class="text-rose-500 font-bold ml-2">✕</button>
    </div>

    <!-- ======================================================== -->
    <!-- STEP 1: INTERACTIVE DATASET DROPZONE / LOAD             -->
    <!-- ======================================================== -->
    <div v-if="wizardStep === 1" class="border rounded-2xl p-8 space-y-6 shadow-sm transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border max-w-3xl mx-auto">
      <div class="text-center space-y-1">
        <h3 class="text-base font-bold text-slate-900 dark:text-white">Step 1: Select Training Dataset</h3>
        <p class="text-xs text-slate-500 dark:text-slate-400">
          Provide raw images directory, video file (.mp4/.avi), or compressed archive (.zip)
        </p>
      </div>

            <div class="text-center space-y-1">
        <h3 class="text-base font-bold text-slate-900 dark:text-white">Step 1: Upload Training Dataset</h3>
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
            Drag & Drop dataset video or archive here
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

      <!-- Next Step Button -->
      <div class="pt-4 flex justify-end">
        <button
          @click="goToStep(2)"
          :disabled="!form.data_path"
          class="px-6 py-2.5 rounded-xl text-xs font-bold transition flex items-center gap-2
            bg-blue-600 hover:bg-blue-500 text-white shadow-md shadow-blue-600/20 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <span>Continue to Annotations</span>
          <ArrowRight class="w-4 h-4" />
        </button>
      </div>
    </div>

    <!-- ======================================================== -->
    <!-- STEP 2: INTERACTIVE ANNOTATIONS DROPZONE / LOAD          -->
    <!-- ======================================================== -->
    <div v-if="wizardStep === 2" class="border rounded-2xl p-8 space-y-6 shadow-sm transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border max-w-3xl mx-auto">
      <div class="text-center space-y-1">
        <h3 class="text-base font-bold text-slate-900 dark:text-white">Step 2: Link Annotations File</h3>
        <p class="text-xs text-slate-500 dark:text-slate-400">
          Provide ground truth labels in MS-COCO JSON or MOT Challenge TXT format
        </p>
      </div>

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

      <!-- Buttons: Back / Next -->
      <div class="pt-4 flex justify-between">
        <button
          @click="goToStep(1)"
          class="px-4 py-2.5 rounded-xl text-xs font-semibold border transition flex items-center gap-1.5
            bg-slate-100 hover:bg-slate-200 text-slate-700 border-slate-200
            dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-300 dark:border-slate-700"
        >
          <ArrowLeft class="w-4 h-4" />
          <span>Back to Dataset</span>
        </button>

        <button
          @click="goToStep(3)"
          :disabled="!form.annotations_path"
          class="px-6 py-2.5 rounded-xl text-xs font-bold transition flex items-center gap-2
            bg-blue-600 hover:bg-blue-500 text-white shadow-md shadow-blue-600/20 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <span>Configure Parameters</span>
          <ArrowRight class="w-4 h-4" />
        </button>
      </div>
    </div>

    <!-- ======================================================== -->
    <!-- STEP 3: HYPERPARAMETERS & LAUNCH CONFIGURATION          -->
    <!-- ======================================================== -->
    <div v-if="wizardStep === 3" class="border rounded-2xl p-8 space-y-6 shadow-sm transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border max-w-3xl mx-auto">
      <div class="text-center space-y-1">
        <h3 class="text-base font-bold text-slate-900 dark:text-white">Step 3: Training Parameters & Launch</h3>
        <p class="text-xs text-slate-500 dark:text-slate-400">
          Configure mini-batch collation, learning rate, and hardware workers
        </p>
      </div>

      <!-- Ingestion Summary Recap Card -->
      <div class="p-4 rounded-xl border bg-slate-50 border-slate-200 dark:bg-slate-950 dark:border-slate-800 text-xs space-y-2">
        <div class="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Pipeline Inputs Recap:</div>
        <div class="flex items-center justify-between text-slate-700 dark:text-slate-300 font-mono text-[11px]">
          <span class="truncate max-w-md">Dataset: <strong>{{ form.data_name }}</strong></span>
          <span class="text-emerald-500 font-bold">✓ Ready</span>
        </div>
        <div class="flex items-center justify-between text-slate-700 dark:text-slate-300 font-mono text-[11px]">
          <span class="truncate max-w-md">Labels: <strong>{{ form.annotations_name }}</strong></span>
          <span class="text-emerald-500 font-bold">✓ Ready</span>
        </div>
      </div>

      <!-- Parameter Inputs -->
      <div class="grid grid-cols-3 gap-4">
        <div>
          <label class="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">Epochs:</label>
          <input
            v-model.number="form.epochs"
            type="number"
            min="1"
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

        <div>
          <label class="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">Learning Rate:</label>
          <input
            v-model.number="form.lr"
            type="number"
            step="0.0001"
            class="w-full border rounded-xl px-3 py-2 text-xs font-mono bg-slate-50 border-slate-200 text-slate-800 dark:bg-slate-950 dark:border-slate-800 dark:text-slate-200"
          />
        </div>
      </div>

      <!-- Resume from latest checkpoint checkbox -->
      <div class="flex items-center gap-2 pt-1">
        <input
          v-model="form.resume"
          type="checkbox"
          id="train-resume"
          class="rounded text-blue-600 focus:ring-0"
        />
        <label for="train-resume" class="text-xs text-slate-600 dark:text-slate-400 cursor-pointer">
          Fine-tune from the latest checkpoint (.pt) with a fresh optimizer; LR is capped at 0.001 and warmup is shortened
        </label>
      </div>

      <!-- Action Buttons -->
      <div class="pt-4 flex justify-between">
        <button
          @click="goToStep(2)"
          class="px-4 py-2.5 rounded-xl text-xs font-semibold border transition flex items-center gap-1.5
            bg-slate-100 hover:bg-slate-200 text-slate-700 border-slate-200
            dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-300 dark:border-slate-700"
        >
          <ArrowLeft class="w-4 h-4" />
          <span>Back to Annotations</span>
        </button>

        <button
          @click="handleStart"
          :disabled="!activeSession"
          class="px-8 py-2.5 rounded-xl text-xs font-bold transition flex items-center gap-2
            bg-blue-600 hover:bg-blue-500 text-white shadow-lg shadow-blue-600/30 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <Play class="w-4 h-4 fill-white" />
          <span>Launch Training Pipeline</span>
        </button>
      </div>
    </div>

    <!-- ======================================================== -->
    <!-- STEP 4: LIVE MONITOR & INLINE CONSOLE (EXACT DESIGN)     -->
    <!-- ======================================================== -->
    <div v-if="wizardStep === 4" class="space-y-6">
      <!-- Top Action Strip: Status, Reconfigure, Stop -->
      <div class="flex items-center justify-between border rounded-2xl p-4
        bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
        <div class="flex items-center gap-3">
          <div
            class="w-3 h-3 rounded-full shrink-0"
            :class="isTraining
              ? (isStopping ? 'bg-amber-500 animate-pulse' : 'bg-emerald-500 shadow-[0_0_8px_#10b981]')
              : 'bg-slate-400'"
          ></div>
          <div>
            <div class="text-xs font-bold text-slate-800 dark:text-slate-100">
              {{ isTraining ? (isStopping ? 'Interrupting & Saving Safety Checkpoint...' : 'Live Model Training') : 'Pipeline Completed / Idle' }}
            </div>
            <div class="text-[11px] text-slate-400 font-mono">
              {{ currentStage ? currentStage.description : 'Worker process ready' }}
            </div>
          </div>
        </div>

        <div class="flex items-center gap-3">
          <!-- Reconfigure Button (when not training) -->
          <button
            v-if="!isTraining"
            @click="wizardStep = 1"
            class="px-3.5 py-1.5 rounded-xl text-xs font-semibold border transition flex items-center gap-1.5
              bg-slate-100 hover:bg-slate-200 text-slate-700 border-slate-200
              dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-300 dark:border-slate-700"
          >
            <RefreshCw class="w-3.5 h-3.5" />
            <span>Reconfigure Run</span>
          </button>

          <!-- Stop Button -->
          <button
            v-if="isTraining"
            @click="emit('stop')"
            :disabled="isStopping"
            class="px-4 py-2 rounded-xl text-xs font-bold transition flex items-center gap-2
              bg-rose-600 hover:bg-rose-500 text-white shadow-md shadow-rose-600/25 disabled:opacity-50"
          >
            <Loader2 v-if="isStopping" class="w-4 h-4 animate-spin" />
            <Square v-else class="w-3.5 h-3.5 fill-white" />
            <span>{{ isStopping ? 'Stopping...' : 'Stop & Save Checkpoint' }}</span>
          </button>
        </div>
      </div>

      <!-- KPI Metrics Row Matching Image Design -->
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <!-- Metric 1: Loss -->
        <div class="border p-4 rounded-2xl shadow-sm transition-colors
          bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="flex items-center justify-between text-slate-500 text-xs font-medium">
            <span>Total Loss</span>
            <Activity class="w-4 h-4 text-blue-500" />
          </div>
          <div class="text-2xl font-bold font-mono text-amber-500 mt-2">
            {{ currentStep ? currentStep.loss.toFixed(4) : (activeSession?.last_loss ? activeSession.last_loss.toFixed(4) : '—') }}
          </div>
          <div v-if="currentStep?.loss_breakdown" class="text-[11px] text-slate-400 mt-1 truncate font-mono">
            box: {{ currentStep.loss_breakdown['box_loss']?.toFixed(3) ?? '—' }} · cls: {{ currentStep.loss_breakdown['cls_loss']?.toFixed(3) ?? '—' }} · dfl: {{ currentStep.loss_breakdown['dfl_loss']?.toFixed(3) ?? '—' }}
          </div>
          <div v-else class="text-[11px] text-slate-400 mt-1">
            Convergence Target
          </div>
        </div>

        <!-- Metric 2: VRAM -->
        <div class="border p-4 rounded-2xl shadow-sm transition-colors
          bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="flex items-center justify-between text-slate-500 text-xs font-medium">
            <span>GPU Memory</span>
            <Cpu class="w-4 h-4 text-emerald-500" />
          </div>
          <div class="text-2xl font-bold font-mono text-emerald-500 mt-2">
            {{ currentStep?.gpu_memory_allocated_mb ? `${currentStep.gpu_memory_allocated_mb.toFixed(0)} MB` : 'N/A' }}
          </div>
          <div class="text-[11px] text-slate-400 mt-1">
            Reserved: {{ currentStep?.gpu_memory_reserved_mb ? `${currentStep.gpu_memory_reserved_mb.toFixed(0)} MB` : '—' }}
          </div>
        </div>

        <!-- Metric 3: Latency -->
        <div class="border p-4 rounded-2xl shadow-sm transition-colors
          bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="flex items-center justify-between text-slate-500 text-xs font-medium">
            <span>Step Latency</span>
            <Clock class="w-4 h-4 text-indigo-500" />
          </div>
          <div class="text-2xl font-bold font-mono text-indigo-500 mt-2">
            {{ currentStep ? `${currentStep.step_duration_ms.toFixed(0)} ms` : '—' }}
          </div>
          <div class="text-[11px] text-slate-400 mt-1">
            Per Mini-Batch
          </div>
        </div>

        <!-- Metric 4: Progress -->
        <div class="border p-4 rounded-2xl shadow-sm transition-colors
          bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="flex items-center justify-between text-slate-500 text-xs font-medium">
            <span>Epoch Iteration</span>
            <BarChart2 class="w-4 h-4 text-cyan-500" />
          </div>
          <div class="text-2xl font-bold font-mono text-cyan-500 mt-2">
            {{ currentStep ? `${currentStep.epoch} / ${currentStep.total_epochs}` : '—' }}
          </div>
          <div class="text-[11px] text-slate-400 mt-1">
            Batch {{ currentStep?.batch ?? 0 }} / {{ currentStep?.total_batches ?? 0 }}
            <span v-if="currentStep" class="ml-1">· LR {{ currentStep.lr.toExponential(2) }}</span>
          </div>
        </div>
      </div>

      <!-- Main Dual Grid: Loss Chart + Live Console with Logs (Matching Design Image) -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <!-- Left: Real-time Multi-Series Loss Curve -->
        <div class="border rounded-2xl p-5 shadow-sm transition-colors flex flex-col justify-between space-y-4
          bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <div class="flex items-center justify-between border-b pb-2.5 border-light-border dark:border-dark-border">
            <h3 class="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
              Loss Convergence History
            </h3>
            <span class="text-xs font-mono font-bold text-blue-600 dark:text-blue-400">
              {{ progressPercent }}% Total Progress
            </span>
          </div>

          <!-- Progress Bar Indicator -->
          <div class="w-full rounded-full h-2 overflow-hidden border bg-slate-200 border-slate-300 dark:bg-slate-950 dark:border-slate-800">
            <div
              class="bg-blue-600 dark:bg-blue-500 h-full rounded-full transition-all duration-200 shadow-[0_0_8px_#3b82f6]"
              :style="{ width: `${progressPercent}%` }"
            ></div>
          </div>

          <!-- The Loss Chart -->
          <LossChart
            :latest-loss="currentStep ? currentStep.loss : null"
            :loss-breakdown="currentStep ? currentStep.loss_breakdown : null"
          />
        </div>

        <!-- Right: Inline Live Console Logs (Exact View From Design Image) -->
        <div class="border rounded-2xl p-5 shadow-sm transition-colors flex flex-col justify-between space-y-3
          bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
          <!-- Console Header -->
          <div class="flex items-center justify-between border-b pb-2.5 border-light-border dark:border-dark-border">
            <div class="flex items-center space-x-2">
              <Terminal class="w-4 h-4 text-blue-500" />
              <h3 class="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
                Live Engine Console Logs
              </h3>
              <span class="text-[10px] px-1.5 py-0.2 rounded-full font-mono bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-400">
                {{ logs.length }}
              </span>
            </div>

            <!-- Console Controls -->
            <div class="flex items-center space-x-2 text-xs">
              <button
                @click="copyConsoleLogs"
                class="px-2 py-1 rounded-lg text-[10px] font-medium text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-white transition flex items-center gap-1"
                title="Copy Logs"
              >
                <Copy class="w-3 h-3" />
                <span>{{ copied ? 'Copied' : 'Copy' }}</span>
              </button>

              <button
                @click="emit('clear-logs')"
                class="p-1 rounded-lg text-slate-400 hover:text-rose-600 dark:hover:text-rose-400 transition"
                title="Clear Logs"
              >
                <Trash2 class="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          <!-- Scrollable Log Box -->
          <div
            ref="consoleContainerRef"
            class="h-72 overflow-y-auto p-3.5 rounded-xl font-mono text-[11px] leading-relaxed space-y-1.5 select-text
              bg-slate-950 text-slate-200 border border-slate-800"
          >
            <div v-for="log in logs" :key="log.id" class="flex items-start space-x-2">
              <span class="text-slate-500 shrink-0 text-[10px]">[{{ log.timestamp }}]</span>

              <span
                class="px-1.5 py-0.2 rounded text-[9px] uppercase font-bold shrink-0 tracking-wider font-mono"
                :class="{
                  'bg-blue-950 text-blue-400 border border-blue-800/60': log.type === 'info',
                  'bg-cyan-950 text-cyan-400 border border-cyan-800/60': log.type === 'stage',
                  'bg-amber-950 text-amber-400 border border-amber-800/60': log.type === 'train' || log.type === 'warn',
                  'bg-emerald-950 text-emerald-400 border border-emerald-800/60': log.type === 'test',
                  'bg-purple-950 text-purple-300 border border-purple-800/60': log.type === 'checkpoint',
                  'bg-rose-950 text-rose-400 border border-rose-800/60': log.type === 'error'
                }"
              >
                {{ log.type }}
              </span>

              <span
                class="break-all"
                :class="{
                  'text-slate-300': log.type === 'info',
                  'text-cyan-300': log.type === 'stage',
                  'text-amber-300': log.type === 'train',
                  'text-emerald-300': log.type === 'test',
                  'text-purple-300 font-semibold': log.type === 'checkpoint',
                  'text-amber-400 font-semibold': log.type === 'warn',
                  'text-rose-400 font-bold': log.type === 'error'
                }"
              >
                {{ log.text }}
              </span>
            </div>

            <div v-if="logs.length === 0" class="text-slate-600 italic py-8 text-center text-xs">
              Waiting for training execution... Telemetry events will stream here.
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
