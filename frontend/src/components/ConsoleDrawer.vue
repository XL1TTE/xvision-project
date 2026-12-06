<script setup lang="ts">
import { ref, computed, watch, nextTick, onBeforeUnmount } from 'vue'
import type { LogEntry } from '../types'
import { Terminal, Trash2, Copy, ArrowDown, X, Filter } from 'lucide-vue-next'

const props = defineProps<{
  isOpen: boolean
  logs: LogEntry[]
}>()

const emit = defineEmits<{
  (e: 'update:isOpen', value: boolean): void
  (e: 'clear'): void
}>()

const autoScroll = ref(true)
const logsContainerRef = ref<HTMLDivElement | null>(null)
const copied = ref(false)
const filterType = ref<string>('all')

const dialogRef = ref<HTMLDialogElement | null>(null)
const sheetRef = ref<HTMLElement | null>(null)
// Drives the slide position: false = off-screen right, true = in view.
const slidIn = ref(false)

const filteredLogs = computed(() => {
  if (filterType.value === 'all') return props.logs
  return props.logs.filter((l) => l.type === filterType.value)
})

// Slide the sheet in after the dialog enters the top layer. Double rAF
// guarantees the closed position is committed before the transition starts.
watch(
  () => props.isOpen,
  (open) => {
    const dialog = dialogRef.value
    if (!dialog) return
    if (open && !dialog.open) {
      slidIn.value = false
      dialog.showModal()
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          slidIn.value = true
        })
      )
    } else if (!open && dialog.open) {
      requestClose()
    }
  }
)

function requestClose() {
  const dialog = dialogRef.value
  if (!dialog?.open) return
  if (!slidIn.value) {
    dialog.close()
    return
  }
  // Respect reduced motion: skip the slide-out and close immediately.
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    dialog.close()
    return
  }
  // Slide out; the transitionend handler closes the dialog once the
  // sheet is off-screen so the animation stays visible.
  slidIn.value = false
}

function onSheetTransitionEnd(e: TransitionEvent) {
  if (e.target !== sheetRef.value || e.propertyName !== 'transform') return
  if (!slidIn.value) dialogRef.value?.close()
}

function onDialogClick(e: MouseEvent) {
  // The dialog covers the viewport transparently; a click that lands on
  // the dialog element itself is on the dimmed area outside the sheet.
  if (e.target === dialogRef.value) requestClose()
}

function onDialogClose() {
  slidIn.value = false
  emit('update:isOpen', false)
}

function onCancel(e: Event) {
  // Intercept Esc so the sheet slides out instead of closing instantly.
  if (e.cancelable) {
    e.preventDefault()
    requestClose()
  }
}

// Auto-scroll when new logs arrive
watch(
  () => props.logs.length,
  () => {
    if (autoScroll.value && props.isOpen) {
      nextTick(() => {
        if (logsContainerRef.value) {
          logsContainerRef.value.scrollTop = logsContainerRef.value.scrollHeight
        }
      })
    }
  }
)

function copyLogs() {
  const fullText = filteredLogs.value.map((l) => `[${l.timestamp}] [${l.type}] ${l.text}`).join('\n')
  navigator.clipboard.writeText(fullText)
  copied.value = true
  setTimeout(() => (copied.value = false), 2000)
}

onBeforeUnmount(() => {
  // The dialog lives in the top layer; close it before unmount so the
  // browser can restore focus to the invoker.
  if (dialogRef.value?.open) dialogRef.value.close()
})
</script>

<template>
  <!-- Native modal dialog: top layer, inert page, Esc handling and focus
       return are provided by the browser — no manual focus trap needed. -->
  <dialog
    ref="dialogRef"
    class="console-drawer"
    aria-label="Live Engine Output Console"
    @click="onDialogClick"
    @close="onDialogClose"
    @cancel="onCancel"
  >
    <!-- Slide-over Right Drawer sheet -->
    <div
      ref="sheetRef"
      @transitionend="onSheetTransitionEnd"
      class="fixed top-0 right-0 bottom-0 w-full sm:w-[540px] flex flex-col shadow-2xl transition-transform duration-300 ease-in-out border-l
        bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border"
      :class="slidIn ? 'translate-x-0' : 'translate-x-full'"
    >
      <!-- Header -->
      <div class="px-5 py-3.5 flex items-center justify-between border-b border-light-border dark:border-dark-border bg-slate-50 dark:bg-slate-900/70 select-none">
        <div class="flex items-center space-x-2.5">
          <div class="w-7 h-7 rounded-lg bg-blue-600/10 dark:bg-blue-500/20 flex items-center justify-center">
            <Terminal class="w-4 h-4 text-blue-600 dark:text-blue-400" />
          </div>
          <div>
            <h3 class="text-xs font-bold text-slate-800 dark:text-slate-100 flex items-center gap-2">
              Live Engine Output Console
              <span class="text-[10px] px-2 py-0.5 rounded-full font-mono bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-400">
                {{ filteredLogs.length }}
              </span>
            </h3>
            <p class="text-[10px] text-slate-400">Real-time worker telemetry stream</p>
          </div>
        </div>

        <!-- Controls: Auto-scroll, Copy, Clear, Close -->
        <div class="flex items-center space-x-1.5 text-xs">
          <button
            @click="autoScroll = !autoScroll"
            class="px-2 py-1 rounded-lg text-[10px] font-medium transition flex items-center gap-1 border border-transparent"
            :class="autoScroll ? 'bg-blue-50 text-blue-600 font-bold dark:bg-blue-950 dark:text-blue-400 border-blue-200 dark:border-blue-800' : 'text-slate-400 hover:text-slate-600 dark:hover:text-slate-200'"
            :aria-pressed="autoScroll"
            title="Toggle Auto-scroll"
          >
            <ArrowDown class="w-3 h-3" />
            <span class="hidden sm:inline">Auto-scroll</span>
          </button>

          <button
            @click="copyLogs"
            class="px-2 py-1 rounded-lg text-[10px] font-medium text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-white transition flex items-center gap-1"
            title="Copy Logs"
          >
            <Copy class="w-3 h-3" />
            <span class="hidden sm:inline">{{ copied ? 'Copied!' : 'Copy' }}</span>
          </button>

          <button
            @click="emit('clear')"
            class="p-1 rounded-lg text-slate-400 hover:text-rose-600 dark:hover:text-rose-400 transition"
            aria-label="Clear Console"
            title="Clear Console"
          >
            <Trash2 class="w-3.5 h-3.5" />
          </button>

          <button
            @click="requestClose"
            autofocus
            class="p-1 rounded-lg text-slate-400 hover:text-slate-700 dark:hover:text-white transition ml-1"
            aria-label="Close Drawer"
            title="Close Drawer"
          >
            <X class="w-4 h-4" />
          </button>
        </div>
      </div>

      <!-- Filter Bar -->
      <div class="px-4 py-2 border-b border-light-border dark:border-dark-border bg-slate-100/60 dark:bg-slate-900/40 flex items-center gap-1.5 overflow-x-auto">
        <Filter class="w-3 h-3 text-slate-400 shrink-0 ml-1" />
        <button
          v-for="ft in ['all', 'stage', 'train', 'test', 'checkpoint', 'error']"
          :key="ft"
          @click="filterType = ft"
          class="px-2 py-0.5 rounded-md text-[10px] font-mono uppercase transition shrink-0"
          :class="filterType === ft
            ? 'bg-blue-600 text-white font-bold'
            : 'text-slate-400 hover:text-slate-600 dark:hover:text-slate-200'"
        >
          {{ ft }}
        </button>
      </div>

      <!-- Console Log Viewport -->
      <div
        ref="logsContainerRef"
        class="flex-1 overflow-y-auto p-4 font-mono text-[11px] leading-relaxed space-y-1.5 select-text
          bg-slate-950 text-slate-200"
      >
        <div v-for="log in filteredLogs" :key="log.id" class="flex items-start space-x-2">
          <span class="text-slate-500 shrink-0 font-mono text-[10px]">[{{ log.timestamp }}]</span>

          <!-- Tag badge -->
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

        <div v-if="filteredLogs.length === 0" class="text-slate-600 italic py-6 text-center text-xs">
          Console stream is quiet. Telemetry events will appear here...
        </div>
      </div>
    </div>
  </dialog>
</template>

<style scoped>
/* Reset UA dialog styles: the dialog itself is a transparent full-viewport
   surface; the sheet inside carries the visual drawer. */
.console-drawer {
  inset: 0;
  width: 100%;
  height: 100%;
  max-width: none;
  max-height: none;
  margin: 0;
  padding: 0;
  border: 0;
  background: transparent;
  overflow: visible;
}

.console-drawer::backdrop {
  background-color: rgba(2, 6, 23, 0.4);
  backdrop-filter: blur(2px);
}
</style>
