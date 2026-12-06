<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { createSession } from '../services/api'
import { X } from 'lucide-vue-next'

const emit = defineEmits<{
  (e: 'close'): void
  (e: 'created', session: any): void
}>()

const form = ref({
  name: 'mot_experiment',
  architecture: 'yolo_v8_n',
})

const submitting = ref(false)
const dialogRef = ref<HTMLDialogElement | null>(null)

// Opened as a modal via v-if mount; the browser provides the top layer,
// focus containment, Esc handling and focus return to the invoker.
onMounted(() => dialogRef.value?.showModal())

// Light-dismiss fallback for browsers without `closedby` (e.g. Safari):
// close only when the press lands on the backdrop, not the dialog's padding.
function onDialogClick(e: MouseEvent) {
  if ('closedBy' in HTMLDialogElement.prototype) return
  const dialog = dialogRef.value
  if (!dialog || e.target !== dialog) return
  const r = dialog.getBoundingClientRect()
  const isDialogContent = (
    r.top <= e.clientY &&
    e.clientY <= r.top + r.height &&
    r.left <= e.clientX &&
    e.clientX <= r.left + r.width
  )
  if (!isDialogContent && !submitting.value) dialog.close()
}

async function handleSubmit() {
  submitting.value = true
  try {
    const session = await createSession(form.value)
    emit('created', session)
    dialogRef.value?.close()
  } finally {
    submitting.value = false
  }
}
</script>

<template>
  <dialog
    ref="dialogRef"
    class="new-session-modal"
    closedby="any"
    aria-labelledby="new-session-title"
    @click="onDialogClick"
    @close="emit('close')"
    @cancel="submitting && $event.preventDefault()"
  >
    <form @submit.prevent="handleSubmit" class="border rounded-2xl p-6 max-w-md w-full shadow-2xl space-y-4 transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
      <div class="flex items-center justify-between border-b pb-3 border-light-border dark:border-dark-border">
        <h3 id="new-session-title" class="text-sm font-bold text-slate-900 dark:text-white">Create New Session</h3>
        <button
          type="button"
          @click="dialogRef?.close()"
          class="text-slate-400 hover:text-slate-700 dark:hover:text-white transition"
          aria-label="Close"
        >
          <X class="w-4 h-4" />
        </button>
      </div>

      <div class="space-y-3.5">
        <div>
          <label for="session-name" class="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">Session Name:</label>
          <input
            id="session-name"
            v-model="form.name"
            type="text"
            name="name"
            autofocus
            placeholder="e.g. mot16_run"
            class="w-full border rounded-xl px-3 py-2 text-xs transition outline-none
              bg-slate-50 border-slate-200 text-slate-800 focus:border-blue-500
              dark:bg-slate-950 dark:border-slate-800 dark:text-slate-200"
          />
        </div>

        <div>
          <label for="session-architecture" class="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">YOLO Architecture:</label>
          <select
            id="session-architecture"
            v-model="form.architecture"
            name="architecture"
            class="w-full border rounded-xl px-3 py-2 text-xs transition outline-none
              bg-slate-50 border-slate-200 text-slate-800 focus:border-blue-500
              dark:bg-slate-950 dark:border-slate-800 dark:text-slate-200"
          >
            <option value="yolo_v8_n">YOLOv8-Nano (Fast, fixed 640 letterbox)</option>
            <option value="yolo_v8_s">YOLOv8-Small (Higher Accuracy)</option>
          </select>
        </div>


      </div>

      <div class="flex justify-end gap-2 pt-3 border-t border-light-border dark:border-dark-border">
        <button
          type="button"
          @click="dialogRef?.close()"
          class="px-4 py-2 border rounded-xl text-xs font-medium transition
            bg-slate-100 hover:bg-slate-200 text-slate-700 border-slate-200
            dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-300 dark:border-slate-700"
        >
          Cancel
        </button>
        <button
          type="submit"
          :disabled="submitting"
          class="px-4 py-2 bg-blue-600 hover:bg-blue-500 text-xs rounded-xl text-white font-semibold transition shadow-md shadow-blue-600/20"
        >
          {{ submitting ? 'Creating...' : 'Create Session' }}
        </button>
      </div>
    </form>
  </dialog>
</template>

<style scoped>
.new-session-modal {
  /* Reset UA dialog sizing so the card inside controls layout */
  max-width: none;
  max-height: none;
  width: calc(100vw - 2rem);
  padding: 0;
  border: 0;
  background: transparent;
  overflow: visible;
}

.new-session-modal::backdrop {
  background-color: rgba(2, 6, 23, 0.6);
  backdrop-filter: blur(4px);
}
</style>
