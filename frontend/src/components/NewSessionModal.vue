<script setup lang="ts">
import { ref } from 'vue'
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

async function handleSubmit() {
  submitting.value = true
  try {
    const session = await createSession(form.value)
    emit('created', session)
    emit('close')
  } finally {
    submitting.value = false
  }
}
</script>

<template>
  <div class="fixed inset-0 bg-slate-950/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
    <div class="border rounded-2xl p-6 max-w-md w-full shadow-2xl space-y-4 transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
      <div class="flex items-center justify-between border-b pb-3 border-light-border dark:border-dark-border">
        <h3 class="text-sm font-bold text-slate-900 dark:text-white">Create New Session</h3>
        <button @click="emit('close')" class="text-slate-400 hover:text-slate-700 dark:hover:text-white transition">
          <X class="w-4 h-4" />
        </button>
      </div>

      <div class="space-y-3.5">
        <div>
          <label class="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">Session Name:</label>
          <input
            v-model="form.name"
            type="text"
            placeholder="e.g. mot16_run"
            class="w-full border rounded-xl px-3 py-2 text-xs transition outline-none
              bg-slate-50 border-slate-200 text-slate-800 focus:border-blue-500
              dark:bg-slate-950 dark:border-slate-800 dark:text-slate-200"
          />
        </div>

        <div>
          <label class="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">YOLO Architecture:</label>
          <select
            v-model="form.architecture"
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
          @click="emit('close')"
          class="px-4 py-2 border rounded-xl text-xs font-medium transition
            bg-slate-100 hover:bg-slate-200 text-slate-700 border-slate-200
            dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-300 dark:border-slate-700"
        >
          Cancel
        </button>
        <button
          @click="handleSubmit"
          :disabled="submitting"
          class="px-4 py-2 bg-blue-600 hover:bg-blue-500 text-xs rounded-xl text-white font-semibold transition shadow-md shadow-blue-600/20"
        >
          {{ submitting ? 'Creating...' : 'Create Session' }}
        </button>
      </div>
    </div>
  </div>
</template>
