<script setup lang="ts">
import type { SessionMetadata } from '../types'
import { Plus, Star } from 'lucide-vue-next'

const props = defineProps<{
  sessions: SessionMetadata[]
  activeSession: SessionMetadata | null
  isTraining?: boolean
  isTesting?: boolean
}>()

const emit = defineEmits<{
  (e: 'select', session: SessionMetadata): void
  (e: 'open-create'): void
}>()

function getSessionState(s: SessionMetadata) {
  const isSelected = props.activeSession?.session_id === s.session_id
  if (isSelected && props.isTraining) {
    return {
      label: 'Training...',
      class: 'bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-400 border border-amber-300 dark:border-amber-800 animate-pulse',
    }
  }
  if (isSelected && props.isTesting) {
    return {
      label: 'Benchmarking...',
      class: 'bg-indigo-100 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-400 border border-indigo-300 dark:border-indigo-800 animate-pulse',
    }
  }
  if (s.has_checkpoint) {
    return {
      label: 'Checkpoint',
      class: 'bg-blue-100 text-blue-700 dark:bg-blue-950 dark:text-blue-400 border border-blue-300 dark:border-blue-800',
    }
  }
  return {
    label: 'New',
    class: 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-400 border border-slate-200 dark:border-slate-700',
  }
}
</script>

<template>
  <div class="space-y-6">
    <div class="flex items-center justify-between">
      <div>
        <h2 class="text-xl font-bold text-slate-900 dark:text-white">Experiment Sessions</h2>
        <p class="text-xs text-slate-500 dark:text-slate-400">Manage, inspect, and select active model training sessions</p>
      </div>
      <button
        @click="emit('open-create')"
        class="px-4 py-2 bg-blue-600 hover:bg-blue-500 rounded-xl text-xs font-semibold transition shadow-md shadow-blue-600/20 flex items-center gap-2 text-white"
      >
        <Plus class="w-4 h-4" />
        New Session
      </button>
    </div>

    <!-- Sessions Table Container -->
    <div class="border rounded-2xl overflow-hidden shadow-sm transition-colors
      bg-light-surface border-light-border dark:bg-dark-surface dark:border-dark-border">
      <table class="w-full text-left text-xs text-slate-600 dark:text-slate-300">
        <thead class="text-[11px] uppercase tracking-wider font-semibold border-b
          bg-slate-50 text-slate-500 border-light-border
          dark:bg-slate-900/60 dark:text-slate-400 dark:border-dark-border">
          <tr>
            <th class="px-5 py-3.5">Session ID</th>
            <th class="px-5 py-3.5">Name</th>
            <th class="px-5 py-3.5">Architecture</th>
            <th class="px-5 py-3.5">Checkpoint</th>
            <th class="px-5 py-3.5">Best Loss</th>
            <th class="px-5 py-3.5">Last Loss</th>
            <th class="px-5 py-3.5">Training State</th>
            <th class="px-5 py-3.5 text-right">Action</th>
          </tr>
        </thead>
        <tbody class="divide-y divide-light-border dark:divide-dark-border/60 font-mono text-[11px]">
          <tr
            v-for="s in sessions"
            :key="s.session_id"
            :class="activeSession?.session_id === s.session_id ? 'bg-blue-50/60 dark:bg-blue-950/20' : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'"
            class="transition-colors"
          >
            <td class="px-5 py-3.5 text-blue-600 dark:text-blue-400 font-bold flex items-center gap-1.5">
              <Star v-if="activeSession?.session_id === s.session_id" class="w-3.5 h-3.5 fill-blue-500 text-blue-500" />
              {{ s.session_id }}
            </td>
            <td class="px-5 py-3.5 font-sans font-medium text-slate-900 dark:text-slate-200">{{ s.name }}</td>
            <td class="px-5 py-3.5 font-sans text-slate-600 dark:text-slate-300">{{ s.architecture }}</td>
            <td class="px-5 py-3.5 font-sans text-slate-600 dark:text-slate-300">{{ s.has_checkpoint ? 'Saved' : 'None' }}</td>
            <td class="px-5 py-3.5">{{ s.best_loss != null ? s.best_loss.toFixed(4) : '-' }}</td>
            <td class="px-5 py-3.5 text-slate-800 dark:text-slate-200">{{ s.last_loss ? s.last_loss.toFixed(4) : '-' }}</td>
            <td class="px-5 py-3.5 font-sans">
              <span
                class="px-2 py-0.5 rounded text-[10px] font-semibold uppercase tracking-wider"
                :class="getSessionState(s).class"
              >
                {{ getSessionState(s).label }}
              </span>
            </td>
            <td class="px-5 py-3.5 text-right font-sans">
              <button
                @click="emit('select', s)"
                :disabled="activeSession?.session_id === s.session_id"
                :class="activeSession?.session_id === s.session_id
                  ? 'opacity-40 cursor-not-allowed bg-slate-200 text-slate-500 dark:bg-slate-800 dark:text-slate-500'
                  : 'bg-slate-100 hover:bg-slate-200 text-slate-800 dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-200'"
                class="px-3 py-1 rounded-lg text-xs font-medium transition"
              >
                {{ activeSession?.session_id === s.session_id ? 'Active' : 'Select' }}
              </button>
            </td>
          </tr>
          <tr v-if="sessions.length === 0">
            <td colspan="8" class="text-center py-10 text-slate-400 dark:text-slate-500 font-sans">
              No sessions created yet. Click "New Session" above.
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>
