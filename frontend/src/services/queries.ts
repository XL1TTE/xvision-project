// TanStack Query composables — server state for the dashboard.
import { useQuery, useQueryClient, type UseQueryReturnType } from '@tanstack/vue-query'
import { computed, ref, watch, type Ref } from 'vue'
import {
  fetchDevice,
  fetchSessions,
  fetchTaskStatus,
  fetchArtifacts,
  fetchLiveCapabilities,
  fetchLiveStatus,
} from './api'
import type { DeviceInfo, SessionMetadata, TaskStatus, ArtifactEntry } from '../types'

export const queryKeys = {
  device: ['device'] as const,
  sessions: ['sessions'] as const,
  taskStatus: ['task-status'] as const,
  artifacts: ['artifacts'] as const,
  liveCapabilities: ['live-capabilities'] as const,
  liveStatus: ['live-status'] as const,
}

export function useDevice(): UseQueryReturnType<DeviceInfo, Error> {
  return useQuery<DeviceInfo, Error>({
    queryKey: queryKeys.device,
    queryFn: fetchDevice,
    staleTime: Infinity,
  })
}

export function useSessions(): UseQueryReturnType<SessionMetadata[], Error> {
  return useQuery<SessionMetadata[], Error>({
    queryKey: queryKeys.sessions,
    queryFn: fetchSessions,
  })
}

export function useSessionsInvalidator() {
  const client = useQueryClient()
  return () => client.invalidateQueries({ queryKey: queryKeys.sessions })
}

/**
 * Forge task status; polls only while a task is running (or while the caller
 * needs to discover a running task after reconnect).
 */
export function useTaskStatus(poll: Ref<boolean> = ref(true)): UseQueryReturnType<TaskStatus, Error> {
  return useQuery<TaskStatus, Error>({
    queryKey: queryKeys.taskStatus,
    queryFn: fetchTaskStatus,
    refetchInterval: computed(() => (poll.value ? 2000 : false)),
  })
}

export function useTaskStatusInvalidator() {
  const client = useQueryClient()
  return () => client.invalidateQueries({ queryKey: queryKeys.taskStatus })
}

export function useArtifacts(): UseQueryReturnType<ArtifactEntry[], Error> {
  return useQuery<ArtifactEntry[], Error>({
    queryKey: queryKeys.artifacts,
    queryFn: fetchArtifacts,
  })
}

export function useArtifactsInvalidator() {
  const client = useQueryClient()
  return () => client.invalidateQueries({ queryKey: queryKeys.artifacts })
}

export function useLiveCapabilities(): UseQueryReturnType<{ youtube: boolean }, Error> {
  return useQuery<{ youtube: boolean }, Error>({
    queryKey: queryKeys.liveCapabilities,
    queryFn: fetchLiveCapabilities,
    staleTime: Infinity,
  })
}

export function useLiveStatus(poll: Ref<boolean>): UseQueryReturnType<Record<string, any>, Error> {
  return useQuery<Record<string, any>, Error>({
    queryKey: queryKeys.liveStatus,
    queryFn: fetchLiveStatus,
    refetchInterval: computed(() => (poll.value ? 2000 : false)),
  })
}

/** Convenience: session list + selected session (single source of selection). */
export function useSelectedSession(sessions: Ref<SessionMetadata[]>) {
  const selectedId = ref<string | null>(null)
  const selected = computed<SessionMetadata | null>(() => {
    if (selectedId.value) {
      return sessions.value.find((s) => s.session_id === selectedId.value) ?? null
    }
    return sessions.value[0] ?? null
  })
  watch(
    sessions,
    (list) => {
      if (selected.value && !list.some((s) => s.session_id === selected.value?.session_id)) {
        selectedId.value = list[0]?.session_id ?? null
      }
    },
    { deep: false },
  )
  return { selected, select: (id: string) => (selectedId.value = id) }
}
