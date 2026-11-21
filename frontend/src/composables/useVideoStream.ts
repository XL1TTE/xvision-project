import { ref, onUnmounted } from 'vue'

export interface TrackData {
  id: number
  class?: string
  class_id?: number
  box: [number, number, number, number]
  score: number
}

export interface StreamTelemetry {
  fps: number
  inference_fps: number
  active_tracks: number
  frame_count: number
  tracks: TrackData[]
}

export function useVideoStream() {
  const isConnected = ref(false)
  const isStreaming = ref(false)
  const frameUrl = ref<string | null>(null)
  const statusStage = ref<string>('IDLE')
  const statusMessage = ref<string>('')
  const telemetry = ref<StreamTelemetry>({
    fps: 0,
    inference_fps: 0,
    active_tracks: 0,
    frame_count: 0,
    tracks: [],
  })
  const error = ref<string | null>(null)

  let socket: WebSocket | null = null
  let previousBlobUrl: string | null = null
  let reconnectTimer: number | null = null

  function resetStream() {
    isStreaming.value = false
    if (previousBlobUrl) {
      URL.revokeObjectURL(previousBlobUrl)
      previousBlobUrl = null
    }
    frameUrl.value = null
    telemetry.value = { fps: 0, inference_fps: 0, active_tracks: 0, frame_count: 0, tracks: [] }
    statusStage.value = 'STOPPED'
    statusMessage.value = 'Stream stopped'
  }

  function connect() {
    if (socket && socket.readyState === WebSocket.OPEN) return

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const wsUrl = `${protocol}//${window.location.host}/ws/live`

    socket = new WebSocket(wsUrl)
    socket.binaryType = 'blob'

    socket.onopen = () => {
      isConnected.value = true
      error.value = null
    }

    socket.onmessage = async (event) => {
      if (event.data instanceof Blob) {
        const newUrl = URL.createObjectURL(event.data)
        if (previousBlobUrl) {
          URL.revokeObjectURL(previousBlobUrl)
        }
        previousBlobUrl = newUrl
        frameUrl.value = newUrl
        isStreaming.value = true
        statusStage.value = 'STREAMING'
      } else {
        try {
          const payload = JSON.parse(event.data)
          if (payload.type === 'telemetry') {
            telemetry.value = {
              fps: payload.fps ?? 0,
              inference_fps: payload.inference_fps ?? 0,
              active_tracks: payload.active_tracks ?? 0,
              frame_count: payload.frame_count ?? 0,
              tracks: payload.tracks || [],
            }
          } else if (payload.type === 'status') {
            statusStage.value = payload.stage || ''
            statusMessage.value = payload.message || ''
            if (payload.stage === 'STOPPED') {
              resetStream()
            } else if (payload.stage === 'ERROR') {
              error.value = payload.message || 'Stream error'
              resetStream()
            }
          }
        } catch (e) {
          console.warn('Failed to parse WebSocket JSON payload', e)
        }
      }
    }

    socket.onerror = (e) => {
      console.error('WebSocket encountered an error', e)
      error.value = 'WebSocket connection error'
    }

    socket.onclose = () => {
      isConnected.value = false
      reconnectTimer = window.setTimeout(() => {
        connect()
      }, 2000)
    }
  }

  function disconnect() {
    if (reconnectTimer !== null) {
      clearTimeout(reconnectTimer)
      reconnectTimer = null
    }
    if (socket) {
      socket.close()
      socket = null
    }
    resetStream()
    isConnected.value = false
  }

  onUnmounted(() => {
    disconnect()
  })

  return {
    isConnected,
    isStreaming,
    frameUrl,
    statusStage,
    statusMessage,
    telemetry,
    error,
    connect,
    disconnect,
    resetStream,
  }
}
