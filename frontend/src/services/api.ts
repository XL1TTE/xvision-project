import type { DeviceInfo, SessionMetadata, ExportResult, TaskStatus, ArtifactEntry } from '../types'

async function jsonError(res: Response): Promise<string> {
  try {
    const data = await res.json()
    return data.detail || `HTTP ${res.status}`
  } catch {
    return `HTTP ${res.status}`
  }
}

export async function fetchDevice(): Promise<DeviceInfo> {
  const res = await fetch('/api/device')
  const data = await res.json()
  return { model: data.name, vram: data.vram_gb ?? null, is_cuda: data.type === 'cuda' }
}

export async function fetchSessions(): Promise<SessionMetadata[]> {
  const res = await fetch('/api/sessions')
  return res.json()
}

export async function createSession(data: { name: string; architecture: string }): Promise<SessionMetadata> {
  const res = await fetch('/api/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!res.ok) throw new Error(await jsonError(res))
  return res.json()
}

export async function fetchTaskStatus(): Promise<TaskStatus> {
  const res = await fetch('/api/task/status')
  return res.json()
}

export async function uploadTrainingData(
  file: File,
  kind: 'datasets' | 'annotations' | 'videos',
  onProgress?: (percent: number) => void,
): Promise<{ path: string; size: number }> {
  return new Promise((resolve, reject) => {
    const form = new FormData()
    form.append('file', file)
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `/api/uploads/data?kind=${kind}`)
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(Math.round((e.loaded / e.total) * 100))
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(JSON.parse(xhr.responseText))
      } else {
        try {
          reject(new Error(JSON.parse(xhr.responseText).detail || `HTTP ${xhr.status}`))
        } catch {
          reject(new Error(`HTTP ${xhr.status}`))
        }
      }
    }
    xhr.onerror = () => reject(new Error('Upload failed'))
    xhr.send(form)
  })
}

export interface UploadEntry {
  name: string
  path: string
  size: number
  uploaded_at: number
}

export async function listUploads(kind: 'datasets' | 'annotations' | 'videos'): Promise<UploadEntry[]> {
  const res = await fetch(`/api/uploads?kind=${kind}`)
  if (!res.ok) return []
  const data = await res.json()
  return data.files
}

export async function startTraining(data: {
  session_id: string
  data_path: string
  annotations_path: string
  epochs: number
  batch_size: number | null
  learning_rate: number
  workers?: number
  resume: boolean
}): Promise<{ started: boolean }> {
  const res = await fetch('/api/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!res.ok) throw new Error(await jsonError(res))
  return res.json()
}

export async function startTesting(data: {
  session_id: string
  data_path: string
  annotations_path: string
  confidence_threshold: number
  batch_size: number
  workers?: number
}): Promise<{ started: boolean }> {
  const res = await fetch('/api/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!res.ok) throw new Error(await jsonError(res))
  return res.json()
}

export async function stopActiveTask(): Promise<{ stopping: boolean }> {
  const res = await fetch('/api/stop', { method: 'POST' })
  if (!res.ok) throw new Error(await jsonError(res))
  return res.json()
}

export async function runExport(data: { session_id: string; include_reid?: boolean }): Promise<ExportResult> {
  const res = await fetch('/api/export', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!res.ok) throw new Error(await jsonError(res))
  return res.json()
}

export async function exportReidStandalone(): Promise<{ reid: { name: string; size: number; sha256: string } | null }> {
  const res = await fetch('/api/export/reid', { method: 'POST' })
  if (!res.ok) throw new Error(await jsonError(res))
  return res.json()
}

export function artifactDownloadUrl(sessionId: string, fileName: string): string {
  return `/api/download/${sessionId}/${fileName}`
}

export async function fetchArtifacts(): Promise<ArtifactEntry[]> {
  const res = await fetch('/api/artifacts')
  const data = await res.json()
  return data.artifacts
}

export async function uploadArtifact(file: File): Promise<ArtifactEntry> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch('/api/artifacts/upload', { method: 'POST', body: form })
  if (!res.ok) throw new Error(await jsonError(res))
  return res.json()
}

export async function fetchLiveCapabilities(): Promise<{ youtube: boolean }> {
  const res = await fetch('/api/live/capabilities')
  return res.json()
}

export async function startLive(data: {
  source: { type: 'file' | 'youtube'; path?: string; url?: string }
  detector_path: string
  reid_path?: string | null
  score_threshold?: number
}): Promise<{ started: boolean }> {
  const res = await fetch('/api/live/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!res.ok) throw new Error(await jsonError(res))
  return res.json()
}

export async function stopLive(): Promise<{ stopped: boolean }> {
  const res = await fetch('/api/live/stop', { method: 'POST' })
  if (!res.ok) throw new Error(await jsonError(res))
  return res.json()
}

export async function fetchLiveStatus(): Promise<Record<string, any>> {
  const res = await fetch('/api/live/status')
  return res.json()
}
