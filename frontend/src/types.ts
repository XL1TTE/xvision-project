export interface DeviceInfo {
  model: string
  vram: number | null
  is_cuda: boolean
}

export interface SessionMetadata {
  session_id: string
  name: string
  architecture: string
  created_at: number
  last_loss: number | null
  best_loss: number | null
  has_checkpoint?: boolean
  resume_capable_epoch?: number
}

export interface TaskStatus {
  is_running: boolean
  active_task: 'train' | 'test' | null
  session_id: string | null
}

// Stage and Lifecycle Telemetry Events
export interface StageStartEvent {
  type: 'stage_start'
  stage: string
  description: string
  metadata?: Record<string, any>
  timestamp: number
}

export interface StageEndEvent {
  type: 'stage_end'
  stage: string
  description: string
  duration_ms: number
  metadata?: Record<string, any>
  timestamp: number
}

export interface TrainStartEvent {
  type: 'train_start'
  session_id: string
  total_epochs: number
  batch_size: number
  lr: number
  device: string
  architecture: string
  resumed_from_epoch: number
  timestamp: number
}

export interface TrainEndEvent {
  type: 'train_end'
  session_id: string
  epochs_completed: number
  checkpoints: string[]
  best_loss: number | null
  status: 'completed' | 'cancelled' | 'failed'
  timestamp: number
}

export interface EpochStartEvent {
  type: 'epoch_start'
  epoch: number
  total_epochs: number
  total_batches: number
  lr: number
  timestamp: number
}

export interface EpochEndEvent {
  type: 'epoch_end'
  epoch: number
  total_epochs: number
  avg_loss: number
  duration_sec: number
  timestamp: number
}

export interface StepEndEvent {
  type: 'step_end'
  epoch: number
  total_epochs: number
  batch: number
  total_batches: number
  loss: number
  loss_breakdown: Record<string, number>
  lr: number
  step_duration_ms: number
  gpu_memory_allocated_mb: number | null
  gpu_memory_reserved_mb?: number | null
  timestamp: number
}

export interface CheckpointSavedEvent {
  type: 'checkpoint_saved'
  epoch: number
  path: string
  loss: number
  is_best: boolean
  timestamp: number
}

export interface CancelledEvent {
  type: 'cancelled'
  session_id: string
  reason: string
  stage: string
  emergency_checkpoint?: string | null
  timestamp: number
}

export interface ErrorEvent {
  type: 'error'
  message: string
  error_type: string
  stage: string
  session_id?: string
  timestamp: number
}

// Evaluation Events
export interface EvalStartEvent {
  type: 'eval_start'
  session_id: string
  total_samples: number
  total_batches: number
  batch_size: number
  device: string
  confidence_threshold: number
  timestamp: number
}

export interface EvalBatchEvent {
  type: 'eval_batch'
  batch: number
  total_batches: number
  batch_size: number
  duration_ms: number
  detections_found: number
  timestamp: number
}

export interface EvalEndEvent {
  type: 'eval_end'
  session_id: string
  ap_50: number
  ap_75: number
  map_50_95: number
  precision_50: number
  recall_50: number
  total_predictions: number
  total_ground_truths: number
  duration_sec: number
  timestamp: number
}

export interface EvalCancelledEvent {
  type: 'eval_cancelled'
  session_id: string
  reason: string
  batch?: number | null
  timestamp: number
}

export interface EvalErrorEvent {
  type: 'eval_error'
  message: string
  error_type: string
  session_id?: string
  timestamp: number
}

export type EngineTelemetryEvent =
  | StageStartEvent
  | StageEndEvent
  | TrainStartEvent
  | TrainEndEvent
  | EpochStartEvent
  | EpochEndEvent
  | StepEndEvent
  | CheckpointSavedEvent
  | CancelledEvent
  | ErrorEvent
  | EvalStartEvent
  | EvalBatchEvent
  | EvalEndEvent
  | EvalCancelledEvent
  | EvalErrorEvent

export interface DetectionBox {
  box: [number, number, number, number]
  score?: number
}

export interface SampleDetectionsEvent {
  event: 'sample_detections'
  session_id: string
  frame_idx: number
  data_path: string
  predictions: DetectionBox[]
  ground_truth: [number, number, number, number][]
}

export interface EvaluationMetrics {
  ap_50: number
  ap_75: number
  map_50_95: number
  precision_50: number
  recall_50: number
  total_ground_truths: number
  total_predictions: number
  duration_sec: number
}

export interface ExportResult {
  detector: {
    name: string
    size: number
    sha256: string
  } | null
  reid: {
    name: string
    size: number
    sha256: string
  } | null
}

export interface ArtifactEntry {
  name: string
  path: string
  role: 'detect' | 'embed' | null
  error?: string
}

export interface LogEntry {
  id: string
  timestamp: string
  type: 'info' | 'stage' | 'train' | 'test' | 'checkpoint' | 'warn' | 'error'
  text: string
}
