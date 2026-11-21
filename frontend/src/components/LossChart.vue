<script setup lang="ts">
import { ref, onMounted, onUnmounted, watch } from 'vue'
import Chart from 'chart.js/auto'

const props = defineProps<{
  latestLoss: number | null
  lossBreakdown?: Record<string, number> | null
}>()

const canvasRef = ref<HTMLCanvasElement | null>(null)
let chart: Chart | null = null

onMounted(() => {
  if (!canvasRef.value) return
  chart = new Chart(canvasRef.value, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        {
          label: 'Total Loss',
          data: [],
          borderColor: '#3b82f6',
          backgroundColor: 'rgba(59, 130, 246, 0.08)',
          borderWidth: 2,
          tension: 0.25,
          fill: true,
          pointRadius: 0,
        },
        {
          label: 'Box Reg Loss',
          data: [],
          borderColor: '#10b981',
          borderWidth: 1.5,
          borderDash: [4, 4],
          tension: 0.25,
          fill: false,
          pointRadius: 0,
        },
        {
          label: 'Classifier Loss',
          data: [],
          borderColor: '#f59e0b',
          borderWidth: 1.5,
          borderDash: [4, 4],
          tension: 0.25,
          fill: false,
          pointRadius: 0,
        },
        {
          label: 'DFL Loss',
          data: [],
          borderColor: '#a855f7',
          borderWidth: 1.5,
          borderDash: [4, 4],
          tension: 0.25,
          fill: false,
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: {
        x: { display: false },
        y: {
          grid: { color: 'rgba(100, 116, 139, 0.15)' },
          ticks: { color: '#94a3b8', font: { size: 10 } },
        },
      },
      plugins: {
        legend: {
          display: true,
          position: 'top',
          align: 'end',
          labels: {
            boxWidth: 12,
            font: { size: 10 },
            color: '#94a3b8',
          },
        },
      },
    },
  })
})

watch(
  () => props.latestLoss,
  (newLoss) => {
    if (newLoss === null && chart) {
      // new run: clear the previous run's curves
      chart.data.labels = []
      chart.data.datasets.forEach((ds) => (ds.data = []))
      chart.update()
      return
    }
    if (newLoss !== null && chart) {
      chart.data.labels?.push('')
      chart.data.datasets[0].data.push(newLoss)

      const boxLoss = props.lossBreakdown?.['box_loss'] ?? null
      const clsLoss = props.lossBreakdown?.['cls_loss'] ?? null
      const dflLoss = props.lossBreakdown?.['dfl_loss'] ?? null

      chart.data.datasets[1].data.push(boxLoss as any)
      chart.data.datasets[2].data.push(clsLoss as any)
      if (chart.data.datasets.length > 3) {
        chart.data.datasets[3].data.push(dflLoss as any)
      }

      if ((chart.data.labels?.length ?? 0) > 150) {
        chart.data.labels?.shift()
        chart.data.datasets.forEach((ds) => ds.data.shift())
      }
      chart.update()
    }
  }
)

onUnmounted(() => {
  chart?.destroy()
})
</script>

<template>
  <div class="h-64 w-full bg-slate-900/60 dark:bg-slate-950/70 rounded-xl p-2.5 border border-slate-200 dark:border-slate-800">
    <canvas ref="canvasRef"></canvas>
  </div>
</template>
