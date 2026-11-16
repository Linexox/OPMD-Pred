<script setup lang="ts">
import { computed, onUnmounted, reactive, ref, watch } from 'vue'
import { api, photoUrl, type Asset, type Visit, type VisitVersion } from './api'

const props = defineProps<{ current: Visit; images: Record<string, string> }>()
const emit = defineEmits<{ openReport: [asset: Asset] }>()
const versions = ref<VisitVersion[]>([]), selectedKey = ref(''), loading = ref(false), error = ref('')
const previews = reactive<Record<string, string>>({}), failedImages = reactive<Record<string, boolean>>({})
const pendingImages = new Set<string>()
let request = 0, disposed = false
const key = (v: Visit) => `${v.id}:${v.revision}`
const currentVersion = computed(() => versions.value.find(v => key(v) === key(props.current)))
const candidates = computed(() => versions.value.filter(v => key(v) !== key(props.current)))
const selected = computed(() => candidates.value.find(v => key(v) === selectedKey.value))
const columns = computed(() => selected.value && currentVersion.value ? [selected.value, currentVersion.value] : [])
const genes = ['CDKN2A', 'TIMP3', 'ZNF582', 'TMEFF2', 'TFPI2', 'SHOX2', 'PAX1', 'MGMT', 'SOX1', 'DAPK1']
const fields = [
  ['symptoms', '症状与说明'], ['smoking', '吸烟'], ['smoking_years', '吸烟年数'], ['smoking_amount', '吸烟量'],
  ['alcohol', '饮酒'], ['alcohol_years', '饮酒年数'], ['alcohol_amount', '饮酒量'],
  ['betel', '槟榔'], ['betel_years', '槟榔使用年数'], ['betel_amount', '槟榔使用量'],
  ['tct', 'TCT'], ['dna_count', 'DNA异常细胞数'], ['dna_total', '总细胞数'],
  ['dna_threshold', 'DNA阈值'], ['methylation', '甲基化总数'], ['report_date', '报告日期'], ['report_site', '取材部位'],
] as const

function value(v: Visit, field: string): string {
  const item = field === 'symptoms' ? v.symptoms : v.payload?.[field]
  if (item === null || item === undefined || item === '') return '未填写'
  if (['smoking', 'alcohol', 'betel'].includes(field)) return Number(item) === 0 ? '无' : '有'
  return field === 'dna_threshold' ? `DI ≥ ${item}` : String(item)
}
const geneValue = (v: Visit, gene: string) => v.methylation_genes?.[gene] === 1 ? '阳性' : v.methylation_genes?.[gene] === 0 ? '阴性' : '未填写'
const savedTime = (v: VisitVersion) => v.saved_at.slice(0, 16).replace('T', ' ')
function score(v: VisitVersion): string {
  const result = v.analysis?.result
  return result?.status === 'predicted' && result.probabilities?.length === 2
    ? `${(result.probabilities[1]! * 100).toFixed(1)}%` : '未分析'
}
async function loadVersions() {
  const serial = ++request, visitId = props.current.id
  versions.value = []; selectedKey.value = ''; error.value = ''; loading.value = true
  try {
    const rows = await api<VisitVersion[]>(`/api/visits/${visitId}/versions`)
    if (disposed || serial !== request) return
    versions.value = rows
    selectedKey.value = candidates.value[0] ? key(candidates.value[0]) : ''
  } catch (e: any) { if (!disposed && serial === request) error.value = e.message || '资料版本暂时无法读取' }
  finally { if (!disposed && serial === request) loading.value = false }
}
watch(() => [props.current.id, props.current.revision], loadVersions, { immediate: true })
watch(columns, rows => {
  for (const v of rows) for (const image of [v.photo, ...(v.cell_images || [])]) {
    if (!image || props.images[image.id] || previews[image.id] || pendingImages.has(image.id)) continue
    pendingImages.add(image.id)
    photoUrl(image.id).then(url => {
      if (disposed) { if (url.startsWith('blob:')) URL.revokeObjectURL(url); return }
      previews[image.id] = url
    }).catch(() => { failedImages[image.id] = true }).finally(() => pendingImages.delete(image.id))
  }
})
const imageUrl = (asset: Asset) => props.images[asset.id] || previews[asset.id]
onUnmounted(() => { disposed = true; request++; Object.values(previews).forEach(url => { if (url.startsWith('blob:')) URL.revokeObjectURL(url) }) })
</script>

<template>
  <section class="card visit-compare">
    <div class="section-title"><h2>资料版本对照</h2></div>
    <p v-if="loading" class="compare-hint" role="status">正在读取资料版本…</p>
    <div v-else-if="error" role="alert"><p class="compare-hint">{{ error }}</p><button class="text-button" @click="loadVersions">重新读取</button></div>
    <p v-else-if="!candidates.length" class="compare-hint">当前只有第{{ current.revision }}版资料，补充并保存后可在这里对照。</p>
    <template v-else>
      <label class="compare-picker">与哪个版本比较
        <select v-model="selectedKey">
          <option v-for="item in candidates" :key="key(item)" :value="key(item)">{{ item.relation === 'material_task_source' ? '补充前资料 · ' : '' }}第{{ item.revision }}版 · {{ savedTime(item) }}</option>
        </select>
      </label>
      <template v-if="selected && currentVersion">
        <div class="visit-columns">
          <article v-for="(item, index) in columns" :key="key(item)" class="visit-column">
            <div class="version-label">{{ index === 1 ? '当前资料' : item.relation === 'material_task_source' ? '补充前资料' : '较早资料' }} · 第{{ item.revision }}版</div>
            <div class="visit-date">{{ savedTime(item) }}</div>
            <div class="visit-site">{{ item.visit_date }} · {{ item.site }}</div>
            <div class="visit-image">
              <img v-if="item.photo && imageUrl(item.photo)" :src="imageUrl(item.photo)" :alt="`第${item.revision}版口腔照片`" />
              <span v-else>{{ item.photo ? failedImages[item.photo.id] ? '照片读取失败' : '正在读取照片…' : '未添加口腔照片' }}</span>
            </div>
            <div class="cell-count">细胞显微图 {{ item.cell_images?.length || 0 }} 张</div>
            <div v-if="item.cell_images?.length" class="version-cells"><div v-for="image in item.cell_images" :key="image.id"><img v-if="imageUrl(image)" :src="imageUrl(image)" alt="细胞显微图" /><span v-else>{{ failedImages[image.id] ? '读取失败' : '读取中…' }}</span></div></div>
            <div class="version-reports"><button v-for="report in item.reports" :key="report.id" class="text-button" @click="emit('openReport', report)">{{ report.name }}</button><span v-if="!item.reports.length">未添加报告</span></div>
          </article>
        </div>
        <div class="compare-row table-head"><span>项目</span><strong>较早资料</strong><strong>当前资料</strong></div>
        <div class="compare-row"><span>分析结果</span><strong>{{ selected.analysis?.result?.median_class || '未分析' }}</strong><strong>{{ currentVersion.analysis?.result?.median_class || '未分析' }}</strong></div>
        <div class="compare-row"><span>中度及以上分数</span><strong>{{ score(selected) }}</strong><strong>{{ score(currentVersion) }}</strong></div>
        <div v-for="[field, label] in fields" :key="field" class="compare-row" :class="{ changed: value(selected, field) !== value(currentVersion, field) }"><span>{{ label }}</span><strong>{{ value(selected, field) }}</strong><strong>{{ value(currentVersion, field) }}</strong></div>
        <details class="gene-details"><summary>逐基因甲基化</summary><div v-for="gene in genes" :key="gene" class="compare-row" :class="{ changed: geneValue(selected, gene) !== geneValue(currentVersion, gene) }"><span>{{ gene }}</span><strong>{{ geneValue(selected, gene) }}</strong><strong>{{ geneValue(currentVersion, gene) }}</strong></div></details>
        <div class="compare-row"><span>医生反馈</span><strong>{{ selected.feedback || '暂无' }}</strong><strong>{{ currentVersion.feedback || '暂无' }}</strong></div>
      </template>
    </template>
  </section>
</template>

<style scoped>
.compare-picker{display:block;color:#686473;font-size:.875rem;margin-top:16px}.compare-hint{color:#8b8298;font-size:.8rem;line-height:1.6;margin:14px 0}.visit-columns{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:20px}.visit-column{min-width:0}.version-label{font-size:.85rem;font-weight:600;color:#7564c9;margin-bottom:6px}.visit-date{font-size:.75rem;color:#8b8298}.visit-site{font-size:.85rem;font-weight:600;margin:8px 0;overflow-wrap:anywhere}.visit-image{height:160px;border-radius:14px;background:#f7f5fa;display:flex;align-items:center;justify-content:center;color:#9990a6;font-size:.75rem;text-align:center;overflow:hidden}.visit-image img{width:100%;height:100%;object-fit:contain}.cell-count{font-size:.75rem;color:#686473;margin-top:12px}.version-cells{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;margin-top:6px}.version-cells>div{height:72px;background:#f7f5fa;border-radius:8px;overflow:hidden;display:grid;place-items:center;font-size:.7rem;color:#8b8298}.version-cells img{width:100%;height:100%;object-fit:contain}.version-reports{display:grid;font-size:.75rem;color:#8b8298;margin:10px 0;gap:6px}.version-reports button{text-align:left;overflow-wrap:anywhere;min-height:36px}.compare-row{display:grid;grid-template-columns:minmax(70px,1fr) minmax(0,1fr) minmax(0,1fr);gap:8px;padding:13px 6px;border-bottom:1px solid #efedf5;align-items:start;font-size:.75rem;line-height:1.5}.compare-row span{color:#8b8298}.compare-row strong{text-align:right;overflow-wrap:anywhere;font-weight:500}.compare-row.changed{background:#f7f5fc}.compare-row:last-child{border-bottom:0}.table-head{margin-top:12px}.table-head strong{color:#8b8298}.gene-details{margin:12px 0}
</style>
