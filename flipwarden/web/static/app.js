/* case-flip-live-warden · 极简大屏 · Vue3 SPA（task 13）
 *
 * 设计纪律：
 * - 零外网：所有请求仅访问本机 127.0.0.1:7788
 * - 离线：Vue3 通过本目录 static/vue.global.prod.js 加载（无 CDN）
 * - 数据契约：直接消费 ledger nodes 列表（task 11 落账数据）+ /ready
 */
(function () {
  const { createApp, ref, computed, onMounted, onUnmounted } = Vue;

  // 5 类 ONNX 分类（与 onnx_classifier.CLASS_LABELS 严格对齐）
  const CLASS_LABELS = ['clear', 'blur', 'corner', 'skew', 'copy'];
  const CLASS_COLORS = ['#2ea043', '#d29922', '#cf222e', '#bf8700', '#a371f7'];

  const API_BASE = '';  // 同源（与 FastAPI 同端口）

  createApp({
    setup() {
      const ready = ref(null);
      const ledgerNodes = ref([]);
      const latest = ref(null);
      const error = ref('');
      const refreshSec = ref(3);
      let timerId = null;

      const stats = computed(() => {
        const s = { pass: 0, warn: 0, fail: 0, unknown: 0, total: ledgerNodes.value.length };
        for (const n of ledgerNodes.value) {
          if (n.verdict in s) s[n.verdict] += 1;
          else s.unknown += 1;
        }
        return s;
      });

      // 时间线：最近 20 张（按 captured_at 倒序）
      const timeline = computed(() => {
        const sorted = [...ledgerNodes.value].sort((a, b) =>
          (b.captured_at || '').localeCompare(a.captured_at || '')
        );
        return sorted.slice(0, 20);
      });

      // 缺陷分布：按 ONNX 5 类（已知 idx 的归入；rule_signoff 节点归入 'rule_signoff'）
      const defectDist = computed(() => {
        const counts = [0, 0, 0, 0, 0, 0];  // 0..4 + rule_signoff
        for (const n of ledgerNodes.value) {
          if (n.tiff_path && n.tiff_path.startsWith('rule_signoff://')) {
            counts[5] += 1;
            continue;
          }
          const idx = n.onnx_class_idx;
          if (typeof idx === 'number' && idx >= 0 && idx <= 4) {
            counts[idx] += 1;
          }
        }
        const max = Math.max(1, ...counts);
        const out = CLASS_LABELS.map((label, i) => ({
          name: label,
          count: counts[i],
          color: CLASS_COLORS[i],
          width: Math.round((counts[i] / max) * 100),
        }));
        out.push({
          name: 'signoff',
          count: counts[5],
          color: '#6e7681',
          width: Math.round((counts[5] / max) * 100),
        });
        return out;
      });

      function formatScore(v) {
        if (v === null || v === undefined) return '—';
        return Number(v).toFixed(1);
      }

      function formatOnnx(idx) {
        if (idx === null || idx === undefined) return '—';
        const label = CLASS_LABELS[idx] || '?';
        return `${label}/${idx}`;
      }

      async function fetchJson(path) {
        const res = await fetch(API_BASE + path);
        if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
        return res.json();
      }

      async function refresh() {
        try {
          const readyData = await fetchJson('/ready');
          ready.value = readyData;
          const ledgerData = await fetchJson('/api/v1/ledger?limit=200');
          ledgerNodes.value = ledgerData.nodes || [];
          if (ledgerNodes.value.length) {
            const sorted = [...ledgerNodes.value].sort((a, b) =>
              (b.captured_at || '').localeCompare(a.captured_at || '')
            );
            latest.value = sorted[0];
          }
          error.value = '';
        } catch (e) {
          error.value = String(e.message || e);
        }
      }

      function startPolling() {
        if (timerId) clearInterval(timerId);
        refresh();
        timerId = setInterval(refresh, refreshSec.value * 1000);
      }

      function stopPolling() {
        if (timerId) clearInterval(timerId);
        timerId = null;
      }

      onMounted(startPolling);
      onUnmounted(stopPolling);

      return {
        ready, ledgerNodes, latest, error, refreshSec,
        stats, timeline, defectDist,
        formatScore, formatOnnx,
      };
    },
  }).mount('#app');
})();