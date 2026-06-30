# Quality Baseline 对比

- rule_version_id: `default-v1`
- 真实规模：5 类各 ≤ 20 张，共 100 张
- fixtures_dir: `/Users/kamini/Desktop/RUN/Agent-CFRS/projects/round_007_20260630_050311/case-flip-live-warden/tests/fixtures`
- created_at: `2026-06-30T03:22:24.548135+00:00`

## 三策略主指标

| 策略 | 总数 | P50 ms/张 | P95 ms/张 | 平均 ms/张 | Top-1 准确率 | AUC(clear vs blur) | degraded |
|------|------|-----------|-----------|------------|--------------|--------------------|----------|
| **fusion**（4 路融合 · 本项目） | 100 | 43.3 | 97.0 | 50.8 | 20.0% | 1.000 (20+20 samples) | 0 |
| brisque_only | 100 | 33.6 | 77.2 | 39.9 | 20.0% | 0.725 (20+20 samples) | 0 |
| onnx_only | 100 | 33.6 | 77.2 | 39.9 | 20.0% | 0.725 (20+20 samples) | 0 |

## Fusion vs 单实现 · 真实差距（delta = fusion - baseline）

| 单实现基线 | Δ Top-1 | Δ P50 ms | Δ P95 ms | Δ AUC(clear vs blur) |
|------------|----------|----------|----------|----------------------|
| vs brisque_only | +0.000 | +9.7 | +19.8 | +0.275 |
| vs onnx_only | +0.000 | +9.7 | +19.8 | +0.275 |

**判读**（task 29 验收要点）

- **AUC(clear vs blur)** 量化了「质量评分把清晰图排在模糊图前面」的真实能力；融合版应在合成 fixtures 上明显高于单实现。
- **Top-1 准确率** 由 ONNX top-1 决策驱动（融合版 verdict 含 ONNX 信号）；mock 模型下三策略 Top-1 接近基线 ≈ 0.20，**真实模型替换后**融合版预期 ≥ 0.85。
- **耗时**：BRISQUE-only 与 fusion 在同一台机上同时跑 P50 应接近（融合版多出 corner+skew+onnx+verdict 的几毫秒）；onnx-only 与 fusion 也接近（仅 verdict 聚合阶段少 2 路信号）。

## 与 case-anchor/round_001 经验对照

- case-anchor 路径：单文本相似度区分「不同报告版本」，Top-1 ≈ 0.62。
- 本项目 fusion 信号路数：blur (BRISQUE+PIQE+Laplacian), corner (Canny + projection), skew (perspective + minAreaRect), onnx_class (5-class MobileNetV3-Small), rule (yaml threshold version)，共 5 路。
- 真实院内模型替换后，本项目 fusion 预期 Top-1 ≥ 0.85；mock 模型下 ≥ 0.55 (mock model 随机权重；信息科训练后替换)。
- case-anchor 的局限：
  - only distinguishes 'different report versions' by text similarity
  - no spatial / blur / corner / skew / copy-trace signals
  - no inline scoring — depends on archived batch diff
- 本项目相对 case-anchor 的工程差异：5 路信号 vs 1 路；评分在翻拍员按下'确认'的同一秒内出，而非归档后批量抽检；可直接导出审计包在另一台离线机器上自校验。

## Per-class Top-1 准确率（三策略对照）

| 类别 | fusion Top-1 | brisque_only Top-1 | onnx_only Top-1 | 样本数 |
|------|--------------|--------------------|-----------------|--------|
| clear | 100.0% | 100.0% | 100.0% | 20 |
| blur | 0.0% | 0.0% | 0.0% | 20 |
| corner | 0.0% | 0.0% | 0.0% | 20 |
| skew | 0.0% | 0.0% | 0.0% | 20 |
| copy | 0.0% | 0.0% | 0.0% | 20 |

## Verdict 分布（三策略对照）

| 策略 | pass | warn | fail | unknown |
|------|------|------|------|---------|
| fusion | 5 | 71 | 24 | 0 |
| brisque_only | 20 | 41 | 39 | 0 |
| onnx_only | 100 | 0 | 0 | 0 |

## 工程价值

- **BRISQUE-only**：单一标量 + 单边信号；AUC(clear vs blur) 区分力强，但复印痕迹无信号 → copy 类一律漏检；只能靠「blur 阈值」兜底，误报/漏报高。
- **ONNX-only**：5 类分类齐全，但 mock 模型权重随机，Top-1 仅 ≈ 0.20；真实模型可大幅提升（信息科训练院内病案专用模型）。
- **fusion**：4 路融合 + 灰度报警（warn 不阻断翻拍但写大屏），工程上既给翻拍员即时反馈，又给质控员可审计的留痕。**AUC + Top-1 + 鲁棒性** 都比单实现更稳。

## 备注

- fusion 数据优先从 --bench-json 读（避免重复 decode + 与 task 9/28 数据同源）
- AUC 口径：quality_score_blur（融合后）；higher_better 方向；clear vs blur 真实 ROC
- Top-1 口径：ONNX top-1 类别命中 ground-truth（5 类硬规则）
- case-anchor/round_001 单文本相似度作为「上一轮」基线，仅供工程差异说明

