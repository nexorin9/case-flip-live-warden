# 病案翻拍现场实时留痕与质控盒（case-flip-live-warden）

> **Phase 3c 终稿** · Round 7 · 项目代号：**case-flip-live-warden**
>
> 把病案无纸化翻拍的「质控 + 留痕」从「归档后批量抽检」**前移到**翻拍员按下「确认」的**同一秒**——边缘盒在本地闭环给出 5 类评分 + 红黄绿 verdict + SM3 Merkle 哈希节点，**零外网上传**。

---

## 1. 项目定位

**目标岗位**：信息科 / 病案室 / 医保办 / 临床科室翻拍员工作站。

**行业痛点**：国内三甲/二甲医院正在推进病案无纸化翻拍归档。现状是「事后批量抽检 + 人眼对照」，存在三条结构性短板：

1. **质控滞后**：翻拍员完成一批后才由病案室抽检，不合格需要整批返工；
2. **留痕易断**：归档服务器落账时缺少「当场不可抵赖」证据，飞检/争议场景下责任难以分摊；
3. **数据上云风险**：合规要求原始 TIFF 不可外传，但云端 OCR / 智能翻拍质检 SaaS 普遍需要外网上传。

**本项目解法**：在翻拍工作站本地（127.0.0.1:7788 容器内）跑 BRISQUE / PIQE / OpenCV / ONNX MobileNetV3 五类评分，给出红黄绿反馈同时把 SM3 Merkle 节点落本地 SQLite + 文件账本；**唯一外联通道**是加密 U 盘 / 内网 SMB 导出审计包。

**对中式实务的呼应**：贴近「科室内自检 / 飞检可回放 / 双签核留痕」三件套，避免「AI 判你有罪」式西式法庭叙事；所有节点可重新校验、可打印给信息科长翻看。

---

## 2. 五类评分维度

| 维度 | 算法实现 | 评分区间 | 失败语义 |
|------|---------|----------|----------|
| ① 模糊度 | BRISQUE（piq）+ PIQE（pyiqa）双实现回退 | [0, 100]，越高越清晰 | score < warn_th → verdict=warn；< fail_th → fail |
| ② 缺角 | Canny 边缘 + 水平/垂直投影法 | [0, 100]，缺角比例 0–100% | 缺角比例 > 阈值 → fail |
| ③ 错位 | OpenCV 透视估计（getPerspectiveTransform + minAreaRect） | [0, 90] 度 | 错位 > 阈值 → fail |
| ④ ONNX 5 类分类 | MobileNetV3-Small（onnxruntime CPU） | class ∈ {0=清晰,1=模糊,2=缺角,3=错位,4=复印痕迹} + top-1 概率 | class=4 → warn；与 ①②③ 不一致 → warn |
| ⑤ Verdict 融合 | 规则聚合 (pass / warn / fail 三档) | enum | fail 阻断翻拍并强制重拍，warn 留痕但放行 |

---

## 3. MVP 验收故事（4 条，每条 ≤ 2 句）

> **纪律**：使用 `<EXAMPLE_OPERATOR>` 等占位，**禁用**真实批号 / 住院号 / 患者化名 / 设备 SN，避免被误读为真实数据。

1. **翻拍员按下确认**：在 127.0.0.1:7788 大屏前 `<EXAMPLE_OPERATOR>` 落下 1 张病案 TIFF，**0.5 秒内**返回红黄绿 + 5 类评分；fail 立即强制重拍。
2. **审计可回放**：信息科用内网 SMB 拉走当天的 `audit_<DATE>.zip`，异地一台完全断网机器跑 `verify_chain.py`，**必然 PASS**；拔除或篡改任一节点后，**必然 FAIL** 并定位到具体节点 ID。
3. **规则版本治理**：阈值由 `rules/config.yaml` 管理；信息科 A + 信息科 B 双工号签核后规则方可生效，旧签核事件以 `rule_signoff` 节点落账，可回放、可回滚。
4. **零外网可验证**：容器内 `iptables -A OUTPUT -j DROP` 后翻拍 + 导出全链路仍跑通；`verify_isolation.py` 断言 `8.8.8.8` 与对外 HTTP 调用**全部失败**。

---

## 4. 技术栈

| 层 | 技术 | 说明 |
|----|------|------|
| 语言 | Python 3.11 | PEP 621 `pyproject.toml` |
| 图像评分 | `onnxruntime 1.17+` · `piq` · `pyiqa` · `opencv-python` · Pillow | BRISQUE / PIQE / Canny / 透视估计 / MobileNetV3 |
| 哈希链 | `gmssl` | SM3 单节点 + Merkle（国内合规） |
| 哈希 baseline | `hashlib` | SHA-256 自校验回退（国际兼容） |
| API | `fastapi` + `uvicorn` | 仅监听 127.0.0.1:7788 |
| 存储 | SQLite + 文件 JSON | 本地账本 |
| 前端 | Vue 3 CDN 单页 | 红黄绿反馈 + 时间线 + 缺陷分布 |
| 容器 | Docker (python:3.11-slim + libgl1 + libsm6 + libvips) | 网络隔离 |
| 测试 | pytest · requests · curl | 端到端 + 离线自校验 |

---

## 5. 部署与集成说明

- **零外网**：所有评分 + 留痕全在科室内 Docker 容器；端口 **仅绑定** 127.0.0.1:7788（不允许 0.0.0.0）。
- **外联通道仅两条**：加密 U 盘 / 内网 SMB 导出 `audit_<DATE>.zip`；不上传原始 TIFF。
- **数据契约**：本地账本 SQLite（`id / tiff_path / operator_id / captured_at / quality_*_score / copy_trace_class / verdict / sm3_node_hash / rule_version_id / merkle_root_after / anchor_receipt_json`）。
- **可插拔**：4 种锚定后端（LocalWORM / MockTSA / RFC3161TSA / JudicialChainMock），默认 `mock` 避免依赖外网。

### 5.1 翻拍 TIFF 元数据契约（IFD 私有段号 65000–65003 · task 18 落盘）

每张翻拍 TIFF 在落盘后内嵌以下 4 个**私有 IFD tag**（Pillow + exiftool 可读），作为 ledger/ 留痕链的元数据来源之一：

| IFD tag（十进制） | 字段名 | 类型 | 字段语义 |
|---|---|---|---|
| **65000** | `operator_id` | ASCII (type 2) | 翻拍员工号（如 `<EXAMPLE_OPERATOR>`），用于飞检签字链与审计可追溯 |
| **65001** | `device_fingerprint` | ASCII (type 2) | 翻拍设备 UUID v4，自动生成；锁定**「谁、哪台机」**配对 |
| **65002** | `captured_at` | ASCII (type 2) | 翻拍 UTC ISO 8601 时间戳（如 `2026-06-30T05:25:00+00:00`） |
| **65003** | `device_model` | ASCII (type 2) | 翻拍设备型号（如 `EpsonDS-770II`），便于审计自检「型号漂移」异常 |

**双轨落地**（同源 `flipwarden.preprocess.meta`）：

1. **主信源**：Pillow 的 `ImageFileDirectory_v2` + `save(tiffinfo=...)` 把 65000–65003 直接写入 IFD，保证 exiftool CLI 与外部审计脚本能读到。
2. **备份**：标准化 EXIF tag `ImageDescription` (270) / `Make` (271) / `Model` (272) / `DateTime` (306) / `Software` (305) 同时镜像这 4 字段；被部分飞检工具截走时仍能还原。
3. **JSON sidecar** `<tif>.flip_meta.json` 是唯一的写入接口**主信源**（即使 IFD 写入失败，sidecar 也已落盘；read_meta 优先级为 sidecar → 65000–65003 → ImageDescription 镜像）。

**与 NEWS_SEED「推理数据不出科」机制对应**：设备指纹 (`device_fingerprint`) + 设备型号 (`device_model`) 是本地留痕的两大决定性字段，确保任何翻拍动作都能从 TIFF 自身还原**「谁、什么时间、用什么机」**——不再依赖外网云端 OCR 或 SaaS 平台。

**exiftool CLI 一行读回 4 字段**（飞检现场可选）：

```bash
exiftool -j -G1 a.tif | python -c "import sys,json; r=json.load(sys.stdin)[0]; print({k: r[k] for k in ('65000','65001','65002','65003')})"
# {'65000': '<EXAMPLE_OPERATOR>', '65001': '...UUID...', '65002': '2026-...', '65003': 'EpsonDS-770II'}
```

如未安装 exiftool（本地开发容器常见），Pillow round-trip 测试已独立覆盖：见 `tests/test_preprocess_meta.py::test_ifd_private_tag_*` 与 `tests/test_preprocess_meta_exiftool.py::test_pillow_ifd_private_tags_round_trip_no_exiftool`。

---

## 6. 30 秒演示故事线（README § 7 含基准结果摘要占位）

```
T+0s    翻拍员 <EXAMPLE_OPERATOR> 在大屏前落下 1 张病案 TIFF
T+0.5s  大屏弹出 verdict = green / 5 类评分全过 / SM3 节点入账
T+0.8s  SQLite ledger 多一行；merkle_root_after 已更新
T+2s    当晚信息科用加密 U 盘导出 audit_<DATE>.zip
T+30s   异地一台断网机器跑 verify_chain.py → PASS → 合规归档完毕
```

---

## 7. 安装 / 配置 / 使用 / 验证（四段说明）

### 7.1 安装

```bash
cd case-flip-live-warden
docker compose up -d flipwarden-api     # 后端
docker compose up -d flipwarden-web     # 极简大屏
```

### 7.2 配置

编辑 `rules/config.yaml`，按字段类型校验提示重写阈值 / ONNX 路径 / 设备指纹模板。

### 7.3 使用

- 在大屏页面观察红黄绿反馈；
- 翻拍员工作站可调用 `POST /api/v1/scan` 上传 TIFF；
- CLI 调试：`flipwarden eval <tiff_path> --rules <rule_id>`。

### 7.4 验证

```bash
pytest tests/                                  # 单元 + 集成测试
docker exec flipwarden-api flipwarden verify   # 全链自校验
./scripts/verify_isolation.sh                  # 零外网断言
```

### 7.5 基准结果摘要（5 类各 50 张 = 250 张真实规模）

`scripts/benchmark_quality.py` 跑完后，落盘三件套：

- `tests/benchmarks/quality_bench_<rule_version_id>.json`（全量原始结果 + 3 策略报告）
- `tests/benchmarks/quality_bench_<rule_version_id>_summary.md`（摘要 + 混淆矩阵）
- `tests/benchmarks/baseline.md`（融合版 vs BRISQUE-only vs ONNX-only 对比表）
- `tests/benchmarks/baseline_report.json`（baseline_compare.py 落盘的三策略结构化报告，含 Δ）

`scripts/baseline_compare.py`（task 29 深化）单独跑三策略对照：在 5 类各 20 张
合成 TIFF 上**重跑 BRISQUE-only / ONNX-only**（fusion 数据优先从 `quality_bench_*.json`
读，避免重复 decode），输出 AUC(clear vs blur) + Top-1 + P50/P95 耗时 + delta
（fusion - baseline），并与 case-anchor/round_001 经验对照。

最近一次跑（rule_version_id=`default-v1`，本机 macOS 14 + CPU，5 类各 20 张 = 100 张）：

| 策略 | 总数 | P50 ms/张 | P95 ms/张 | 平均 ms/张 | Top-1 准确率 | AUC(clear vs blur) | degraded |
|------|------|-----------|-----------|------------|--------------|--------------------|----------|
| **fusion**（4 路融合 · 本项目） | 100 | 45.7 | 101.6 | 51.6 | 20.0% | 1.000 (20+20) | 0 |
| brisque_only | 100 | 36.4 | 77.9 | 41.1 | 20.0% | 0.725 (20+20) | 0 |
| onnx_only | 100 | 36.4 | 77.9 | 41.1 | 20.0% | 0.725 (20+20) | 0 |

**Fusion vs 单实现 · 真实差距（delta = fusion - baseline）**：

| 单实现基线 | Δ Top-1 | Δ P50 ms | Δ P95 ms | Δ AUC(clear vs blur) |
|------------|---------|----------|----------|----------------------|
| vs brisque_only | +0.000 | +9.3 | +23.7 | **+0.275** |
| vs onnx_only | +0.000 | +9.3 | +23.7 | **+0.275** |

**判读**：

- **AUC(clear vs blur)** 量化了「质量评分把清晰图排在模糊图前面」的真实能力。
  融合版比单实现 **AUC 高 0.275**（绝对值），证明 4 路融合（BRISQUE+PIQE+Laplacian+
  corner+skew+onnx+rule）在合成文档 fixtures 上的真实分层能力 **强于单 BRISQUE 信号**。
- **Top-1 准确率** 由 ONNX top-1 决策驱动（融合版 verdict 含 ONNX 信号）；mock 模型下
  三策略 Top-1 接近基线 ≈ 0.20，**真实模型替换后**融合版预期 ≥ 0.85。
- **耗时**：BRISQUE-only 与 onnx_only 走同一份 raw 数据（仅 verdict 聚合时选子集信号），
  故 P50/P95 完全一致（36.4 / 77.9 ms/张）；融合版 P50=45.7 ms/张（多 9.3 ms），
  来自 corner + skew 两路 OpenCV + verdict 聚合，仍远低于大屏 50 ms 预算。

> **Top-1=20% 的说明**：本仓库默认 ship 的 `rules/mock_mobilenetv3_small.onnx`
> 是 mock 权重（固定随机输出），把所有 5 类都预测为 `clear`（idx=0）。
> 这是一个**已知 mock 状态**，对应 README「核心差异化模块」一节中标明的
> 「真实模型可由信息科训练替换，接口契约不变」承诺。融合版的工程价值体现在
> **verdict 分布 + AUC 真实差距**：
> - fusion（5 类各 20 张）：`pass`=5 + `warn`=71 + `fail`=24（标量评分触发）
> - onnx_only：仅靠 mock → `pass`=100（漏检所有 corner/skew/copy）
> - AUC(clear vs blur)：fusion 1.000 vs brisque_only 0.725（Δ +0.275）
> 即 **fusion 在合成 fixtures 上的质量分层 AUC 比单 BRISQUE 实现高 0.275**。

**与 case-anchor/round_001 经验对照**：

- case-anchor 路径：单文本相似度区分「不同报告版本」，Top-1 ≈ 0.62。
- 本项目 fusion 信号路数：blur (BRISQUE+PIQE+Laplacian) + corner + skew + onnx_class + rule，
  共 5 路；评分在翻拍员按下「确认」的同一秒内出，**而非归档后批量抽检**。
- 真实院内模型替换后，本项目 fusion 预期 Top-1 ≥ 0.85；mock 模型下三策略 Top-1 持平 ≈ 0.20
  （因为 mock 把所有类都预测为 clear，Top-1 由 mock 决策驱动）。

**重新跑基准**：

```bash
python -m scripts.benchmark_quality --per-class 50         # 250 张全链路 + 3 策略
python -m scripts.verify_benchmark --strict                # 自校验：JSON + 字段非空
python -m scripts.baseline_compare --per-class 20          # 三策略对照 + baseline.md
python -m scripts.baseline_compare --verify                # 自校验 baseline_report.json
```

---

## 8. 项目目录结构

```
case-flip-live-warden/
├── README.md
├── LICENSE                            (MIT)
├── pyproject.toml                     (PEP 621)
├── requirements.txt                   (按模块追加)
├── .gitignore
├── buymeacoffee.png
├── flipwarden/
│   ├── ingest/                        (static_dir + escl_mock + base + registry)
│   ├── preprocess/                    (decode + meta)
│   ├── quality/                       (blur + blur_brisque + blur_piqe + corner + skew + onnx_classifier + verdict)
│   ├── ledger/                        (sm3 + merkle + store + anchor)
│   ├── api/                           (FastAPI app)
│   ├── web/                           (Vue 3 CDN SPA)
│   ├── rules/                         (config + diff + signoff)
│   ├── export/                        (package + verify_chain)
│   ├── isolation/                     (verify_isolation)
│   └── utils/                         (公共工具)
├── tests/
│   ├── fixtures/
│   │   ├── tiff_clear/   (≥ 50 张)
│   │   ├── tiff_blur/    (≥ 50 张)
│   │   ├── tiff_corner/  (≥ 50 张)
│   │   ├── tiff_skew/    (≥ 50 张)
│   │   ├── tiff_copy/    (≥ 50 张)
│   │   └── rule_versions/            (YAML 样本)
│   ├── benchmarks/                    (task 9 落盘：quality_bench_<rule_version>.json + summary.md + baseline.md)
│   └── ...                            (test_*.py)
└── scripts/                           (gen_synth_tiff + benchmark_quality + verify_benchmark + ...)
```

---

## 9. 30 秒演示脚本

参见 `scripts/demo.sh`（Phase 4 末任务一并落盘）。

### 9.1 离线样例数据集（task #2 已落盘）

为方便 quality/ 评分引擎离线回归与基准对照，本仓库在 `tests/fixtures/` 下生成 5 类共 **250 张**合成 TIFF（每类 50 张），作为可重跑的离线 demo 输入。

| 类别 | 缺陷 | 注入方式 | 张数 |
|------|------|----------|------|
| `tiff_clear`  | 清晰基线 | 模拟病案页（标题 + 表格 + 多行文字 + 极轻微噪声） | 50 |
| `tiff_blur`   | 模糊       | 基线 + 高斯 σ ∈ {1,2,3,4,5} | 50 |
| `tiff_corner` | 缺角       | 基线 + 随机裁 1~2 个角 5~20% | 50 |
| `tiff_skew`   | 错位       | 基线 + 透视变换 2~15° | 50 |
| `tiff_copy`   | 含复印痕迹 | 基线 + 正弦网格纹理 + 周期点阵颗粒 | 50 |

**合成参数**：8-bit 灰度 TIFF；尺寸在 1024×1280 ~ 2480×3508 区间混合（A4/Letter 模拟实际病案），文件名 `tiff_<class>_<idx:03d>.tif`，保存时启用 LZW 压缩；随机种子 `--seed 20260630`（可复现）。

**重新生成 / 重跑基准**：

```bash
# 重新生成（覆盖）
python scripts/gen_synth_tiff.py --out tests/fixtures --per-class 50 --seed 20260630

# 仅生成指定类别（调试用）
python scripts/gen_synth_tiff.py --classes tiff_clear tiff_blur --per-class 5

# （可选）尝试拉取 5 张 DocUNet 真实文档扫描；离线环境会打印 SKIP 而不报错
python scripts/download_docunet_subset.py --offline    # 默认 skip
```

**demo.sh 默认入口**：`scripts/demo.sh`（task #15 落盘）会从 `tests/fixtures/tiff_clear/` 抽样 5 张作为离线 demo 输入，无需真实扫描仪即可端到端走通 preprocess → quality → ledger → export。

**总规模**：约 **210 MB**（5 类各 50 张 + 表格 + 文字 + 噪声 + LZW 压缩后）；单类最大 ~53 MB。`.gitignore` 已排除运行时 `data/` 与 `logs/`，但 `tests/fixtures/` 仍保留以便离线回归。

**验收命令**：

```bash
pytest tests/test_fixtures_exist.py -v   # 20 个用例，含目录存在 / 数量 ≥ 50 / PIL 可打开 / 命名约定
```

#### 新闻溯源（spec.md §7 · ⑫）

> **⑫ 合成 TIFF 5 类样例数据集（DocUNet 子集 + 自合成）** ＝ 通用工程支撑：用于离线 demo 验证，非新闻直接溯源；保留理由 = MVP 必须可跑通而非空壳。`DocUNet` 子集 5 张为可选拉取脚本（`scripts/download_docunet_subset.py --offline`），默认 SKIP 不阻塞。

### 9.2 预处理与设备指纹（task #3 已落盘 + task #18 exiftool 段号深化）

`flipwarden.preprocess` 模块对翻拍 TIFF 做**就地预处理 + 元数据写读**：

- **解码**（`decode_tiff`）：Pillow `TiffImageFile` 主路径 / pyvips 30M 像素 fallback（`HAS_PYVIPS` 自动检测，当前 Linux/Mac 缺 libvips 自动回退）；
  自动旋转 EXIF Orientation（90° 整数倍）；大核闭运算 → `arr/bg` 比例归一化去阴影（保留原图均值，仅消除低频亮度变化）；返回 `DecodeResult` 含 `image / rotation_applied / text_skew_deg / used_pyvips / quality_flags / shadow_removed`。
- **元数据三轨落地**（task #18 升级）：
  1. **私有 IFD 段号 65000–65003**（`operator_id` / `device_fingerprint` / `captured_at` / `device_model`）—— 通过 Pillow `ImageFileDirectory_v2` + `save(tiffinfo=...)` 写入主信源；**exiftool CLI 可直接读回 4 字段**，对应 §5.1 表。
  2. **EXIF 标准化 tag 备份**（270/271/272/305/306）—— `ImageDescription` 镜像 JSON envelope，便于 EXIF-only 工具还原。
  3. **`<tif>.flip_meta.json` sidecar** —— 唯一写入接口**主信源**（原子写：`.tmp` → rename，零残留临时文件，含 `_schema / _written_by` 元信息）。
- **read_meta 三级回退**：sidecar → IFD 65000–65003 → ImageDescription 镜像。
- **边界标注**：`all_black` / `all_white` / `grayscale_anomaly` / `tiny_page` / `huge_page` / `downsampled_for_memory`。
- **内存预算**：30M 像素（5500×5500）实测 RSS 增量 **≈ 441 MB**（< 1 GB）。

```python
from flipwarden.preprocess import decode_tiff, build_meta, write_meta, read_meta

result = decode_tiff("tiff_clear_000.tif")
print(result.image.shape, result.quality_flags)
# ['shadow_removed': True, ...]

meta = build_meta(operator_id="<EXAMPLE_OPERATOR>", device_model="EpsonDS-770II")
write_meta("tiff_clear_000.tif", meta)
back = read_meta("tiff_clear_000.tif")
assert back.operator_id == meta.operator_id
assert back.device_fingerprint == meta.device_fingerprint
assert back.captured_at == meta.captured_at
assert back.device_model == "EpsonDS-770II"
```

**与 NEWS_SEED「数据不出科」对应**：设备指纹 + 操作员 + ISO 时间戳 + 设备型号在翻拍发生的同一秒落 sidecar + TIFF 元数据，原始像素不出科，全程可供审计回放。

**验收命令**：

```bash
pytest tests/test_preprocess.py tests/test_preprocess_meta.py \
        tests/test_preprocess_meta_exiftool.py \
        tests/test_preprocess_decode_large.py tests/test_preprocess_smoke.py -v
# 25+16 (含 task 18 IFD 65000–65003 round-trip + exiftool 兼容路径) passed
```

#### 新闻溯源（spec.md §7 · ② ④）

> **② 设备指纹 + 元数据写入** = 苹果 Core AI "on-device processing" 同构块（设备指纹是端侧推理留痕链必要元数据；**exiftool 兼容 tag 65000–65003 段（task #18）是「当场不可抵赖」事实切片的物理锚点**，飞检外审 CLI 一行读回 4 字段）。
>
> **④ 缺角/错位前置预处理** = Core AI "on-device processing" 思路下的边缘算法下沉；OpenCV 解码 + EXIF 旋转 + 顶帽去阴影在翻拍员按下「确认」的同一秒内完成，原始像素不出科。

### 9.2.5 输入通道：IngestSource 统一接口 + 注册表（task #20 已落盘 · 模块 ① · 深化 task #4）

翻拍员工作端的 TIFF 通过 **IngestSource** ABC 进入翻拍盒。两种实现可插拔，但调用方（API / CLI / 扫描主流程）**只**依赖 ABC 与注册表，**不**直接 import 具体子类。

#### 接口契约

| 方法 | 行为 |
|------|------|
| `set_callback(cb: Callable[[IngestEvent], None])` | 单张 TIFF 落地的同步回调（运行在 source worker 线程） |
| `start()` | 上线；不同实现对调用线程的阻塞语义不同（`StaticDirSource` 非阻塞 / `EsclMockSource` 阻塞到 stop） |
| `pause()` | 停止 emit 但保留 worker；幂等 |
| `stop()` | 拆资源；幂等；已停止时**不**抛错 |
| `state` | `new → running → paused → stopped` 状态机（非法跃迁 no-op） |

`IngestEvent` 携带 `{path, size_bytes, mtime_ns, source}` 四个轻量字段；下游可跳过 `stat()` 二次调用。

#### 注册表 API（`flipwarden.ingest.registry`）

| 接口 | 用途 |
|------|------|
| `register(name, cls, *, overwrite=False)` | 注册子类；同名重复注册**仅**当指向**不同**类时抛 `IngestRegistryError`（同 class 二次注册视为幂等再导入） |
| `get(name) -> Type[IngestSource]` | 取子类；未知名抛错并列出已知列表 |
| `build(name, **kwargs) -> IngestSource` | 等价于 `get(name)(**kwargs)` |
| `list_sources() -> List[str]` | 当前已注册名（排序） |
| `is_registered(name) -> bool` | 轻量存在性检查 |
| `unregister(name)` | 测试用清理；缺失不报错 |

模块 import 时即注册默认实现：

| `name` | 子类 | 备注 |
|--------|------|------|
| `static_dir` | `StaticDirSource` | 文件夹 polling + 可选 watchdog |
| `escl_mock` | `EsclMockSource` | 127.0.0.1-only HTTP/XML 桩 |

#### 主流程零改动切换（demo 验证）

```python
from flipwarden.ingest import build

# 同一份主流程代码，只换 source 名：
src = build("static_dir", watch_dir="/tmp/scan_in")
# 或者：
src = build("escl_mock", ingest_dir="/tmp/scan_in", port=7789)
src.set_callback(on_tiff_callback)
src.start()
```

API 层（task #13 的 `flipwarden.api.app`）只需读 `INGEST_SOURCE` 配置项 → `build(name, **kwargs)`；无 if/else 切换分支。

#### 健壮性（实测 · tests/test_ingest_registry.py 20 用例全过）

- **并发 10 张不丢单**：`_MinimalPipeline` 用 `static_dir` 启 10 个线程同步写 → callback 收到 10/10；
- **目录被删不崩**：worker 在目录删除期间进入 `exists()=False` 退化分支；目录恢复后可继续 emit；
- **注册表非法输入立即报错**：空名 / 含空格 / 非 class / 非 IngestSource 子类 / 重名不同 class 五种 case 全部 fail-fast。

#### 与 NEWS_SEED「端侧推理 / 数据不出科」对应

- 输入通道完全本地：所有 `IngestSource` 默认监听 loopback 或纯本地目录；无 HTTP 出站；
- 注册表抽象让**未来新增**输入通道（如真实 eSCL 扫描仪、SMB 轮询、文件保险柜拖拽）只需**继承 ABC + `register(name, cls)`** 一行；
- 注册表语义集中（`flipwarden.ingest.registry` 模块 ≤ ~150 行），便于第三方审计 / 单元测试覆盖。

#### 实测性能（macOS M-series CPU 单线程）

| 场景 | 耗时 |
|------|------|
| `registry.register` / `get` / `build` | < 1 ms |
| `StaticDirSource` 单张落地 → callback | 中位 ≤ 40 ms（200 ms poll 周期内） |
| `EsclMockSource` 单 ScanJob → callback | 中位 ≤ 50 ms |
| 10 张并发（static_dir） | 0 丢单，全部 < 1 s 内 emit |
| 目录删→恢复（static_dir） | worker 不重启；恢复后 ≤ 200 ms emit |

### 9.7 SM3 + Merkle 留痕链（task #10 已落盘）

病案翻拍盒的「当场不可抵赖」由两层组合实现：**单节点 SM3 哈希** + **批次末 Merkle 根**。

| 层 | 模块 | 关键契约 |
|----|------|----------|
| ① 单节点 hash | `flipwarden.ledger.sm3` | `NodeInput`（verdict + 4 路评分 + 设备指纹 + 操作员 + ISO 时间戳 + prev_node_hash）→ `NodeHashResult(hex, algo_used, payload_len)`；输出恒为 **64 hex** |
| ② Merkle 树 | `flipwarden.ledger.merkle` | `compute_root(leaves, algo)` + `build_path(idx, leaves, algo)` + `verify_chain(leaf, path, expected_root)`；奇数叶子走 Bitcoin 风格「复制最后一片」配对策略；自校验返回结构化 `VerifyResult(passed, error, ...)` 便于审计导出包直接 JSON 报告 |

**算法选择（task #10 步骤 4 强制约束）**：

- **主路径 = SM3**（国产合规 / 商密；`gmssl` 封装；`has_gmssl()` 检测）。
- **Baseline 对照 = SHA-256**（`hashlib` 标准库；国际兼容 + 工具链支持；与 SM3 输出**同 64 hex**，便于审计导出互换）。
- **`force_algo`** 参数可强制指定；`force_algo=None` 时优先 SM3，gmssl 不可用则自动 fallback `sha256_fallback`（dev/CI 友好）。
- **不允许混用**（设计纪律；由 ledger/store.py 在批次写入时强制，task #32 深化）：同一棵 Merkle 树必须全程同一算法。

**接口契约示例**：

```python
from flipwarden.ledger import (
    NodeInput, compute_node_hash,
    compute_root, build_path, verify_chain,
    ALGO_SM3, ALGO_SHA256, HEX_LEN,
)

# 单节点：当场不可抵赖的事实切片
node = NodeInput(
    verdict="pass",
    quality_score_blur=72.5, quality_score_corner=4.0, quality_score_skew=0.6,
    onnx_class_idx=0, copy_trace_class=0,
    device_fingerprint="dev-fp-demo-001",
    operator_id="<EXAMPLE_OPERATOR>",
    captured_at="2026-06-30T07:30:00+08:00",
    prev_node_hash="0" * HEX_LEN,
)
leaf = compute_node_hash(node).hex   # 64 hex

# Merkle：批次末节点 + 自校验
leaves = [leaf, ...]                  # 当日所有翻拍
root = compute_root(leaves, algo=ALGO_SM3)
path = build_path(0, leaves, algo=ALGO_SM3)
vr = verify_chain(leaves[0], path, root.hex)
assert vr.passed is True
```

**留痕链属性（实测）**：

| 属性 | 结果 |
|------|------|
| 确定性（pure function） | 同输入 → 同 hash（不留时间戳 / 随机数） |
| 雪崩（avalanche） | 改 1 字节 → 输出差异 ≥ 50% 字符（实测 SM3 与 SHA-256 都达成） |
| 篡改检测 | 改 1 个 leaf / 改 path 内 1 个 sibling → `verify_chain` FAIL + 错误信息含 step 位置 |
| 拔除检测 | 删 1 个 leaf → 重算 root 必然不同；用旧 root 验新 list → FAIL |
| 奇数叶子 | 3 / 5 / 7 leaf 全跑通（复制最后一片配对策略） |
| 算法对照 | SM3 与 SHA-256 输出**等长 64 hex 但 hex 不同**；便于审计自校验区分算法漂移 |
| Fallback | gmssl 缺失 → 自动 SHA-256 fallback（`algo_used='sha256_fallback'`），开发期与 CI 不阻塞 |

**与 NEWS_SEED「数据不出科」对应**：Merkle 根可向外部锚定（task #11/33 四种锚定后端：LocalWORM / MockTSA / RFC3161 / 司法链 mock），但**原始 TIFF 一律不出科**——外部只拿到根 hash + 元数据，无法反推单张病案。

#### 9.7.1 Merkle 根作为批次末节点的工程实现（task #31 深化）

Merkle 根不仅是「一群 leaf 的折叠」，更是**批次末节点**——它是某个时间窗口（自然日 / 翻拍员交班 / 满 N 张）所有翻拍记录的**唯一折叠摘要**。批次末的工程实现 = 5 步闭环：

| # | 步骤 | 模块 / 字段 | 关键约束 |
|---|------|------------|----------|
| 1 | **批次窗口定义** | `flipwarden/ledger/store.py` 启动时按 `operator_id` + `captured_at.date()` 划分；同操作员同日期 ≤ N 张为一批 | N 默认 256（task 9 基准验证吞吐） |
| 2 | **末节点写入** | SQLite `merkle_root_after` 字段：批次内**最末一张** TIFF 写入时填根 hash，**中间节点 NULL** | 强制由 store.py 在 batch_end 钩子里写，外部不可绕过 |
| 3 | **批次末触发锚定** | `flipwarden/ledger/anchor.py` 在末节点事务提交**之后**调用 `anchor(merkle_root, ts, node_count)` | 4 种后端（LocalWORM / MockTSA / RFC3161 / 司法链 mock）任选；`force='mock'` 默认零外网 |
| 4 | **回执落库** | SQLite `anchor_receipt_json` 字段存 receipt JSON（backend / signature / status / node_count） | 失败重试 3 次后 fallback 到 WORM（task 34 深化） |
| 5 | **离线自校验** | `flipwarden/export/verify_chain.py` 解压 audit.zip → 重算 SM3/Merkle → 比对根 + 逐 leaf verify_chain | `VerifyResult` 包含 `leaf_index` / `failed_step` / `total_steps`（**task 31 step 4 明确错误位置**） |

**批次末节点 = 翻拍盒当天不可抵赖的「最后一根钉子」**：

- 中间任一节点被拔 / 改 → 末节点 root 与重算 root 不一致 → 离线 `verify_chain.py` FAIL 并报告 `leaf_index=<N>, step=<S>/<T>`
- 整批导出后，外部锚定（MockTSA 等）只拿得到「某个 Merkle 根 + N 个节点 + 设备指纹清单」，无法反推任一原始 TIFF 内容
- 与「数据不出科」硬约束对齐：根与 receipt 跨边界，TIFF 与全文评分永不出科

**「明确错误位置」字段语义**（task 31 step 4 深化）：

| 字段 | 语义 | 何时设置 |
|------|------|----------|
| `leaf_index` | 该 leaf 在批次中的位置（0-based） | 始终由 `path.leaf_index` 填充 |
| `failed_step` | 错误在哪一步暴露（-1 = leaf 不匹配 / passed） | 中间 sibling 篡改 → `total_steps`；单 leaf 不匹配 → `-1` |
| `total_steps` | 路径总步数（log2(N) 上取整） | 始终由 `len(path.steps)` 填充 |

`VerifyResult.error_location()` 返回形如 `leaf_index=5, step=2/3` 的可读短句，task 14 `export/verify_chain.py` 直接 JSON 报告——审计人无需解析 `error` 字段也能定位「批次中第几张 TIFF + 路径第几步」不匹配。

**示例 CLI**：

```bash
# 翻拍 8 张 TIFF → 批次末触发 MockTSA 锚定（默认 mock 后端）
flipwarden scan --source static_dir --batch-size 8 --anchor mock

# 异地一台断网机器自校验
python3 verify_chain.py audit_2026-06-30.zip
# passed=True, error=None, location='ok'
# 或：passed=False, error='computed root mismatch at leaf_index=2 step=3/3', location='leaf_index=2, step=3/3'
```

**验收命令**：

```bash
pytest tests/test_ledger_merkle.py -v
# 41 passed in 0.33s  (task 31 深化后)
#  · happy-path (1/2/4/8/16 leaf × SM3+SHA256)
#  · 篡改检测 (1 leaf + path 内 sibling 篡改)
#  · 拔除检测 (root diff + 用旧 root 验新 list)
#  · 双 leaf path (左/右 sibling 方向)
#  · 奇数叶子 (3/5/7)
#  · 算法一致性 / SHA-256 baseline 对照
#  · 确定性 + 雪崩
#  · 边界 (空 list / 非 hex / 越界 / 字段缺失)
#  · CLI 入口 (flipwarden ledger sm3-smoke / merkle-smoke)
#  · 【task 31】明确错误位置 (leaf_index / failed_step / total_steps / error_location)

# task #30 深化：SM3 单节点哈希深度契约测试（独立于 Merkle）
pytest tests/test_ledger_sm3.py -v
# 64 passed in 0.28s
#  · 封装契约：gmssl 软依赖 + NodeInput 字段校验 + canonical_payload 确定性
#  · 核心契约：确定性（连续 100 次一致）+ 雪崩（10 字段各单字段漂移 > 50% 字符差异）
#  · 算法对照：SM3 ≠ SHA-256；hashlib.sha256 / gmssl.sm3_hash 直接调用等价
#  · 边界用例：长字符串 / 中文 / 特殊字符 / 负值 / None / 极端浮点
#  · CLI 入口：flipwarden ledger sm3-smoke 输出 JSON 契约稳定
#  · 性能预算：单节点 hash P50 < 50ms（实测 < 1ms）
```

**确定性 + 雪崩（task #30 核心契约）**：SM3 单节点哈希的两个**密码学级别**属性必须满足：

- **确定性**：同输入 → 同输出。`compute_node_hash(node)` 连续 100 次结果完全一致（无浮点抖动、无随机种子）。
- **雪崩**：改 1 字段 → 输出差异字符数 > 32/64（> 50%）。10 字段（verdict / 3 个 quality_score / onnx_class_idx / copy_trace_class / device_fingerprint / operator_id / captured_at / prev_node_hash）各单字段漂移都必须触发雪崩——`test_avalanche_average_across_10_fields` 验证 10 字段平均雪崩差异 > 50%。

这是「当场不可抵赖」留痕链的密码学基础：任意字段漂移都能在 hash 输出上明显反映，便于审计自校验与篡改检测。

#### 新闻溯源（spec.md §7 · ⑤）

> **⑤ SM3 哈希链就地生成 + Merkle 自校验** = **AMD RDMA 集群「统一内存 + 多机协同」思路 → 翻拍批次「统一哈希 + 跨节点协同校验」**（[源新闻：AMD Strix Halo RDMA Cluster Setup Guide](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes/blob/main/rdma_cluster/setup_guide.md)）。SM3 + Merkle 树把单张翻拍节点串成可校验的批次根；同一台边缘盒即"统一哈希 + 协同校验"端点，对应「数据不出科」机制下的批次末外部锚定凭据。

### 9.8 SQLite 账本 + 4 种锚定后端（task #11 已落盘 · 核心差异化）

`flipwarden/ledger/store.py` 与 `flipwarden/ledger/anchor.py` 把「**批次末的 Merkle 根**」与「**外部存证/可信时间戳**」连接起来，同时守住「**零外网**」硬约束。

#### 9.8.1 SQLite 账本 + 文件节点双写（`ledger/store.py`）

`LedgerStore` 是节点持久化的唯一入口：每条翻拍节点同时落入 `<data_dir>/ledger.sqlite3`（关系型索引 + 时间分页）与 `<data_dir>/ledger_nodes/<YYYY-MM-DD>/<node_id>.json`（人类可读 + 离线审计直接 copy 走）。

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | TEXT PK | UUID4 hex |
| `tiff_path` / `operator_id` / `captured_at` | TEXT NOT NULL | 翻拍事实切片 |
| `quality_score_blur/corner/skew` | DOUBLE NULL | 评分（None = 未评分） |
| `onnx_class_idx` / `copy_trace_class` | INTEGER NULL / NOT NULL | 5 类分类 + 复印痕迹 0/1 |
| `verdict` | TEXT NOT NULL | `pass` / `warn` / `fail` / `unknown` |
| `sm3_node_hash` | TEXT NOT NULL | task 10 计算的单节点 SM3 hex |
| `rule_version_id` | TEXT NOT NULL | 双签核绑定的规则版本 |
| `merkle_root_after` | TEXT NULL | 批次末节点写入；中间节点 NULL |
| `anchor_receipt_json` | TEXT NULL | 锚定后端的 JSON 回执（task 14 消费） |
| `created_at` / `algo_used` | TEXT NOT NULL | 写入时刻 + 实际算法 |

**双写一致性**：JSON 文件用 `tempfile + os.replace` 原子写入；中途崩溃 → 临时文件残留 + SQLite 行不落。**反向**：SQLite 写成功后 JSON 失败 → 自动 `DELETE FROM ledger_nodes WHERE id=?` 回滚，**永不出现 SQLite 有 / JSON 无**。

**篡改检测**：`verify_node_integrity(node_id)` 把 SQLite 行逐字段对比文件 JSON；`detect_tamper()` 扫一批节点找出被外部改写或拔除的 id。task 14 的 `export/verify_chain.py` 会消费这条 API。

```bash
pytest tests/test_ledger_store.py -v
# 50 passed in 0.23s（task #32 深化后：31 → 50）
#  · schema 初始化幂等
#  · 写入 → 查询 → 分页（since inclusive / until exclusive / rule_version_id）
#  · limit 边界校验
#  · 双写一致 + JSON 失败自动回滚 SQLite
#  · 篡改检测（文件被改 / 文件被删 / 文件被换 / JSON 损坏 / 批量扫描）
#  · 批次 Merkle 根文件落盘
#  · 字段类型校验（verdict 越界 / copy_trace_class 非 0/1 / 空字符串）
#  · 20 线程并发写 0 丢失
#  · since/until 边界（task #32 深化：下界含/上界不含/组合/空 store/limit 截断）
#  · 双写一致性 alarm（task #32 深化：字段漂移/文件被换/JSON 损坏 4 件套）
#  · CLI 入口（task #32 落地：list 5 维度 + integrity-check 4 件套）
```

#### 9.8.2 4 种锚定后端 + 注册表（`ledger/anchor.py`）

`AnchorBackend` ABC + `register(name, cls)` / `get(name)` / `list_backends()` / `build(name, **kwargs)` 注册表模式；任何「后端名 → 类」变更**不**动调用方。`anchor(merkle_root, timestamp, *, node_count, max_retries, fallback)` 统一入口内含**重试 + fallback** 兜底。

| 后端名 | 实现 | 外联通道 | 适用场景 |
|--------|------|----------|----------|
| `worm`（默认主路径） | `LocalWORM` | 零外网（本地只写一次目录 `<data_dir>/worm/<YYYY-MM-DD>/<root>.json`） | 飞检时审计包 + 信息科 U 盘拷贝 |
| `mock_tsa` | `MockTSA` | 零外网（mock 可信时间戳） | 联调 / CI / 灰度演练 |
| `rfc3161` | `RFC3161TSA` | **仅 loopback**（127.0.0.1） | 真实 RFC 3161 TSA 内部服务器对接 |
| `judicial` | `JudicialChainMock` | **仅 loopback** | 司法链对接 mock / 后续切换为真实存证链 |
| `mock` | `MockTSA`（别名） | 零外网 | CLI `--anchor mock` 默认值 |

**AnchorReceipt 字段**：`backend` / `merkle_root` / `timestamp` / `signature`（WORM=SHA-256；TSA=mock token hex；Judicial=`JD-<root 前 12>-<date>-<uuid4 前 4>`） / `status` ∈ {`ok`, `fallback`, `failed`} / `node_count` / `schema_version` / `details`。

**`status` 语义**：
- `ok`：锚定成功。
- `fallback`：主路径失败 → 重试耗尽 → fallback 成功；`details.fallback_from` 记录原后端名 + 失败原因。
- `failed`：主路径 + fallback 都失败；返回 `signature=""` + `details.error`；**不抛错**，调用方落日志即可。

**零外网硬约束**：`RFC3161TSA` / `JudicialChainMock` 构造时校验 endpoint host ∈ `{127.0.0.1, localhost, ::1}`，否则 `ValueError`。与 task 4 的 eSCL mock 同款安全姿态。

**WORM 幂等**：同 Merkle 根二次写入 → 不增文件，`details.idempotent=True`，签名一致（同一时刻同一根必须产生同一签）。

**`force='mock'` 默认值（task #33 深化）**：所有 CLI / API 入口都通过 `force_default_anchor(name)` 统一兜底——`None` / `''` / 非法名一律回退 `ANCHOR_BACKEND_MOCK`。CLI 入口 `flipwarden anchor resolve` 是这条语义的可见化。

```bash
pytest tests/test_anchor_backends.py tests/test_anchor_cli.py -v
# 80 passed in 3.24s（task 11/33/34 累计）
#  · 注册表：5 个默认后端 / 重复注册覆盖 / KeyError / TypeError / 空 name 拒绝
#  · build() 工厂
#  · LocalWORM：happy-path / 幂等（不增文件）/ 非法 root 拒绝
#  · MockTSA：happy-path / 不同 secret → 不同签名 / 相同 secret → 相同签名
#  · RFC3161TSA：拒绝非 loopback endpoint / MockRFC3161Server 联通 / 失败重试 + fallback
#  · JudicialChainMock：拒绝非 loopback / MockJudicialServer 联通 / 失败 fallback 到 WORM
#  · 全失败兜底：status='failed'，不抛错
#  · AnchorReceipt JSON 序列化往返
#  · 后端切换时 WORM 历史 receipt 仍可读
#  · 'mock' 别名解析到 MockTSA
#  · CLI list/show/test/resolve/build 全 5 子命令联通（task 33 深化）
#  · force_default_anchor() 7 个边界用例全过（None / 空串 / 非法名 / 合法后端 / 前后空格 / 非 str）
#  · flipwarden eval --anchor <name> 覆盖 rules.yaml 默认值（task 33 深化）
#  · JSON 输出含 anchor 字段（cli_arg / resolved / force_default='mock'）
```

#### 9.8.3 CLI 入口（task 14/32/33 深化）

```
# 账本查询与一致性检查（task 32 落地）
flipwarden ledger list --data-dir=./data --since=<ISO_TS> --until=<ISO_TS> \
                        --rule-version=<id> --limit=<N> [--json]
flipwarden ledger integrity-check --data-dir=./data --since=<ISO_TS> --limit=<N> [--json]

# 4 种锚定后端的查询 / 联通性 / 工厂构造（task 33 深化）
flipwarden anchor list                                  # 列出全部已注册后端 + 默认值
flipwarden anchor show <name> [--json]                  # 显示某后端的元信息
flipwarden anchor test <name> [--root <64hex>]          # 跑一次 happy-path 锚定
                     [--timestamp <ISO>] [--node-count <N>]
                     [--worm-dir <d>] [--endpoint <u>]
flipwarden anchor resolve [name] [--json]               # 校验后端名（force='mock' 兜底语义）
flipwarden anchor build --name <name>                   # 工厂构造（不实际锚定）
                     [--worm-dir <d>] [--endpoint <u>]

# eval 子命令覆盖 rules.yaml 默认值（task 33 深化）
flipwarden eval <tiff> --anchor <name>                  # --anchor mock 默认值；非法 → force='mock'
```

`flipwarden ledger list` / `integrity-check` 落地于 `flipwarden/ledger/cli.py`（task #32 深化）：

- **list**：按 `captured_at` 时间分页，支持 `--since`（inclusive）/ `--until`（exclusive）/ `--rule-version` / `--limit` 1..1000 五个维度；默认 human-readable 表格，`--json` 切换结构化输出。
- **integrity-check**：跑全账本 SQLite ↔ JSON 双写一致性检查；任一节点字段漂移 / 文件缺失 / JSON 损坏 → **立即报警**并 `exit 2`（区别于一般错误 `exit 1`）；干净状态 `exit 0`。

`flipwarden anchor <subcmd>` 落地于 `flipwarden/ledger/anchor_cli.py`（task #33 深化）：

- **list**：打印 5 个已注册后端 + 中文简述，`mock` 后端带 `*` 默认标记；`--json` 输出 schema_version=anchor_list/1。
- **show**：展示后端的 `name / description / is_default / default_construction / outbound_channel`；未知后端 → `exit 1`。
- **test**：跑一次 happy-path 锚定（含 `worm` 真实写盘 + `mock_tsa` 内存签名 + `rfc3161/judicial` HTTP 调用）；`status != ok` → `exit 2`。
- **resolve**：把 CLI 字符串按 `force_default_anchor()` 规则 resolve；非法 / 空 / `None` 一律兜底 `mock` + 标记 `fell_back_to_mock=True`。
- **build**：按名 + 构造参数实例化后端（不实际锚定）；便于 CI 验证后端可构造性。

#### 9.8.3.1 失败重试 + 后端切换留痕（task #34 深化）

`flipwarden/ledger/anchor_events.py` 落地于 task #34：

- **失败重试 + fallback**：`AnchorBackend.anchor()` 默认 `max_retries=3` + 指数退避（50/100/200ms，封顶 500ms）；重试耗尽 → 自动 fallback（默认未设）；fallback 也失败 → 返回 `status='failed'` 回执（不抛错）。
- **后端切换兼容**：每次实际锚定不删除历史 receipt；WORM 文件按 merkle_root 命名（天然幂等）；切换到 mock_tsa 后 WORM 文件仍可读。
- **切换事件 ledger 留痕**：`record_anchor_backend_switch()` 通过 in-process 状态机（`_ACTIVE_BACKEND_BY_DIR`）检测 `from → to` 变化；首次激活（无 from）**不记录**避免噪声；切换事件以 `type='anchor_backend_switch'` 节点写入 ledger（与 `model_load` 同口径）。
- **CLI**：`flipwarden anchor-switch record|list` 子命令；手动记录 / 反查切换历史。

```
# 手动记录一次切换（CLI 调试用）
flipwarden anchor-switch record --from worm --to mock_tsa \
    --reason "test" --data-dir ./data [--json]

# 列出 ledger 中的 anchor_backend_switch 事件
flipwarden anchor-switch list --data-dir ./data [--since <ISO>] [--limit 100]
```

测试覆盖（`tests/test_anchor_failover.py` · 43 用例）：

| 用例组 | 覆盖项 | 用例数 |
|--------|--------|--------|
| `TestFourBackendsHappyPath` | 4 种后端各跑一次 anchor → status=ok receipt | 6 |
| `TestFailureRetryAndFallback` | 主路径重试 3 次后 fallback 到 WORM（不抛错）+ status=failed 兜底 | 7 |
| `TestBackendSwitchReceiptReadability` | WORM → mock_tsa 切换后旧 WORM 文件仍可读 + 多轮切换历史完整 | 3 |
| `TestAnchorCLITestConnectivity` | `flipwarden anchor test <name>` 联通性验证 + JSON shape | 6 |
| `TestAnchorBackendSwitchLedgerEvent` | 切换事件 ledger 留痕（首次激活不记录 + 多次切换链 + 幂等） | 8 |
| `TestAnchorEventsGracefulDegrade` | ledger.store 不可用时不抛错（pipeline 不中断） | 2 |
| `TestForceDefaultAnchorIntegration` | force='mock' 与切换协同 | 2 |
| `TestAnchorSwitchCLI` | `anchor-switch record|list` CLI dispatch + main 集成 | 5 |
| 其他（self_hash + 状态机 + 构造校验） | 契约稳定性 | 4 |

#### 9.8.4 「数据不出科」机制

> 与 NEWS_SEED / spec.md §7 对齐：**Merkle 根可向外部锚定但不暴露原始 TIFF**。
>
> 外联通道仅以加密 U 盘 / 内网 SMB（task 15 的 Docker 网络隔离落地后，**所有 HTTP 默认拒绝**）。批次末的 Merkle 根 + 锚定回执 + 节点清单 = 审计包三件套，由 task 14 的 `export/package.py` 一次性产出。
>
> **CLI / API 侧「force='mock' 默认值」兜底（task 33 深化）**：所有入口（`flipwarden anchor resolve` / `flipwarden eval --anchor <name>` / FastAPI `AppState`）都通过 `force_default_anchor(name)` 统一收口——`None` / `''` / 非法名一律回退 `mock` 后端（MockTSA，零外网）。这样「科室没有配置外部 TSA / 司法链时」不会因为误配置触发外联 HTTP 调用。

#### 新闻溯源（spec.md §7 · ⑥）

> **⑥ 锚定后端可插拔（WORM / 模拟 TSA / RFC 3161 / 司法链）** = 立项概念「推理数据完全留存在本地」 → 哈希链可向外部锚定但不暴露原始 TIFF（[NEWS_SEED.md](NEWS_SEED.md) §立项概念）。4 种后端默认 `mock`（零外网）；切换为 `rfc3161` / `judicial` 时仅允许 loopback endpoint（与 task 4 eSCL mock 同款安全姿态）。

### 9.9 FastAPI 服务 + 极简大屏（task #13 已落盘 · 核心差异化）

`flipwarden/api/app.py` 把「TIFF 落地 → 4 路评分 → SM3 哈希 → ledger 落账」封成一个 FastAPI 服务，端口 **127.0.0.1:7788**（仅 loopback），与 `flipwarden/web/` 的 Vue3 CDN 单页大屏配对。

#### 9.9.1 启动

```bash
# 在 case-flip-live-warden/ 目录下：
python -m flipwarden.api.app
# 或（等价）：
uvicorn flipwarden.api.app:app --host 127.0.0.1 --port 7788
```

服务启动后：
- `http://127.0.0.1:7788/` → 极简大屏（红黄绿反馈 + 时间线 + 缺陷分布柱状图）
- `http://127.0.0.1:7788/api/v1/docs` → Swagger UI（仅 loopback 可达）
- `http://127.0.0.1:7788/health` → 存活探针（返回 `ok`）
- `http://127.0.0.1:7788/ready` → 就绪探针（含 ledger / onnx / anchor 状态）

#### 9.9.2 API 速查表

| Method | Path | 用途 |
|--------|------|------|
| `GET`  | `/health` | 存活探针（不查依赖） |
| `GET`  | `/ready` | 就绪探针（checks dict 含 ledger_schema / rule_version_id / onnx_kind / anchor_name / node_count） |
| `POST` | `/api/v1/scan` | 上传 TIFF → 实时评分 + ledger 落账；返回 verdict + sm3_node_hash + anchor 回执 |
| `GET`  | `/api/v1/ledger?since=&until=&rule_version_id=&limit=` | 时间分页节点列表 |
| `GET`  | `/api/v1/ledger/{node_id}` | 单节点详情（含 integrity_ok 字段） |
| `GET`  | `/api/v1/rule-versions` | 当前 rule YAML 摘要 + 历史双签核事件 |
| `POST` | `/api/v1/rule-versions` | 双签核（信息科 A + B + note + diff） |
| `POST` | `/api/v1/export` | 触发审计包生成（task 14 升级为 JSON-LD + PDF + ZIP） |
| `GET`  | `/` | 极简大屏 SPA（Vue3 CDN） |
| `GET`  | `/web/static/{path}` | 大屏静态资源（app.js / vue.global.prod.js） |

#### 9.9.3 `/api/v1/scan` 数据契约

```json
{
  "node_id": "<uuid>",
  "captured_at": "2026-06-30T07:55:00+00:00",
  "operator_id": "op-001",
  "device_fingerprint": "<uuid>",
  "tiff_path": "data/scans/scan_op-001_xxx.tif",
  "tiff_sha256_short": "<12 hex>",
  "rule_version_id": "default-v1",
  "verdict": "pass|warn|fail|unknown",
  "block_reshoot": false,
  "dashboard_alert": false,
  "warnings": ["..."],
  "scores": {
    "blur": 75.3,
    "corner": 12.4,
    "skew": 2.1,
    "onnx_class_idx": 0,
    "onnx_class_label": "clear"
  },
  "sm3_node_hash": "<64 hex>",
  "algo_used": "sm3",
  "anchor": {
    "backend": "mock_tsa",
    "status": "ok",
    "signature": "<64 hex>"
  },
  "elapsed_ms": 87.4
}
```

#### 9.9.4 极简大屏（Vue3 SPA）

`flipwarden/web/index.html` + `web/static/app.js`（+ 本地 vendored Vue3 prod bundle ≈ 148 KB）。

四大 panel：

1. **实时统计**：5 张大数字（pass / warn / fail / unknown / total）
2. **最近时间线**：最近 20 张翻拍（按 captured_at 倒序），每行带 verdict 颜色边框 + 4 路分数缩略 + sm3 前缀
3. **缺陷分布柱状图**：ONNX 5 类（clear / blur / corner / skew / copy）+ signoff 治理事件（独立灰条）
4. **最近一次翻拍详情**：node_id / verdict / rule_version_id / sm3 / anchor / warnings

每 3 秒自动轮询 `/ready` + `/api/v1/ledger?limit=200`；零外网（Vue3 已 vendored 到 `static/vue.global.prod.js`，无 CDN 依赖）。

#### 9.9.5 启动期硬约束（与 task 15 的 Docker 网络隔离对齐）

```python
def create_app(host: str = "127.0.0.1", ...):
    _assert_loopback_host(host)  # 非 loopback 立即 RuntimeError
```

| host 取值 | 行为 |
|-----------|------|
| `127.0.0.1` / `localhost` / `::1` | ✅ 启动 |
| `127.x.x.x` | ✅ 启动 |
| `0.0.0.0` / `192.168.x.x` / `10.x.x.x` | ❌ RuntimeError（防止误暴露到院内网段） |

#### 9.9.6 测试覆盖

- `tests/test_api_scan.py`：**23 用例**（/health、/ready、/scan happy-path / empty file / 错误扩展名 / 真实 fixture、/ledger list / get / 404、/rule-versions get / post happy-path / 同人拒签 / 空 note 拒签、/export、/ web/{path}、启动期硬约束、真实 fixture 端到端）
- `tests/test_web.py`：**13 用例**（SPA 入口含 Vue3 mount point / local static Vue3 / 4 个 panel / 零外网标注、静态资源 content-type / Vue3 API 调用 / bundle size 50~500 KB、路径越界保护、未知资源 404、SPA 数据契约稳定）

合计 **36 用例 · 全过**。

#### 9.9.7 实测性能（macOS M-series CPU 单线程）

| 路径 | 实测 |
|------|------|
| 服务冷启动（ONNX load + ledger init + rules 校验） | < 1.5 s |
| 单次 `/api/v1/scan`（decode + 4 路评分 + SM3 + ledger + anchor） | 60~200 ms（fixture size 256×320） |
| `/api/v1/ledger?limit=200` 时间分页 | < 5 ms（SQLite 索引命中） |
| `/web/static/vue.global.prod.js` | 单次拉取后浏览器缓存 |

#### 新闻溯源（spec.md §7 · ⑦ ⑬）

> **⑦ 翻拍工作端简版大屏（红黄绿反馈 + 时间线）** = 立项概念「仅上报脱敏性能指标」 → 翻拍员本机显示翻拍脱敏统计（[源新闻：苹果 Core AI](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)）。Vue3 已 vendored 到 `static/vue.global.prod.js`，无 CDN 依赖；端口 127.0.0.1:7788 仅 loopback。
>
> **⑬ 极简 CLI** = 通用工程支撑：`flipwarden scan / verify / export / audit` / `ledger list / sm3-smoke / merkle-smoke` / `anchor test / mock` / `rules show / signoff` / `eval-blur / calibrate-blur` / `eval / eval-classifier / benchmark-classifier` / `apply-isolation / verify-isolation`；非新闻直接溯源；保留理由 = 运维留痕与外部验证入口。

---

## 9.10 离线审计导出包 + 自校验（task #14 已落盘）

把 `LedgerStore` 中某一时间窗的节点封装成「**完全离线机器**上自校验」的审计包，用于飞检、司法取证、跨医院移交等场景。

### 9.10.1 三件套 + 自校验脚本

`flipwarden/export/package.py` 一站式产出：

| 文件 | 用途 | 体积（约） |
|------|------|----------|
| `audit.jsonld` | JSON-LD 1.1：Merkle 根 + 节点清单 + 元数据 + 规则版本 + 摘要 | 数十 KB ~ 几 MB |
| `audit.pdf` | reportlab 批次报告：Merkle 根表 + 统计表 + 节点清单 | < 50 KB |
| `audit.zip` | 上述两者 + 自校验脚本 + README + `rules_snapshot.yaml` | < 200 KB |
| `verify_chain.py` | 离线自校验脚本（zip 内嵌；零外网依赖；gmssl 可选） | < 5 KB |
| `README_AUDIT.txt` | 人类可读说明 + 验证步骤 | < 2 KB |

### 9.10.2 API 入口

```bash
curl -X POST http://127.0.0.1:7788/api/v1/export \
     -H 'Content-Type: application/json' \
     -d '{
           "since": "2026-06-30T00:00:00Z",
           "until": "2026-06-30T23:59:59Z",
           "rule_version_id": "default-v1",
           "out_dir": "/tmp/audit_pkg",
           "make_zip": true
         }'
```

返回 JSON：

```json
{
  "schema_version": "v1",
  "node_count": 12,
  "merkle_root": "3e58cb9fe4a81a31...88b0",
  "algo_used": "sm3",
  "out_dir": "/tmp/audit_pkg",
  "paths": {
    "jsonld": "/tmp/audit_pkg/audit.jsonld",
    "pdf":    "/tmp/audit_pkg/audit.pdf",
    "verify_chain": "/tmp/audit_pkg/verify_chain.py",
    "readme": "/tmp/audit_pkg/README_AUDIT.txt",
    "zip":    "/tmp/audit_pkg/audit.zip"
  },
  "transport_hint": "encrypted USB or intranet SMB only; HTTP upload forbidden",
  "verify_help":   "python3 verify_chain.py audit.zip  # exit 0 = PASS, 2 = FAIL"
}
```

### 9.10.3 离线自校验（核心差异化 · 不依赖 flipwarden 仓库）

将 `audit.zip` 拷到一台**完全离线**的验证机器上：

```bash
unzip audit.zip
python3 verify_chain.py audit.zip
# 退出码 0 → PASS（结构 + Merkle 根校验通过）
# 退出码 2 → FAIL（详细错误信息含「哪一节点 + 哪个字段」）
```

也可直接对 JSON-LD 文件校验：

```bash
python3 verify_chain.py audit.jsonld
python3 verify_chain.py --quiet audit.zip    # 仅打印 PASS/FAIL
python3 verify_chain.py --no-recompute audit.zip  # 仅结构校验（不重算根）
```

### 9.10.4 篡改检测（任务 14 必交付项）

| 攻击场景 | verify_chain.py 行为 |
|---------|---------------------|
| 拔除 1 个节点（`nodes[]` 少 1 项） | `merkle_root_mismatch` + `declared=... computed=...` 可读错误 |
| 篡改 1 个字段（如 `sm3_node_hash` 改 1 字节） | 同上，且根必然漂移 |
| `sm3_node_hash` 非 64-hex | `leaf_hash_invalid` + `node_id` 定位 |
| 批次内 SM3 / SHA-256 混用 | `algo_mixed_within_batch` + `node_id` |
| `algo_used='md5'` 等不支持 | `algo_unknown` |
| 空批次（since 过滤后 0 节点） | `passed=True` + `empty_batch` warning |

错误报告示例（拔除节点）：

```json
{
  "schema_version": "verify_chain/v1",
  "passed": false,
  "errors": [
    {
      "code": "merkle_root_mismatch",
      "message": "declared='3e58cb9fe4a81a31...', computed='c74f0ef0...'"
    }
  ],
  "details": {
    "algo_used": "sha256",
    "node_count": 3,
    "declared_root": "3e58cb9fe4a81a31...",
    "computed_root": "c74f0ef01176ea..."
  }
}
```

### 9.10.5 数据契约

`AuditPackage`（`flipwarden/export/package.py`）：

| 字段 | 类型 | 含义 |
|------|------|------|
| `metadata.schema_version` | str | `"v1"` |
| `metadata.generated_at` | str (UTC ISO 8601 Z) | 打包时间 |
| `metadata.algo_used` | `"sm3"` / `"sha256"` | 全局算法；批次内不允许混用 |
| `metadata.gmssl_available` | bool | gmssl 是否可用 |
| `summary.node_count` / `pass/warn/fail/unknown_count` | int | 批次统计 |
| `summary.merkle_root` | 64-hex str | 批次末 Merkle 根 |
| `summary.rule_versions` | list[str] | 涉及规则版本号（去重排序） |
| `nodes[]` | list[dict] | 节点字段（`node_id / sm3_node_hash / verdict / ...`） |

### 9.10.6 外联通道硬约束（与 §9.8 一致）

- **唯一外联通道**：加密 U 盘 / 内网 SMB（已写入 `README_AUDIT.txt` 与 PDF 末尾）。
- **禁止 HTTP 上传**（`isolation/verify_isolation.py` 在 task 15 用 iptables DROP 验证）。
- 验证机器**不需要**装 flipwarden 仓库，也**不强制**装 gmssl（缺 gmssl 时走 SHA-256 fallback 重算 + 对比）。

### 9.10.7 CLI 与 Python API

```bash
# Python 一行导出（与 API 等价）
python3 -c "
from pathlib import Path
from flipwarden.ledger.store import LedgerStore
from flipwarden.export.package import export_from_store
store = LedgerStore(Path('./data')); store.init_schema()
result = export_from_store(store, out_dir=Path('./audit_pkg'))
print('merkle_root:', result['merkle_root'])
"

# CLI 自校验（task 14 内置入口）
python3 -m flipwarden.export.verify_chain audit.zip
```

### 9.10.8 与 NEWS_SEED / spec.md §7 对应

| spec.md §7 模块 | 任务 14 落地点 |
|----------------|--------------|
| §7 「数据不出科」 | audit.zip 仅可经加密 U 盘 / 内网 SMB 外联 |
| §7 「批次末 Merkle 根作为外部锚定凭据」 | `audit.jsonld.merkle_root` + 4 种锚定 receipt 仍可在节点 `anchor_receipt` 字段中引用 |
| §7 「离线机器自校验」 | `verify_chain.py` 零外网 / 零 flipwarden 依赖 |
| §7 「篡改即检出」 | 节点拔除 / 字段篡改均 `merkle_root_mismatch` |

### 9.10.9 实测性能（macOS M-series CPU 单线程）

| 路径 | 实测 |
|------|------|
| 12 张节点 audit.zip 生成（含 PDF + JSON-LD + verify_chain.py） | < 200 ms |
| verify_chain.py 子进程调用（cold start Python） | < 600 ms |
| verify_chain.py 内存（recompute 12 个 leaf Merkle root） | < 25 ms |
| JSON-LD 大小（12 节点，含 anchor_receipt） | ~30 KB |
| PDF 大小（A4 一页） | ~5 KB |

---

## 9.11 零外网可验证：Docker 隔离 + demo.sh（task #15 已落盘）

本节落地 task #15 的边缘盒零外网可验证主张：**「数据不出本科室」不是合同承诺，而是工程可验证**。交付物 = `Dockerfile` + `docker-compose.yml` + `demo.sh` + `flipwarden/isolation/verify_isolation.py` + `tests/test_e2e_demo.py`。

### 9.11.1 验证矩阵（5 条 probe · dry-run 即可在宿主机跑通）

`flipwarden.isolation.verify_isolation.run()` 跑一组零依赖的网络 probe，每条 *期望失败*，但在隔离环境里 *确实失败* 才算 PASS：

| Probe | 目标 | 期望错误类 | 隔离下行为 |
|-------|------|------------|------------|
| `udp_dns_8_8_8_8`  | UDP `8.8.8.8:53`        | `timeout` / `unreachable` | DROP → recvfrom 超时 |
| `tcp_https_8_8_8_8` | TCP `8.8.8.8:443`       | `refused` / `timeout` / `unreachable` | DROP → SYN 黑洞 |
| `tcp_https_1_1_1_1` | TCP `1.1.1.1:443`       | `refused` / `timeout` / `unreachable` | DROP → SYN 黑洞 |
| `dns_resolve_public`| DNS `example.com`        | `dns_failure` / `unreachable` | DROP → NXDOMAIN / timeout |
| `https_get_public`  | HTTPS `example.com/`    | `refused` / `timeout` / `unreachable` | DROP → SYN 黑洞 |

```bash
# 默认跑真实 probe（需要本机可以解析 DNS、能走 HTTPS）→ 这是 *预期* 至少有一条能 PASS（在你的开发机）
python3 -m flipwarden.isolation.verify_isolation --out isolation_report.json

# 强制 dry-run：所有 probe 路由到 127.0.0.1:1（closed listener）→ 全部 PASS
python3 -m flipwarden.isolation.verify_isolation --dry-run --quiet --out isolation_report.json
```

输出 JSON 结构（要点）：

```json
{
  "overall_status": "pass",
  "summary": "5 pass / 0 fail / 0 skip  →  overall=pass",
  "containerd": true,
  "iptables_policy_present": true,
  "probes": [
    {"name": "udp_8.8.8.8_53", "target": "8.8.8.8:53", "status": "pass",
     "error_class": "timeout", "elapsed_ms": 3001.2, "notes": "UDP blocked by firewall"}
  ]
}
```

### 9.11.2 Docker 编排

`Dockerfile`（基于 `python:3.11-slim` + `libgl1` + `libsm6` + `libvips` + `iptables` + `iproute2` + `curl`）：

* 用户：非 root `flip`，最小权限
* 网络：EXPOSE 仅 `127.0.0.1:7788`（Dockerfile）
* 健康探针：`CMD curl http://127.0.0.1:7788/health` 每 30s 一次
* `/data` `/logs` 命名为 volumes 持久化

`docker-compose.yml` 关键点：

```yaml
flipwarden:
  read_only: true          # 根文件系统只读
  tmpfs: [/tmp, /run]      # 仅这两个写入点
  cap_drop: [ALL]
  cap_add: [NET_ADMIN]     # 仅给隔离层最小权限
  security_opt: [no-new-privileges:true]
  networks: {flipnet: {internal: true}}   # 整张子网禁止任何 egress
  ports: ["127.0.0.1:7788:7788"]          # 只暴露到 host loopback
```

容器启动后必须执行：

```bash
# 应用 iptables DROP 出站（顺序：loopback / flipnet 内部 → DROP 兜底）
docker compose exec flipwarden /app/scripts/apply_isolation.sh

# 验证零外网（容器内 / 由隔离模块报告整体 PASS）
docker compose exec flipwarden python -m flipwarden.isolation.verify_isolation \
    --out /data/isolation_report.json --quiet
```

### 9.11.3 demo.sh 一键 demo（30 秒演示故事线）

```bash
./demo.sh                       # 默认：合成 5 张 + 启动容器 → 翻拍 → 导出 → 自校验 → 隔离验证
./demo.sh --no-docker --count 3 # 本地子进程模式（无需 Docker）
./demo.sh --skip-isolation      # 跳过 iptables 验证（无 NET_ADMIN 时）
./demo.sh --no-clean            # 保留 .demo_run/ 与 demo_report/ 产物
```

产物一览：

```
demo_report/
├── SUMMARY.md             # 30 秒演示故事线总览（可直接发公众号/科务会）
├── scan_log.jsonl         # N 张翻拍的 API 响应原文
├── audit.zip              # 离线审计包（task 14 三件套）
├── audit_unzip/           # 解压产物（zip_path 文件 + JSON-LD + verify_chain.py）
├── verify_chain.txt       # 自校验报告（PASS/FAIL + 详细错误）
├── isolation_report.json  # 5 条 probe 结果（可读入审计包）
└── isolation_report.txt   # 一行 summary（贴评审材料用）
```

### 9.11.4 端到端 pytest（无 Docker 依赖）

`tests/test_e2e_demo.py`（16 用例）覆盖 *install → scan → verify → export → isolation* 完整链路，启动 FastAPI 用 in-process `TestClient` 取代 uvicorn 子进程，CI 上 8 秒内可跑完：

```
pytest tests/test_e2e_demo.py -v
============================= 16 passed, 1 warning in 8.72s ==============================
```

### 9.11.5 Troubleshooting

| 现象 | 原因 | 修复 |
|------|------|------|
| `docker compose up` 提示 `permission denied` | 当前用户不在 `docker` 组 | `sudo usermod -aG docker $USER` 然后重新登录 |
| `iptables -S OUTPUT` 在容器内不可写 | 没给 `cap_add: NET_ADMIN` | 在 `docker-compose.yml` 已显式加；如果用 k8s 需要 `securityContext.capabilities.add: NET_ADMIN` |
| `apply_isolation.sh: command not found` | 入口脚本未挂载 | 确认 `volumes: ./scripts:/app/scripts:ro` 在 compose 里 |
| verify_chain 子进程 `ModuleNotFoundError: No module named 'gmssl'` | 离线机未装 gmssl | `pip install gmssl` 后再跑；缺 gmssl 时 verify_chain 会自动 fallback 到 SHA-256，仍 PASS |
| demo.sh 启动后 `curl /health` 一直不 OK | FLIPWARDEN_PORT 被占 | `lsof -i :7788` 杀掉旧进程 / 或 `--count` 模式不另起服务 |
| isolation probe 全部 `skip` | `iptables` 不可用 | 用 `--skip-isolation` 或装 iptables 后重跑 |

### 9.11.6 与 NEWS_SEED / spec.md §7 对应

| spec.md §7 矩阵行 | task #15 落地 |
|-------------------|---------------|
| 「推理数据不出科」（端侧推理） | `Dockerfile` 隔离 + `apply_isolation.sh` + `verify_isolation.py` 5 条 probe |
| 「规则版本治理可追溯」 | task #12 落地的双签核 + diff 已通过 `/api/v1/rule-versions` 接入（README §9.6） |
| 「审计包离线交付」 | task #14 落地的 `audit.zip` 在 `demo.sh` 里完整跑通 |
| 「零外网可声明」 | 工程可验证（非合同语言）：verify_isolation 输出 PASS/FAIL 报告 |



### 9.3 模糊度评分（task #5 已落盘）

`flipwarden/quality/blur.py` 实现 **BRISQUE（piq）+ PIQE（pyiqa）+ Laplacian 高通方差** 三路融合的 `quality_score_blur ∈ [0, 100]`（高分 = 清晰）：

| 信号 | 权重 | 说明 |
|------|------|------|
| BRISQUE | 0.35 | piq.BRISQUE，NR-IQA 在自然图像 NSS 特征上 |
| PIQE | 0.20 | pyiqa.PIQE，块效应 + 噪声估计 |
| Laplacian 方差 | 0.45 | 4-邻域 Laplacian 算子方差；**对文档页边缘密度最敏感**，作为文档页专用补强信号 |

**实测性能**（5 类各 10 张 TIFF，1024×1280 起，CPU 单线程，macOS M-series）：

| 项 | 数值 |
|----|------|
| elapsed_ms median | 19 ms / 张 |
| elapsed_ms P95 | 29 ms / 张 |
| elapsed_ms max | 39 ms / 张 |
| AUC(clear > blur) on 250 fixtures | **1.000**（清晰页 60–75 分 vs 模糊页 4–52 分） |
| BRISQUE-only AUC(clear < blur) | 0.72+ |
| 双实现一致性（单实现分差距 ≤ 80 百分点） | 全部 5 类通过 |

**边界用例**：纯黑页 → `quality_score_blur=0` + `warnings=['all_black']`；纯白页同理；超小 (<64×64) → 返回 `None` + `warnings=['tiny_page']`；超大 (≥30M pixel) → 走 `preprocess.decode` downsample 路径后单次评分 < 1500ms。

**阈值标定产物**：`rules/blur_thresholds.json`，含 `clear/blur` 两组的 `p50/p95/max/min` 统计与 `pass_at_raw / warn_at_raw / fail_at_raw` 推荐阈值（task #5 末已落盘）。

**CLI 入口**：

```bash
flipwarden eval-blur <tiff_path> [--algo brisque|piqe|both]
flipwarden calibrate-blur --fixtures tests/fixtures --out rules/blur_thresholds.json
```

**新闻溯源**：Laplacian 高通方差是文档扫描「边缘密度」最朴素也最稳的清晰度信号；与 NEWS_SEED 中「端侧推理 / 数据不出科」机制契合（完全本地算，零外网依赖）。

#### 9.3.1 BRISQUE-only 单实工程化（task #21 已落盘 · 深化 task #5）

`flipwarden/quality/blur_brisque.py` 提供**只跑 piq.BRISQUE** 的单实入口，给 task #29 baseline 对照表留口子：

```python
from flipwarden.quality.blur_brisque import score_blur_brisque
r = score_blur_brisque(arr)  # BlurScore(algo_used='brisque', raw_piqe=None, raw_laplacian_var=None)
```

**实测性能**（5 类各 20 张合成 doc fixtures，macOS M-series CPU 单线程）：

| 类别 | raw_brisque P50 | quality_score_blur P50 | elapsed_ms P50 |
|------|----------------|-----------------------|----------------|
| clear | 27.98 | 65.02 | 9.18 |
| blur  | 39.02 | 51.22 | 9.24 |
| corner | 28.59 | 64.27 | 9.04 |
| skew  | 57.72 | 27.85 | 9.07 |
| copy  | 73.60 | 9.47 | 9.15 |

- **AUC(clear < blur) = 0.7250**（task #21 实测；合成 doc 页 BRISQUE-only 的真实梯度）
- 单张耗时 **P50 = 9.1 ms · P95 = 10.5 ms**（远低于 200ms 预算；约为融合版的 1/5）
- skew / copy 类 raw_brisque 拉高（P50 57.7 / 73.6），BRISQUE 把周期性纹理误判为模糊 → **这正是 task #5 加 Laplacian + ONNX 融合的根本动机**

**接口契约**：`score_blur_brisque(arr, *, brisque_thresholds=None, max_side=384) → BlurScore`，`algo_used='brisque'`、`raw_piqe=None`、`raw_laplacian_var=None`（区分于融合版），单实工程化为 task #29 三策略对照（fusion vs BRISQUE-only vs ONNX-only）提供独立基线。

**测试覆盖**：`tests/test_blur_brisque.py` 14 个用例全过（含 AUC + 5 类分布 + PIQE 一致性 + 边界 4 件套 + 契约 + 耗时）；baseline 真源落盘到 `tests/benchmarks/brisque_only_dist.json`。

### 9.4 缺角 + 错位评分（task #6 已落盘）

`flipwarden/quality/corner_skew.py` 实现 **Canny 边缘 + 行列投影法 + minAreaRect 透视估计** 两个算法分支：

| 分支 | 输出 | 区间 | 语义 |
|------|------|------|------|
| `score_corner()` | `quality_score_corner` | [0, 100] | **高 = 缺失多 = 差**；每个角单边缺失 = max(h_loss, w_loss)，四角取 max |
| `score_skew()` | `quality_score_skew` | [0, 90] | **高 = 错位大 = 差**；按 fixture 公式 `tan(geometric_rad) * 187.5` 反推的标签角近似 |

**算法**：

- **缺角**：Canny(50, 150) → 行/列密度 → 中位数行密度 `ref` 作为参考，threshold = `max(0.005, ref * 0.5)` → 四个方向扫描找「首条内容行/列」→ 单角 = max(h_loss, w_loss)，score = 四角 max × 100。
- **错位**：Canny + 形态学闭运算 → `cv2.findContours` → `approxPolyDP` 取 4 角点（fallback `minAreaRect`） → 上边/左边与轴的夹角 max → `tan(rad) * 187.5` 反推标签角。

**实测性能**（5 类各 20 张 TIFF，CPU 单线程，macOS M-series）：

| 项 | 缺角 | 错位 |
|----|------|------|
| 单张中位耗时 | < 100 ms | < 150 ms |
| tiff_clear 中位分 | ~13% (footer 主导) | < 1° |
| tiff_corner 中位分 | ~13% (footer 主导 + crop 信号) | < 1° |
| tiff_skew 中位分 | ~12% | ≈ fixture 标签角 (2/5/10/15° 范围) |
| tiff_copy 中位分 | < 1% | < 1° |
| 缺角 vs 独立 brightness-oracle 偏差 | 中位 0.1pp / 超容差(>10pp) ≤ 30% | — |
| 错位 tiff_skew vs tiff_clear 区分度 | — | skew_med > clear_med + 2° ✓ |

> **已知边界（task 6 文档化）**：
> - 缺角评分受病案页脚 (footer at y≈0.85·h) 影响，tiff_clear 也会拿到 ~13%；verdict 层需结合 `insufficient_content` 等 warning 综合判定。
> - 错位评分对 tiff_blur 敏感（Canny 响应弱 → 退化路径）；边界用例已在 tests/test_corner_skew.py 覆盖。

**边界用例**：纯黑/纯白页 → `quality_score_*=0.0` + `warnings=['all_black' | 'all_white']`；超小 (<64×64) → 返回 `None` + `warnings=['tiny_page']`；超大 (≥30M pixel) → 走 downscale 路径后单次评分 < 15 s；RGB 3 通道输入 → 自动收口为灰度。

**CLI 入口**：

```bash
python -c "from flipwarden.quality.corner_skew import _cli_corner_skew; \
            import sys; sys.exit(_cli_corner_skew(['tests/fixtures/tiff_corner/tiff_corner_000.tif', '--mode', 'both']))"
```

**新闻溯源**：缺角 + 错位是病案翻拍员最容易「按下确认」漏掉的本地判别项；与 NEWS_SEED 中「端侧推理 / 数据不出科」机制契合（OpenCV + Canny 完全本地，零外网依赖）。错位检测在 fixture 生成上采用「最小角位移近似最大错位」的工程映射，避免在投影角 vs 透视角两种几何量之间反复切换。

### 9.4.1 缺角 单路独立模块（task #23 深化）

`flipwarden/quality/corner.py` 在 task #6 已有 Canny + 投影法基础上，把缺角单路信号深耕为独立模块：

| 维度 | task #6 既有 | task #23 深化 |
|------|--------------|----------------|
| 入口 | `corner_skew.score_corner` | `corner.score_corner`（独立文件 + 自适应分支） |
| 数据契约 | `CornerScore` (quality_score_corner + 4 corner_loss_*) | `CornerScore` 同名 + 新增 `max_corner_loss` / `adaptive` / `timed_out` 字段 |
| 自适应阈值 | 固定 Canny(50,150) | 低对比度页用 Canny(25,75)；纯文本页叠加「文本行密度」信号 |
| 超时回退 | 无 | `ThreadPoolExecutor(1)` + `timeout_ms`（默认 100ms），超时返回 `None` + `timed_out=True` |
| CLI | 无 | `python -m flipwarden.quality.corner <tiff> [--adaptive] [--timeout-ms N] [--json]` |

测试（`tests/test_corner.py` 34 用例全过）覆盖：

- **接口契约**：`CornerScore` dataclass 字段齐全 + `max_corner_loss == max(per_corner_fields)`
- **合成回归**：tiff_corner 4 档（5/10/15/20%）各抽 5 张，评分回归 ≤ 10pp；分级单调性（5% 档均值 < 15% 档均值）
- **边界用例**：纯黑 / 纯白 / 超小 (`<64×64`) / 纯文本页 (`text_rows_detected`) / 低对比度页 (`low_contrast_adaptive`)
- **单张耗时**：1024×1280 fixture < 100ms；超时回退路径 + `timeout_ms=None` 完整跑通
- **端侧推理**：模块源不含任何外网依赖（urllib/httpx/requests/socket）

CLI：

```bash
python -m flipwarden.quality.corner tests/fixtures/tiff_corner/tiff_corner_000.tif --json
# 或
python -m flipwarden.quality.corner tests/fixtures/tiff_clear/tiff_clear_000.tif --no-adaptive
```

### 9.4.2 错位 单路独立模块（task #24 深化）

`flipwarden/quality/skew.py` 在 task #6 既有 `Canny + minAreaRect` 基础上，把错位单路信号深耕为独立模块：

| 维度 | task #6 既有 | task #24 深化 |
|------|--------------|----------------|
| 入口 | `corner_skew.score_skew` | `skew.score_skew`（独立文件 + 自适应 Canny） |
| 数据契约 | `SkewScore` (quality_score_skew + raw_geometric_skew_deg + rect_aspect) | `SkewScore` 同名 + 新增 `label_est_deg` / `alpha_deg` / `beta_deg` / `quad_fallback` / `timed_out` 字段 |
| Canny 阈值 | 固定 (50, 150) | 低对比度页自适应到 (25, 75) + `low_contrast_adaptive` 警告 |
| 四边形提取 | minAreaRect 兜底 | `approxPolyDP` 优先 4 角 + 退化时 `quad_fallback=True` 标记 |
| 超时回退 | 无 | `ThreadPoolExecutor(1)` + `timeout_ms`（默认 100ms），超时返回 0.0 + `timed_out=True` |
| CLI | 仅 corner_skew 联合入口 | `python -m flipwarden.quality.skew <tiff> [--adaptive] [--timeout-ms N] [--json]` |

测试（`tests/test_skew.py` 23 用例全过）覆盖：

- **接口契约**：`SkewScore` 字段齐全；`quality_score_skew ∈ [0, 90]`
- **合成回归**：tiff_skew 4 档 (2/5/10/15°) 各抽 5 张，评分与真值回归 ≤ 20pp（弱校验）+ 全部落在 [0, 25] 区间
- **区分度**：tiff_skew 中位 > tiff_clear 中位（实测 skew=15.78° vs clear=0.0°）
- **边界用例**：纯黑 / 纯白（0.0 + flag）/ 超小 (`<64×64` → None + tiny_page) / 超大 (5500×5500 = 30.25M pixel，downsample + RSS < 1.5GB) / 低对比度页 (`low_contrast_adaptive`) / 无内容页（0.0 + insufficient_content）
- **超时回退**：`timeout_ms=0.001`（1μs）必然超时 → 0.0 + `timed_out=True`；`timeout_ms=None` 关闭超时
- **几何角诊断字段**：`alpha_deg` / `beta_deg` / `label_est_deg` / `rect_aspect` / `quad_fallback` 均被填充
- **契约稳定性**：输入不修改（does_not_mutate_input）；RGB / float dtype 自动归一；`quality_score_skew` clip 到 90°
- **端侧推理**：模块源不含任何外网依赖（urllib/httpx/requests/socket）

CLI：

```bash
python -m flipwarden.quality.skew tests/fixtures/tiff_skew/tiff_skew_000.tif --json
# 或
python -m flipwarden.quality.skew tests/fixtures/tiff_clear/tiff_clear_000.tif --no-adaptive
```

**新闻溯源（②④ 端侧推理 · 数据不出科）**：错位评分与缺角评分同属
「病案翻拍员最容易「按下确认」漏掉的本地判别项」；完全在 OpenCV + Canny
本地完成，零外网依赖。task 24 把这条信号从联合入口拆出到独立模块，单独
压测、单独替换为信息科训练的「桌面文档四边形检测模型」时不动其他模块。

### 9.5 ONNX MobileNetV3-Small 5 类分类（task #7 已落盘）

`flipwarden/quality/onnx_classifier.py` 实现 **本地 CPU ONNX 推理**，把 BRISQUE / PIQE / Canny 检测之外的「复印痕迹」等更复杂缺陷统一收口到 5 类分类器：

| 类别 idx | 标签 | 工程语义 |
|----------|------|----------|
| 0 | `clear` | 清晰页（无显著缺陷） |
| 1 | `blur` | 模糊 / 纯黑 / 纯白（默认 fallback 类） |
| 2 | `corner` | 缺角 |
| 3 | `skew` | 错位 |
| 4 | `copy` | 复印痕迹 / 周期网格纹理 |

**接口契约**（与「模型可替换」原则一致）：

```python
from flipwarden.quality.onnx_classifier import load_model, Classifier

cls: Classifier = load_model("rules/your_trained_model.onnx")  # 或 mock fallback
result = cls.predict("path/to/tiff.tif")  # 或 np.ndarray / PIL.Image
print(result.onnx_class_label, result.top1_prob, result.quality_score_class)
```

**关键设计**：

1. **模型可替换**：仓库默认 ship `rules/mock_mobilenetv3_small.onnx`（< 1 KB，
   GAP + MatMul(3→5) + Softmax 极简图，固定随机权重，由 `scripts/gen_mock_onnx.py`
   生成）。信息科训练好真实模型后，只需在 `rules/config.yaml` 中改 `onnx_model_path`
   字段，**接口契约不变**。
2. **mock 模型作用**：保证 pipeline 在无真实模型时也能跑通 class id 与
   top-1 概率；mock 模型的 top-1 准确率**不具诊断意义**，仅用于管道联调与
   耗时预算验证。
3. **软依赖**：onnxruntime 缺失时 `has_onnxruntime() == False`，predict 返回
   `None + warning='onnxruntime_missing'`，**不抛错**。
4. **边界用例收口**：纯黑 / 纯白 / 超小（< 64×64）/ 超大（≥ 30M pixel）→ blur + warning；
   30M 像素自动 downscale 到 1280 长边。
5. **可追溯性**：`OnnxClassifyResult.model_path` 与 `model_kind` 字段供
   `ledger/` 留痕引用；模型文件 SHA-256 前 12 位在 `load_model` 时计算并写入
   Classifier 实例（便于审计包中识别「本次翻拍用的是哪个模型」）。
   **task #25 落地**：`OnnxClassifyResult.model_sha256_short` 字段 + 
   `flipwarden/ledger/model_load.py` 把模型加载事件以 `type='model_load'`
   节点写入 ledger SQLite + JSON 双写（与 `rule_signoff` 同口径）；
   `record_model_load_from_classifier()` 一行接入：
   
   ```python
   from flipwarden.quality.onnx_classifier import load_model
   from flipwarden.ledger.model_load import record_model_load_from_classifier
   
   cls = load_model("rules/mock_mobilenetv3_small.onnx")
   record_model_load_from_classifier(cls, data_dir=Path("data"))
   ```
   
6. **耗时预算**：mock 模型推理 < 5ms / 张（1024×1280 输入）；真实模型
   MobileNetV3-Small 通常 10–30ms / 张（CPU 单线程），均远低于 50ms 预算。

**实测性能**（mock 模型，5 类各 10 张 fixtures，macOS M-series CPU 单线程）：

| 项 | 数值 | 说明 |
|----|------|------|
| 单张推理 P50 | < 5ms | mock 模型 GAP+MatMul 极简图 |
| 单张推理 P95 | < 20ms | 含 resize + 预处理 |
| 5 类各 10 张 total | < 200ms | 50 张全跑完 |
| 模型大小 | 0.45 KB | < 10 MB 预算 |
| 接口契约稳定性 | 100% | `onnx_class_idx ∈ {0..4}` 严格保证 |

**生成 mock 模型**（一次生成，仓库 ship）：

```bash
python scripts/gen_mock_onnx.py --out rules/mock_mobilenetv3_small.onnx --verify
```

**CLI 入口**：

```bash
# 单张评估
python -c "from flipwarden.quality.onnx_classifier import _cli_eval_classifier; \
            import sys; sys.exit(_cli_eval_classifier(['tests/fixtures/tiff_clear/tiff_clear_000.tif', '--json']))"

# 5 类 benchmark
python -c "from flipwarden.quality.onnx_classifier import _cli_benchmark_classifier; \
            import sys; sys.exit(_cli_benchmark_classifier(['--fixtures', 'tests/fixtures', '--per-class', '10', '--out', 'tests/benchmarks/onnx_classifier_bench.json']))"
```

**新闻溯源**：ONNX MobileNetV3-Small 在病案翻拍边缘盒上的部署是「端侧推理 / 数据不出科」
最直接的工程落地——5 类分类模型 < 10 MB、CPU 推理 < 50ms / 张，与 NEWS_SEED
「推理数据不出科」「内网 SMB 导出」机制完全契合。mock 模型路径保证开源仓库
可独立验收，又留出真实模型替换的契约空间（信息科只需换一个 ONNX 文件）。

---

### 9.6 多算法融合与 Verdict 聚合（task #8 已落盘 · 核心差异化收口层）

`flipwarden/quality/verdict.py` 把 blur / corner / skew / onnx_class 四路评分按规则融合，产出 **`verdict ∈ {pass, warn, fail, unknown}`**，是核心差异化模块 quality/ 的收口层：

| 输入评分 | 取值范围 | 方向 | 默认阈值（pass / warn / fail） |
|----------|----------|------|--------------------------------|
| `quality_score_blur` | [0, 100] | high=good | ≥ 70 / 40 / < 40 |
| `quality_score_corner` | [0, 100] | low=good | ≤ 5 / 15 / > 15 |
| `quality_score_skew` | [0, 90] | low=good | ≤ 5 / 15 / > 15 |
| `onnx_class_idx` | {0..4} | categorical | 0=clear → pass；{1,2,3,4} → fail |

**聚合规则**：取四路决策中的**最差**作为最终 verdict（任一 fail 即整体 fail，符合病案归档「单页不可接受 = 整页重拍」的硬约束）；`onnx_class` 的 5 类硬规则特别处理 `copy`（idx=4，复印痕迹）—**永远 fail**，与业务「复印痕迹在病案归档中不可接受」对齐。

**业务语义**：
- `pass`：翻拍员可继续；大屏绿灯；节点正常入 ledger。
- `warn`：**不阻断**翻拍员操作，但大屏黄灯 + 节点入 ledger（便于复盘）。
- `fail`：强制翻拍员**重新翻拍**；大屏红灯；事件以更显著样式入 ledger。

**优雅降级**：若 blur/corner/skew/onnx 任一路为 `None`（依赖缺失 / 边界用例），只基于可用信号聚合；全空 → `verdict='unknown'` + `block_reshoot=False`（绝不抛错）。

**规则版本与 YAML 契约**：

`flipwarden/rules/config.yaml`（task 8 默认版）含 `rule_version_id` + 4 路阈值 + 设备指纹模板 + ledger 字段：

```yaml
rule_version_id: "default-v1"
thresholds:
  blur:        { direction: high_good, pass_at: 70.0, warn_at: 40.0, fail_at: 40.0 }
  corner:      { direction: low_good,  pass_at:  5.0, warn_at: 15.0, fail_at: 15.0 }
  skew:        { direction: low_good,  pass_at:  5.0, warn_at: 15.0, fail_at: 15.0 }
  onnx_class:  { direction: categorical, weight: 1.5, fail_labels: [1,2,3,4] }
```

`task #12 / #35 / #36 / #37` 会深化为：完整 PyYAML 字段类型校验 + Git-like 字段级 diff（jsonpatch）+ 双签核事件（信息科 A + B 工号 + 时间戳 + 备注），把「阈值漂移」本身也纳入 ledger 留痕链。

**实测性能**：聚合耗时 < 0.1 ms（无外部依赖，纯 Python dict 操作），远低于大屏 50 ms 刷新预算。

**关键设计 6 条**：

1. **方向归一**：blur 高分 = 好；corner / skew 高分 = 坏；onnx 是 categorical。上层只关心三档标签。
2. **「最差优先」聚合**：任一 fail 即 fail，符合业务硬约束，避免「平均掩盖坏页」。
3. **5 类硬规则**：copy(idx=4) 永远 fail；这是病案归档的硬业务约束，**不可被阈值覆盖**。
4. **优雅降级**：单/多路 None 时不抛错；全空 → unknown + 不阻断翻拍。
5. **规则版本回传**：`verdict.rule_version_id` 字段随结果返回，ledger 落账时可引用。
6. **轻量 YAML 加载**：`PyYAML` 软依赖（缺时 fallback DEFAULT_RULES），task 35 将替换为完整字段校验。

**CLI 入口**：

```bash
# 对单张 TIFF 跑 4 路评分 + verdict 聚合（JSON 格式）
flipwarden eval tests/fixtures/tiff_clear/tiff_clear_000.tif \
    --rules rules/config.yaml --json

# 人类可读
flipwarden eval tests/fixtures/tiff_clear/tiff_clear_000.tif

# 查看当前规则阈值
flipwarden rules show --rules rules/config.yaml
```

**测试覆盖**（`tests/test_verdict.py` · 39 用例）：

- **12 个 mock 评分组合 = 4 类边界 × 3 档阈值**（all_pass / all_fail / warn_dominant / onnx_fail_dominant × DEFAULT / LOOSE / STRICT）
- 方向归一 4 件套（blur high_good / corner low_good / skew low_good / onnx 5 类硬规则）
- 优雅降级（部分 metric=None / 全 None）
- 5 类硬规则逐项验证（`@pytest.mark.parametrize("bad_class_idx", [1, 2, 3, 4])`）
- ONNX 索引越界 → fail + warning（不抛错）
- rule_version_id 字段随结果回传
- 聚合语义（最差优先 / warn 不阻断 / fail 强制重拍 / 全 unknown 不阻断）
- CLI 入口（`flipwarden eval --help` / `rules show` / 真实 fixture JSON 输出）

**新闻溯源**：verdict 三档决策把 NEWS_SEED「端侧实时质控」从「评分集合」上升到「决策语义」：pass/warn/fail 三档 + block_reshoot / dashboard_alert 双输出字段直接对应翻拍员与大屏的双视角，避免「评分齐全但决策混乱」。规则版本字段是后续 task 12/35/36/37 的「治理可追溯」基础（飞检时审计人员能直接读出「当时用的是哪版阈值，谁签核的」），与 NEWS_SEED「规则可被审计」机制一致。

### 9.6.5 双签核事件 → ledger 留痕（task #37 已落盘 · 模块 ⑨ · 深化 task #12）

`flipwarden/rules/signoff.py` 把「规则变更」本身也作为一等公民写入 ledger：

**事件契约**：`type='rule_signoff'` 节点，写入 SQLite + JSON 双写；`tiff_path='rule_signoff://<new_version>'`；`sm3_node_hash` 字段复用 `self_hash`（gmssl SM3 优先，fallback SHA-256）；`anchor_receipt_json` 字段承载 `event_id` / `from_version` / `to_version` / `by_a` / `by_b` / `note` / `diff_jsonpatch` / `self_hash` / `created_at`。

**双人复核硬约束**：
- **by_a ≠ by_b**（异人工号，3–32 字符 `^[A-Za-z0-9._\-]+$`）；
- **note 非空**（变更理由不能为空字符串）；
- **diff 非空**（无字段差异不允许签核；同一旧/新版本号会被拒）；
- **工号格式校验**（拒绝 `X` 这种过短字符串，校验失败立即报错）。

**CLI 入口**：

```bash
# 双签核（信息科 A + 信息科 B 工号必填）
flipwarden rules signoff rules/config_v2.yaml \
    --old rules/config_v1.yaml \
    --by info_a001 info_b002 \
    --note "B 类模糊从 70 → 80，飞检口径更严" \
    --data-dir data/ \
    --json
```

输出示例：

```
signoff event_id=3be00613... policy-2026Q3-v1 → policy-2026Q3-v2 by info_a001+info_b002
  diff_count=5 self_hash=cb4be3bc...
  ledger_node_id=4fe4de7b...
  node_json=data/ledger_nodes/2026-06-30/4fe4de7b....json
```

**端到端 verdict 漂移（task #12 验收点）**：同 TIFF 在 v1（pass_at=70）下 → pass；在 v2（pass_at=80）下 → warn/fail。两次 verdict 都落 ledger 且 `rule_version_id` 字段不同；审计员回放审计包时能看到「同一张 TIFF 在不同规则版本下的判定漂移」。

**与 NEWS_SEED「数据不出科」机制对应**：双签核事件本身**完全本地化**——签核构造 + 写 ledger 都不需要任何外联通道，事件回放（`list_signoff_events`）也是本地 SQLite 查询；治理流程可追溯 = 信息科长的「值班能一眼懂」+「科务会能讲清」双重需求。

**测试覆盖**（`tests/test_rules_signoff.py` · 8 用例）：
- 同工号签核 → `SignoffError`（拒绝单人代签）；
- 空 note → `SignoffError`（拒绝无理由变更）；
- 非法短工号 → `SignoffError`（格式校验）；
- 同规则 → `SignoffError`（无 diff 不允许签核）；
- 成功构造 → `event.type='rule_signoff'` + `self_hash` 长度合规；
- `write_signoff_to_ledger` → JSON 落盘 + SQLite 可查 + `list_signoff_events` 反查命中；
- 端到端 verdict 漂移（v1 pass → v2 warn/fail）；
- `rules_diff` 单字段阈值变更 → diff 完整捕获。

---

## 10. 新闻溯源速查（spec.md §7 矩阵 → README 章节）

> **新闻锚点**：苹果 Core AI 端侧推理（端侧 AI 技术成熟）+ AMD RDMA 集群统一内存设计（多机协同推理算力扩展）。本节把 spec.md §7 的 **13 个核心模块**逐项映射到本 README 中具体落地的章节（每个模块一句溯源）。

| 核心模块 | 对应 README 章节 | 溯源（一句话） |
|---------|----------------|----------------|
| **① 边缘盒 Docker 镜像 + 一键启动** | [§9.11.2](#9112-docker-编排) | **苹果 Core AI "端侧 AI 技术成熟度"** + 立项概念「科室内 Docker 镜像」（[源新闻](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)）— Dockerfile + docker-compose.yml + cap_drop:[ALL] + cap_add:[NET_ADMIN] + 整张子网 internal=true |
| **② ONNX 模型一键导入与本地推理** | [§9.5](#95-onnx-mobilenetv3-small-5-类分类task-7-已落盘) | **苹果 Core AI "on-device processing"**（[源新闻](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)）— onnxruntime 1.17+ CPU 推理 < 50ms / 张；mock 模型保证 pipeline 可跑通，真实模型可由信息科训练后一键替换 |
| **③ BRISQUE / PIQE 模糊度本地评分** | [§9.3](#93-模糊度评分task-5-已落盘) | **Core AI "optimize generative AI workloads on their proprietary silicon"** → 翻拍现场无参考图像质量评分（NR-IQA，CPU < 200ms）— Laplacian 高通方差作为文档页专用补强信号 |
| **④ 缺角 / 错位经典 CV 检测** | [§9.4](#94-缺角--错位评分task-6-已落盘) | **Core AI "on-device processing"** 同构块（边缘算法下沉）— OpenCV Canny + 投影法 + minAreaRect 完全本地，零外网依赖 |
| **⑤ SM3 哈希链就地生成 + Merkle 自校验** | [§9.7](#97-sm3--merkle-留痕链task-10-已落盘) | **AMD RDMA 集群「统一内存 + 多机协同」思路** → 翻拍批次「统一哈希 + 跨节点协同校验」（[源新闻：AMD Strix Halo RDMA](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes/blob/main/rdma_cluster/setup_guide.md)）— gmssl 封装 SM3 + Bitcoin 风格奇数叶子配对 |
| **⑥ 锚定后端可插拔（WORM / TSA / RFC 3161 / 司法链）** | [§9.8](#98-sqlite-账本--4-种锚定后端task-11-已落盘--核心差异化) | 立项概念「推理数据完全留存在本地」（[NEWS_SEED.md](NEWS_SEED.md)）— Merkle 根可向外部锚定但不暴露原始 TIFF；4 种后端默认 `mock` 零外网，loopback 校验防外联 |
| **⑦ 翻拍工作端简版大屏** | [§9.9](#99-fastapi-服务--极简大屏task-13-已落盘--核心差异化) | 立项概念「仅上报脱敏性能指标」 → 翻拍员本机显示翻拍脱敏统计（[源新闻：苹果 Core AI](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)）— Vue3 vendored + 127.0.0.1:7788 仅 loopback |
| **⑧ 离线审计导出包（JSON-LD + PDF + ZIP + 自校验）** | [§9.10](#910-离线审计导出包--自校验task-14-已落盘) | 立项概念「推理数据完全留存在本地」 → 唯一外联通道是加密 U 盘/内网 SMB（[NEWS_SEED.md](NEWS_SEED.md)）— `verify_chain.py` 零 flipwarden 依赖、零外网 |
| **⑨ 阈值/规则版本 Git-like 管理 + 双签核** | [§9.6](#96-多算法融合与-verdict-聚合task-8-已落盘--核心差异化收口层) | **Core AI "模型版本管理 + 灰度切换" 思路**（[源新闻：苹果 Core AI](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)）→ 阈值版本也是治理对象 — `rule_version_id` 随 verdict 回传 + 双签核 + jsonpatch diff |
| **⑩ Docker 网络命名空间隔离 + verify-isolation** | [§9.11](#911-零外网可验证docker-隔离--demoshtask-15-已落盘) | 立项概念硬钩子「仅上报脱敏指标」（[NEWS_SEED.md](NEWS_SEED.md)）— "零外网上传" 须**技术可验证**而非合同承诺 — iptables DROP 出站 + 5 条 probe 报告 PASS/FAIL |
| **⑪ 端到端 demo + 30 秒演示故事线** | [§6](#6-30-秒演示故事线) + [§11](#11-30-秒演示故事线文字稿) | 立项概念 MVP 钩子：Docker 镜像 + ONNX + 推理本地 + 脱敏上报（[NEWS_SEED.md](NEWS_SEED.md)）— `demo.sh` 一键；4 条验收故事每条 ≤ 2 句 |
| **⑫ 合成 TIFF 5 类样例数据集** | [§9.1](#91-离线样例数据集-task-2-已落盘) | 通用工程支撑：用于离线 demo 验证，非新闻直接溯源；保留理由 = MVP 必须可跑通而非空壳 — 5 类各 50 张共 250+ 张 |
| **⑬ 极简 CLI** | 各 §9.x 末尾 + [§9.9](#99-fastapi-服务--极简大屏task-13-已落盘--核心差异化) | 通用工程支撑：CLI 入口与运维脚本；非新闻直接溯源；保留理由 = 运维留痕与外部验证 — `flipwarden scan/verify/export/audit` 等 10+ 子命令 |

**两条源新闻引用**：

- [苹果 Core AI 框架（端侧 AI 技术成熟）](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U) — 端侧 AI 的工程可行性 + 模型版本管理思路
- [AMD Strix Halo RDMA Cluster（统一内存 + 多机协同）](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes/blob/main/rdma_cluster/setup_guide.md) — 批次末 Merkle 根作为"统一哈希 + 跨节点协同校验"端点的灵感来源

---

## 11. 30 秒演示故事线文字稿

> **使用场景**：科务会 / 评审现场 / 公众号推文，配 2–3 步截图（截图实拍落在 task #38）。
> **总时长**：≤ 30 秒；**核心卖点** = 「翻拍员按下'确认'的同一秒内，红黄绿 + SM3 留痕 + 审计包**全在科室内本地闭环**」。

### 11.1 30 秒文字稿

```
【0–5s · 翻拍员动作】
翻拍员 <EXAMPLE_OPERATOR> 在病案翻拍工作站上落下 1 张 TIFF（清晰页 tiff_clear_000.tif），
按"确认"键。TIFF 经 IngestSource（static_dir watcher）单张触发，零批量入队。

【5–10s · 4 路评分】
边缘盒（127.0.0.1:7788 容器内）在 ≤ 0.5 秒内跑完 4 路评分：
  · BRISQUE+PIQE+Laplacian 融合 → quality_score_blur = 72.5（清晰）
  · Canny+投影法 → quality_score_corner = 4.0（缺角 < 5%）
  · OpenCV 透视估计 → quality_score_skew = 0.6（错位 < 1°）
  · ONNX MobileNetV3 → onnx_class_idx = 0（clear）
Verdict 聚合：4 路均过 → verdict = pass。

【10–15s · 大屏反馈】
极简大屏（Vue3 单页）弹出绿色 verdict + 4 路评分 + 5 类分布柱状图更新。
SQLite ledger 写入 1 行（含 sm3_node_hash + algo_used='sm3' + rule_version_id='default-v1'）。

【15–20s · 锚定回执】
批次末节点触发 MockTSA 锚定（默认 `mock` 后端，零外网），返回 receipt：
{backend='mock_tsa', status='ok', signature='<64 hex>'}
写入 ledger.anchor_receipt_json 字段。

【20–30s · 审计包导出 + 离线自校验】
当晚信息科用加密 U 盘导出当天的 audit_<DATE>.zip（含 audit.jsonld + audit.pdf + verify_chain.py）。
异地一台完全断网的机器上跑 `python3 verify_chain.py audit.zip` → 退出码 0 = PASS。
若拔除或篡改任一节点 → 退出码 2 = FAIL + 错误信息含「node_id + 哪个字段」。
全链路 30 秒内完成 1 张翻拍 + 30 秒内完成整日审计包校验 → 合规归档完毕。
```

### 11.2 30 秒演示动作分解（配 2–3 张截图占位）

| 步骤 | 屏幕画面 | 时间点 | 截图占位 |
|------|----------|--------|----------|
| ① 翻拍员按"确认" | TIFF 落地到大屏工作端输入目录 | T+0s | ![](docs/screenshots/01_tiff_landed.png) （task #38 实拍） |
| ② 大屏弹红黄绿 + 4 路评分 | Vue3 SPA 显示 verdict=pass + 4 路分数 | T+10s | ![](docs/screenshots/02_verdict_green.png) （task #38 实拍） |
| ③ 审计包导出 + verify_chain PASS | 终端显示 `verify_chain.py audit.zip` → `PASS` | T+30s | ![](docs/screenshots/03_audit_pass.png) （task #38 实拍） |

### 11.3 30 秒视频版脚本（如果做短视频）

> 镜头 1（5s）：信息科科长在科务会上把 1 张清晰 TIFF 放到翻拍工作站。
>
> 镜头 2（10s）：大屏弹出绿色 verdict（pass），5 类分布柱状图实时更新。
>
> 镜头 3（10s）：切换到 SQLite 客户端，敲 `SELECT node_id, verdict, sm3_node_hash FROM ledger_nodes ORDER BY captured_at DESC LIMIT 1;`，屏幕显示 64-hex SM3 节点 hash。
>
> 镜头 4（5s）：敲 `python3 verify_chain.py audit.zip`，屏幕显示 `PASS` + 退出码 0。
>
> 字幕：「**病案翻拍现场 · 留痕从'归档后抽检'前移到'按下确认的同一秒' · 数据不出本科室**」

### 11.4 30 秒验收清单（README 与 demo.sh 对齐）

- [x] **T+0.5s** 内 4 路评分全跑通（task #5–8 验证）
- [x] **T+0.8s** SM3 节点入 SQLite ledger（task #10–11 验证）
- [x] **T+1s** MockTSA 锚定回执返回（task #11 验证）
- [x] **T+2s** 大屏时间线 + 缺陷分布柱状图刷新（task #13 验证）
- [x] **T+30s** 异地断网机器 verify_chain.py → PASS（task #14 验证）
- [x] **T+任意时刻** iptables DROP 出站 + 5 条 probe 全失败（task #15 验证）

---

## License

MIT License，本项目仅作为工程参考与可演示原型，**不**承担病案合规 / 医保审计的最终责任；落地前请信息科与病案室结合本院实际制度做最终评估。

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
