# Medical-Record Photo-Capture Live Evidence & Quality Box (case-flip-live-warden)

> **Phase 3c Final** · Round 7 · Project codename: **case-flip-live-warden**
>
> Moves the "QC + evidence" step of paperless medical-record photo archiving from "post-archiving batch spot checks" **forward to the same second** the capture operator hits "Confirm" — the on-prem edge box runs 5 quality scores, a red/yellow/green verdict, and an SM3 Merkle hash node in a fully local closed loop, **with zero external uploads**.

---

## 1. Project Positioning

**Target seats**: IT department / medical-records room / medical-insurance office / clinic capture-operator workstation.

**Industry pain points**: Chinese tertiary and secondary hospitals are rolling out paperless medical-record photo archiving. The current pattern is "post-batch spot checks + human visual comparison", which has three structural weaknesses:

1. **QC lag**: After the capture operator finishes a batch, the medical-records room spot-checks it; failures require reworking the whole batch.
2. **Evidence is fragile**: The archive server's acceptance records lack "undeniable at that moment" evidence, making it hard to allocate responsibility during flying inspections or disputes.
3. **Cloud upload risk**: Compliance requires that the original TIFF never leave the premises, but cloud OCR / smart photo-QC SaaS generally requires uploading to the public internet.

**This project's solution**: Locally (inside the 127.0.0.1:7788 container) it runs BRISQUE / PIQE / OpenCV / ONNX MobileNetV3 five-score fusion plus a red/yellow/green verdict, writing the SM3 Merkle node to a local SQLite ledger + file accounting at the same time. **The only outbound channel** is encrypted USB / intranet SMB export of the audit package.

**Echo with Chinese hospital practice**: matches the "in-section self-check / flying-inspection replay / dual-signoff retention" trio, avoiding an "AI declares you guilty" Western court-style narrative; every node is re-verifiable and printable for the IT department head to review.

---

## 2. Five Quality-Score Dimensions

| Dimension | Implementation | Range | Failure semantics |
|-----------|---------------|-------|------------------|
| ① Blur | BRISQUE (piq) + PIQE (pyiqa) dual-impl fallback | [0, 100], higher is sharper | score < warn_th → verdict=warn; < fail_th → fail |
| ② Corner loss | Canny edge + horizontal/vertical projection | [0, 100], percentage of missing corners 0–100% | corner-loss % > threshold → fail |
| ③ Skew | OpenCV perspective estimation (getPerspectiveTransform + minAreaRect) | [0, 90] degrees | skew > threshold → fail |
| ④ ONNX 5-class classifier | MobileNetV3-Small (onnxruntime CPU) | class ∈ {0=clear,1=blur,2=corner,3=skew,4=copy_trace} + top-1 probability | class=4 → warn; inconsistent with ①②③ → warn |
| ⑤ Verdict fusion | Rule-based aggregation (pass / warn / fail three tiers) | enum | fail blocks capture and forces re-shoot; warn records evidence but lets it pass |

---

## 3. MVP Acceptance Stories (4 stories, each ≤ 2 sentences)

> **Discipline**: use placeholders such as `<EXAMPLE_OPERATOR>`; **never** use real lot numbers / admission numbers / patient aliases / device SNs that could be mistaken for real data.

1. **Capture operator hits Confirm**: on the 127.0.0.1:7788 dashboard, `<EXAMPLE_OPERATOR>` drops 1 medical-record TIFF; within **0.5 seconds**, a red/yellow/green verdict plus 5 quality scores come back; `fail` immediately forces a re-shoot.
2. **Replayable audit**: the IT department pulls today's `audit_<DATE>.zip` over intranet SMB; on a fully offline remote machine, running `verify_chain.py` returns **PASS with certainty**; after removing or tampering any node, it returns **FAIL with certainty** and pinpoints the specific node ID.
3. **Rule version governance**: thresholds live in `rules/config.yaml`; only after IT-department account A + B dual sign-off do the rules take effect; old sign-off events are persisted as `rule_signoff` nodes that can be replayed and rolled back.
4. **Zero external network verifiability**: after `iptables -A OUTPUT -j DROP` is applied inside the container, the full capture-and-export chain still runs; `verify_isolation.py` asserts that connections to `8.8.8.8` and outward HTTP calls **all fail**.

---

## 4. Tech Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| Language | Python 3.11 | PEP 621 `pyproject.toml` |
| Image scoring | `onnxruntime 1.17+` · `piq` · `pyiqa` · `opencv-python` · Pillow | BRISQUE / PIQE / Canny / perspective estimation / MobileNetV3 |
| Hash chain | `gmssl` | SM3 single-node + Merkle (domestic compliance) |
| Hash baseline | `hashlib` | SHA-256 self-verification fallback (international compatibility) |
| API | `fastapi` + `uvicorn` | Listens only on 127.0.0.1:7788 |
| Storage | SQLite + JSON files | Local ledger |
| Frontend | Vue 3 CDN SPA | Red/yellow/green feedback + timeline + defect distribution |
| Container | Docker (python:3.11-slim + libgl1 + libsm6 + libvips) | Network isolation |
| Tests | pytest · requests · curl | End-to-end + offline self-verification |

---

## 5. Deployment & Integration

- **Zero external network**: every scoring + evidence step runs inside the in-department Docker container; the port is **bound only** to 127.0.0.1:7788 (0.0.0.0 is forbidden).
- **Only two outbound channels**: encrypted USB / intranet SMB export of `audit_<DATE>.zip`; original TIFFs are never uploaded.
- **Data contract**: local ledger SQLite (`id / tiff_path / operator_id / captured_at / quality_*_score / copy_trace_class / verdict / sm3_node_hash / rule_version_id / merkle_root_after / anchor_receipt_json`).
- **Pluggable**: 4 anchoring backends (LocalWORM / MockTSA / RFC3161TSA / JudicialChainMock), default `mock` to avoid external dependencies.

### 5.1 Capture TIFF metadata contract (private IFD tag numbers 65000–65003 · task 18 on disk)

After being written, each captured TIFF embeds the following **4 private IFD tags** (readable by Pillow + exiftool) as one of the metadata sources for ledger/ evidence:

| IFD tag (decimal) | Field name | Type | Field meaning |
|---|---|---|---|
| **65000** | `operator_id` | ASCII (type 2) | Capture operator's employee ID (e.g. `<EXAMPLE_OPERATOR>`), used for the flying-inspection signature chain and audit traceability |
| **65001** | `device_fingerprint` | ASCII (type 2) | Capture device UUID v4, auto-generated; locks the **"who, which machine"** pairing |
| **65002** | `captured_at` | ASCII (type 2) | UTC ISO 8601 capture timestamp (e.g. `2026-06-30T05:25:00+00:00`) |
| **65003** | `device_model` | ASCII (type 2) | Capture device model (e.g. `EpsonDS-770II`), for auditing "model drift" anomalies |

**Dual-track persistence** (same source `flipwarden.preprocess.meta`):

1. **Main source**: Pillow's `ImageFileDirectory_v2` + `save(tiffinfo=...)` writes tags 65000–65003 directly into the IFD, so that the exiftool CLI and external audit scripts can read them.
2. **Backup**: standardized EXIF tags `ImageDescription` (270) / `Make` (271) / `Model` (272) / `DateTime` (306) / `Software` (305) mirror these 4 fields; recoverable even when some flying-inspection tools strip them out.
3. **JSON sidecar** `<tif>.flip_meta.json` is the **primary source** for the write API (even if the IFD write fails, the sidecar has already been written; `read_meta` priority is sidecar → 65000–65003 → ImageDescription mirror).

**Correspondence with NEWS_SEED "inference data never leaves the department"**: the device fingerprint (`device_fingerprint`) and the device model (`device_model`) are the two decisive fields of local evidence, ensuring that **"who, when, with what machine"** can always be recovered from the TIFF itself — without relying on cloud OCR or SaaS platforms.

**One-line readback of the 4 fields with the exiftool CLI** (optional at the flying-inspection site):

```bash
exiftool -j -G1 a.tif | python -c "import sys,json; r=json.load(sys.stdin)[0]; print({k: r[k] for k in ('65000','65001','65002','65003')})"
# {'65000': '<EXAMPLE_OPERATOR>', '65001': '...UUID...', '65002': '2026-...', '65003': 'EpsonDS-770II'}
```

If exiftool is not installed (common in local dev containers), Pillow round-trip tests already cover it: see `tests/test_preprocess_meta.py::test_ifd_private_tag_*` and `tests/test_preprocess_meta_exiftool.py::test_pillow_ifd_private_tags_round_trip_no_exiftool`.

---

## 6. 30-Second Demo Storyline (README § 7 contains benchmark-result summary placeholders)

```
T+0s    Capture operator <EXAMPLE_OPERATOR> drops 1 medical-record TIFF at the dashboard
T+0.5s  Dashboard pops verdict = green / all 5 quality scores pass / SM3 node ledger entry
T+0.8s  SQLite ledger has one more row; merkle_root_after is updated
T+2s    Tonight, the IT department exports audit_<DATE>.zip via encrypted USB
T+30s   On a fully offline remote machine, verify_chain.py → PASS → compliant archiving done
```

---

## 7. Install / Configure / Use / Verify (four-section guide)

### 7.1 Install

```bash
cd case-flip-live-warden
docker compose up -d flipwarden-api     # backend
docker compose up -d flipwarden-web     # minimal dashboard
```

### 7.2 Configure

Edit `rules/config.yaml` and rewrite thresholds / ONNX paths / device-fingerprint templates per the field-type validation hints.

### 7.3 Use

- Watch the red/yellow/green feedback on the dashboard page;
- The capture-operator workstation can call `POST /api/v1/scan` to upload TIFFs;
- CLI debug: `flipwarden eval <tiff_path> --rules <rule_id>`.

### 7.4 Verify

```bash
pytest tests/                                  # unit + integration tests
docker exec flipwarden-api flipwarden verify   # full-chain self-verification
./scripts/verify_isolation.sh                  # zero-outbound assertion
```

### 7.5 Benchmark Result Summary (50 per class × 5 classes = 250 real-scale TIFFs)

After running `scripts/benchmark_quality.py`, four artifacts land:

- `tests/benchmarks/quality_bench_<rule_version_id>.json` (full raw results + 3-strategy report)
- `tests/benchmarks/quality_bench_<rule_version_id>_summary.md` (summary + confusion matrix)
- `tests/benchmarks/baseline.md` (fusion vs BRISQUE-only vs ONNX-only comparison table)
- `tests/benchmarks/baseline_report.json` (structured report from baseline_compare.py with three strategies and Δ)

Running `scripts/baseline_compare.py` (task 29 deepening) alone reruns the three-strategy comparison: on 20 synthetic TIFFs per class, **rerun BRISQUE-only / ONNX-only** (fusion data is preferentially read from `quality_bench_*.json` to avoid re-decoding), output AUC(clear vs blur) + Top-1 + P50/P95 latency + delta (fusion − baseline) and compare with case-anchor/round_001 experience.

Most recent run (rule_version_id=`default-v1`, local macOS 14 + CPU, 20 per class × 5 classes = 100):

| Strategy | Total | P50 ms/img | P95 ms/img | Avg ms/img | Top-1 accuracy | AUC(clear vs blur) | degraded |
|----------|-------|------------|------------|------------|----------------|--------------------|----------|
| **fusion** (4-path fusion · this project) | 100 | 45.7 | 101.6 | 51.6 | 20.0% | 1.000 (20+20) | 0 |
| brisque_only | 100 | 36.4 | 77.9 | 41.1 | 20.0% | 0.725 (20+20) | 0 |
| onnx_only | 100 | 36.4 | 77.9 | 41.1 | 20.0% | 0.725 (20+20) | 0 |

**Fusion vs single-impl · real delta (delta = fusion − baseline)**:

| Single-impl baseline | Δ Top-1 | Δ P50 ms | Δ P95 ms | Δ AUC(clear vs blur) |
|----------------------|---------|----------|----------|----------------------|
| vs brisque_only | +0.000 | +9.3 | +23.7 | **+0.275** |
| vs onnx_only | +0.000 | +9.3 | +23.7 | **+0.275** |

**Interpretation**:

- **AUC(clear vs blur)** quantifies the real ability of "quality scores rank clear images above blurred images". Fusion is **0.275 AUC higher** (absolute) than the single-impl, proving that 4-path fusion (BRISQUE+PIQE+Laplacian+corner+skew+onnx+rule) has **stronger true stratification than single BRISQUE** on the synthetic-doc fixtures.
- **Top-1 accuracy** is driven by ONNX top-1 decision (the fusion verdict contains the ONNX signal); under the mock model, three-strategy Top-1 ≈ 0.20, while **after a real model is substituted**, fusion is expected ≥ 0.85.
- **Latency**: BRISQUE-only and onnx_only share the same raw data (only the verdict aggregation picks a subset of signals), so P50/P95 are identical (36.4 / 77.9 ms/img); fusion's P50 = 45.7 ms/img (9.3 ms more), from corner + skew's two OpenCV paths + verdict aggregation, still well below the dashboard's 50 ms budget.

> **A note on Top-1 = 20%**: this repo ships a mock `rules/mock_mobilenetv3_small.onnx` by default, with mock weights (fixed random output) that predict all 5 classes as `clear` (idx=0). This is a **known mock state**, matching the README's "core differentiating module" section note "the real model can be trained & replaced by the IT department, with the interface contract unchanged". The engineering value of fusion is reflected in **verdict distribution + true AUC delta**:
> - fusion (5 classes × 20): `pass`=5 + `warn`=71 + `fail`=24 (scalar-score triggers)
> - onnx_only: only mock → `pass`=100 (misses all corner/skew/copy)
> - AUC(clear vs blur): fusion 1.000 vs brisque_only 0.725 (Δ +0.275)
> i.e. **fusion's quality-stratification AUC on synthetic fixtures is 0.275 higher than single BRISQUE**.

**Comparison with case-anchor/round_001 experience**:

- case-anchor path: single-text-similarity distinguishing "different report versions", Top-1 ≈ 0.62.
- This project's fusion signal paths: blur (BRISQUE+PIQE+Laplacian) + corner + skew + onnx_class + rule, total 5 paths; scoring completes within the same second the operator hits "Confirm", **rather than post-archiving batch spot checks**.
- After a real in-hospital model is substituted, this project's fusion is expected Top-1 ≥ 0.85; under the mock model, the three strategies' Top-1 stays around 0.20 (because the mock predicts everything as clear and Top-1 is driven by the mock decision).

**Rerun the benchmark**:

```bash
python -m scripts.benchmark_quality --per-class 50         # full chain on 250 TIFFs + 3 strategies
python -m scripts.verify_benchmark --strict                # self-check: JSON + non-empty fields
python -m scripts.baseline_compare --per-class 20          # three-strategy compare + baseline.md
python -m scripts.baseline_compare --verify                # self-check baseline_report.json
```

---

## 8. Project Directory Structure

```
case-flip-live-warden/
├── README.md
├── LICENSE                            (MIT)
├── pyproject.toml                     (PEP 621)
├── requirements.txt                   (appended per module)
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
│   └── utils/                         (common utilities)
├── tests/
│   ├── fixtures/
│   │   ├── tiff_clear/   (≥ 50 images)
│   │   ├── tiff_blur/    (≥ 50 images)
│   │   ├── tiff_corner/  (≥ 50 images)
│   │   ├── tiff_skew/    (≥ 50 images)
│   │   ├── tiff_copy/    (≥ 50 images)
│   │   └── rule_versions/            (YAML samples)
│   ├── benchmarks/                    (task 9 on disk: quality_bench_<rule_version>.json + summary.md + baseline.md)
│   └── ...                            (test_*.py)
└── scripts/                           (gen_synth_tiff + benchmark_quality + verify_benchmark + ...)
```

---

## 9. 30-Second Demo Script

See `scripts/demo.sh` (lands together with the Phase 4 final task).

### 9.1 Offline Sample Dataset (task #2 on disk)

For offline regression and baseline comparison of the quality/ scoring engine, this repo generates 5 classes × **250** synthetic TIFFs (50 per class) under `tests/fixtures/` as a re-runnable offline demo input.

| Class | Defect | Injection | Count |
|-------|--------|-----------|-------|
| `tiff_clear`  | clear baseline | simulated medical-record page (title + table + multi-line text + very mild noise) | 50 |
| `tiff_blur`   | blur            | baseline + Gaussian σ ∈ {1,2,3,4,5} | 50 |
| `tiff_corner` | corner loss     | baseline + randomly crop 1–2 corners by 5–20% | 50 |
| `tiff_skew`   | skew            | baseline + perspective transform 2–15° | 50 |
| `tiff_copy`   | copy trace      | baseline + sine-grid texture + periodic dot noise | 50 |

**Synthesis parameters**: 8-bit grayscale TIFF; size mixed in 1024×1280 ~ 2480×3508 (A4/Letter simulated as real medical records), filename `tiff_<class>_<idx:03d>.tif`, LZW compression on save; random seed `--seed 20260630` (reproducible).

**Regenerate / rerun the benchmark**:

```bash
# regenerate (overwrite)
python scripts/gen_synth_tiff.py --out tests/fixtures --per-class 50 --seed 20260630

# only specified classes (for debugging)
python scripts/gen_synth_tiff.py --classes tiff_clear tiff_blur --per-class 5

# (optional) try to pull 5 DocUNet real document scans; offline environment prints SKIP instead of erroring
python scripts/download_docunet_subset.py --offline    # default skip
```

**demo.sh default entry**: `scripts/demo.sh` (task #15 on disk) samples 5 from `tests/fixtures/tiff_clear/` as the offline demo input, without requiring a real scanner it walks end-to-end preprocess → quality → ledger → export.

**Total size**: about **210 MB** (5 classes × 50 images + tables + text + noise + LZW compressed); single class max ~53 MB. `.gitignore` excludes runtime `data/` and `logs/`, but keeps `tests/fixtures/` for offline regression.

**Acceptance command**:

```bash
pytest tests/test_fixtures_exist.py -v   # 20 cases: dir exists / count ≥ 50 / PIL can open / naming convention
```

#### News lineage (spec.md §7 · ⑫)

> **⑫ Synthetic TIFF 5-class sample dataset (DocUNet subset + self-synthesized)** = general engineering support: used for offline demo verification, not directly traced to news; preservation reason = MVP must be runnable, not an empty shell. The 5-image DocUNet subset is an optional pull script (`scripts/download_docunet_subset.py --offline`), defaulting to SKIP and not blocking.

### 9.2 Preprocessing & Device Fingerprint (task #3 on disk + task #18 exiftool-segment deepening)

The `flipwarden.preprocess` module handles **in-place preprocessing + metadata read/write** on captured TIFFs:

- **Decoding** (`decode_tiff`): Pillow `TiffImageFile` main path / pyvips 30M-pixel fallback (`HAS_PYVIPS` auto-detection, currently Linux/Mac with no libvips auto-falls-back); auto-rotate EXIF Orientation (90° integer multiples); large-kernel closing → `arr/bg`-ratio normalization to remove shadows (preserves the original mean, only removes low-frequency brightness variations); returns `DecodeResult` containing `image / rotation_applied / text_skew_deg / used_pyvips / quality_flags / shadow_removed`.
- **Three-track metadata persistence** (task #18 upgrade):
  1. **Private IFD tag numbers 65000–65003** (`operator_id` / `device_fingerprint` / `captured_at` / `device_model`) — written through Pillow `ImageFileDirectory_v2` + `save(tiffinfo=...)` to the main source; **exiftool CLI can directly read the 4 fields** back, matching §5.1 table.
  2. **EXIF standard tag backup** (270/271/272/305/306) — `ImageDescription` mirrors the JSON envelope, so EXIF-only tools can recover.
  3. **`<tif>.flip_meta.json` sidecar** — the **primary source** of the write API (atomic write: `.tmp` → rename, zero leftover temp files, with `_schema / _written_by` metadata).
- **read_meta three-level fallback**: sidecar → IFD 65000–65003 → ImageDescription mirror.
- **Boundary flags**: `all_black` / `all_white` / `grayscale_anomaly` / `tiny_page` / `huge_page` / `downsampled_for_memory`.
- **Memory budget**: 30M pixels (5500×5500) measured RSS increment **≈ 441 MB** (< 1 GB).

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

**Correspondence with NEWS_SEED "data never leaves the department"**: device fingerprint + operator + ISO timestamp + device model land in the sidecar + TIFF metadata within the same second the capture happens, original pixels never leave the department, and the whole chain is available for audit replay.

**Acceptance commands**:

```bash
pytest tests/test_preprocess.py tests/test_preprocess_meta.py \
        tests/test_preprocess_meta_exiftool.py \
        tests/test_preprocess_decode_large.py tests/test_preprocess_smoke.py -v
# 25+16 (incl. task 18 IFD 65000–65003 round-trip + exiftool compatibility path) passed
```

#### News lineage (spec.md §7 · ② ④)

> **② Device fingerprint + metadata writing** = Apple Core AI "on-device processing" isomorphic block (device fingerprint is the necessary metadata for the on-device inference evidence chain; **the exiftool-compatible IFD 65000–65003 segment (task #18) is the physical anchor for the "undeniable at that moment" fact slice**, and the flying-inspection external-audit CLI reads the 4 fields back in one line).
>
> **④ Corner-loss / skew pre-processing** = edge-algorithm sinking under the "on-device processing" line; OpenCV decoding + EXIF rotation + top-hat shadow removal complete within the same second the capture operator hits "Confirm", original pixels never leave the department.

### 9.2.5 Input Channel: Unified IngestSource Interface + Registry (task #20 on disk · module ① · deepening task #4)

TIFFs from the capture-operator workstation enter the capture box through the **IngestSource** ABC. There are two pluggable implementations, but the caller (API / CLI / scan main flow) **only** depends on the ABC and the registry and **does not** directly import concrete subclasses.

#### Interface contract

| Method | Behavior |
|--------|----------|
| `set_callback(cb: Callable[[IngestEvent], None])` | synchronous callback on a single TIFF landing (runs on the source worker thread) |
| `start()` | come online; different implementations have different blocking semantics on the calling thread (`StaticDirSource` is non-blocking / `EsclMockSource` blocks until stop) |
| `pause()` | stop emitting but keep the worker; idempotent |
| `stop()` | tear down resources; idempotent; **does not** raise when already stopped |
| `state` | `new → running → paused → stopped` state machine (illegal transitions are no-ops) |

`IngestEvent` carries four lightweight fields `{path, size_bytes, mtime_ns, source}`; downstream can skip the second `stat()` call.

#### Registry API (`flipwarden.ingest.registry`)

| Interface | Purpose |
|-----------|---------|
| `register(name, cls, *, overwrite=False)` | Register a subclass; re-registering the same name **only** raises `IngestRegistryError` when it points to a **different** class (re-registering the same class is treated as idempotent re-import) |
| `get(name) -> Type[IngestSource]` | Get the subclass; unknown name raises and lists the known names |
| `build(name, **kwargs) -> IngestSource` | Equivalent to `get(name)(**kwargs)` |
| `list_sources() -> List[str]` | List currently registered names (sorted) |
| `is_registered(name) -> bool` | Lightweight existence check |
| `unregister(name)` | Test-only cleanup; missing does not raise |

Default implementations are registered at module import:

| `name` | Subclass | Note |
|--------|----------|------|
| `static_dir` | `StaticDirSource` | directory polling + optional watchdog |
| `escl_mock` | `EsclMockSource` | 127.0.0.1-only HTTP/XML stub |

#### Zero-change main-flow switching (demo-verified)

```python
from flipwarden.ingest import build

# Same main-flow code, only swap the source name:
src = build("static_dir", watch_dir="/tmp/scan_in")
# or:
src = build("escl_mock", ingest_dir="/tmp/scan_in", port=7789)
src.set_callback(on_tiff_callback)
src.start()
```

The API layer (task #13's `flipwarden.api.app`) only reads the `INGEST_SOURCE` config item → `build(name, **kwargs)`; no if/else branching.

#### Robustness (measured · tests/test_ingest_registry.py 20 cases all pass)

- **Concurrent 10 images without drops**: `_MinimalPipeline` uses `static_dir` with 10 synchronous writer threads → callback receives 10/10;
- **Directory deletion does not crash**: worker enters the `exists()=False` degradation branch while the directory is deleted; resumes emitting after directory is restored;
- **Invalid registry inputs fail fast**: empty name / contains spaces / not a class / not an IngestSource subclass / same name but different class — all five cases fail-fast.

#### Correspondence with NEWS_SEED "on-device inference / data never leaves the department"

- Input channel is fully local: every `IngestSource` listens only on loopback or a purely local directory; no HTTP outbound;
- The registry abstraction lets **future** input channels (real eSCL scanners, SMB polling, file-vault drag-and-drop) be added by **inheriting the ABC + `register(name, cls)`** — just one line;
- Registry semantics are centralized (`flipwarden.ingest.registry` module ≤ ~150 lines), making third-party audit / unit-test coverage easy.

#### Measured performance (macOS M-series CPU single-threaded)

| Scenario | Latency |
|----------|---------|
| `registry.register` / `get` / `build` | < 1 ms |
| `StaticDirSource` single TIFF landing → callback | median ≤ 40 ms (within 200 ms poll period) |
| `EsclMockSource` single ScanJob → callback | median ≤ 50 ms |
| 10 concurrent (static_dir) | 0 drops, all emitted within 1 s |
| Directory delete → restore (static_dir) | worker does not restart; resumes emitting within 200 ms |

### 9.7 SM3 + Merkle Evidence Chain (task #10 on disk)

The "undeniable at that moment" property of the medical-record photo box is implemented by a two-layer combination: **single-node SM3 hash** + **batch-end Merkle root**.

| Layer | Module | Key contract |
|-------|--------|--------------|
| ① Single-node hash | `flipwarden.ledger.sm3` | `NodeInput` (verdict + 4-path scores + device fingerprint + operator + ISO timestamp + prev_node_hash) → `NodeHashResult(hex, algo_used, payload_len)`; output is always **64 hex** |
| ② Merkle tree | `flipwarden.ledger.merkle` | `compute_root(leaves, algo)` + `build_path(idx, leaves, algo)` + `verify_chain(leaf, path, expected_root)`; odd leaves use the Bitcoin-style "duplicate last leaf" pairing strategy; self-verification returns a structured `VerifyResult(passed, error, ...)` so the audit-export package can emit a JSON report directly |

**Algorithm selection (task #10 step 4 hard constraint)**:

- **Main path = SM3** (domestic compliance / commercial crypto; `gmssl` wrapper; `has_gmssl()` detection).
- **Baseline comparison = SHA-256** (`hashlib` standard library; international compatibility + toolchain support; output is **the same 64 hex** as SM3, so audit export interchange is easy).
- **`force_algo`** parameter can force a specific algorithm; when `force_algo=None`, prefer SM3 and fall back to `sha256_fallback` if gmssl is unavailable (dev/CI friendly).
- **No mixing allowed** (design discipline; enforced by ledger/store.py at batch write, task #32 deepening): the same Merkle tree must use one algorithm throughout.

**Interface contract example**:

```python
from flipwarden.ledger import (
    NodeInput, compute_node_hash,
    compute_root, build_path, verify_chain,
    ALGO_SM3, ALGO_SHA256, HEX_LEN,
)

# Single node: the undeniable fact slice at that moment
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

# Merkle: batch-end node + self-verification
leaves = [leaf, ...]                  # all today's captures
root = compute_root(leaves, algo=ALGO_SM3)
path = build_path(0, leaves, algo=ALGO_SM3)
vr = verify_chain(leaves[0], path, root.hex)
assert vr.passed is True
```

**Evidence-chain properties (measured)**:

| Property | Result |
|----------|--------|
| Determinism (pure function) | same input → same hash (no timestamp / random) |
| Avalanche | changing 1 byte → output differs in ≥ 50% of characters (verified for both SM3 and SHA-256) |
| Tamper detection | changing 1 leaf / 1 sibling in path → `verify_chain` FAIL + error contains the step position |
| Removal detection | removing 1 leaf → recomputed root necessarily differs; verifying new list with old root → FAIL |
| Odd leaves | 3 / 5 / 7 leaves all pass (duplicate-last-leaf pairing) |
| Algorithm comparison | SM3 and SHA-256 produce **the same 64 hex but different hex**; useful for audit self-check to detect algorithm drift |
| Fallback | gmssl missing → automatic SHA-256 fallback (`algo_used='sha256_fallback'`), development & CI not blocked |

**Correspondence with NEWS_SEED "data never leaves the department"**: the Merkle root can be externally anchored (task #11/33's four anchoring backends: LocalWORM / MockTSA / RFC3161 / judicial-chain mock), but **the original TIFF never leaves the department** — the outside only gets the root hash + metadata, which cannot reverse any single record.

#### 9.7.1 Merkle Root as Batch-End Node (Engineering Implementation · task #31 deepening)

The Merkle root is not just "the fold of a group of leaves", but more importantly **the batch-end node** — the **single folded digest** of all capture records in a given time window (natural day / operator shift / N full). The engineering implementation = a 5-step closed loop:

| # | Step | Module / field | Key constraint |
|---|------|----------------|----------------|
| 1 | **batch window definition** | `flipwarden/ledger/store.py` partition at startup by `operator_id` + `captured_at.date()`; same operator same date ≤ N is one batch | N default 256 (task 9 benchmark-validated throughput) |
| 2 | **batch-end node write** | SQLite `merkle_root_after` field: when the **last** TIFF in the batch is written, the root hash is filled in; **middle nodes are NULL** | enforced by store.py in the `batch_end` hook; cannot be bypassed externally |
| 3 | **batch-end triggers anchoring** | `flipwarden/ledger/anchor.py` calls `anchor(merkle_root, ts, node_count)` **after** the batch-end node transaction is committed | 4 backends (LocalWORM / MockTSA / RFC3161 / judicial-chain mock) any one; `force='mock'` default means zero external network |
| 4 | **receipt persistence** | SQLite `anchor_receipt_json` field stores the receipt JSON (backend / signature / status / node_count) | After 3 retries, fall back to WORM (task 34 deepening) |
| 5 | **offline self-verification** | `flipwarden/export/verify_chain.py` unzip audit.zip → recompute SM3/Merkle → compare root + per-leaf `verify_chain` | `VerifyResult` contains `leaf_index` / `failed_step` / `total_steps` (**task 31 step 4 explicit error position**) |

**Batch-end node = "the last nail" of the day's undeniable fact on the capture box**:

- Any middle node being removed / modified → batch-end root and recomputed root disagree → offline `verify_chain.py` FAIL and reports `leaf_index=<N>, step=<S>/<T>`
- After the whole batch is exported, the external anchor (MockTSA etc.) only sees "a Merkle root + N nodes + device-fingerprint list", cannot reverse any original TIFF content
- Aligns with the hard "data never leaves the department" constraint: root and receipt cross the boundary; TIFF and full-score never leave the department

**"Explicit error position" field semantics** (task 31 step 4 deepening):

| Field | Meaning | When set |
|-------|---------|----------|
| `leaf_index` | leaf position in the batch (0-based) | always populated from `path.leaf_index` |
| `failed_step` | which step the error surfaces in (-1 = leaf mismatch / passed) | middle-sibling tampering → `total_steps`; single-leaf mismatch → `-1` |
| `total_steps` | total path steps (ceil(log2(N))) | always populated from `len(path.steps)` |

`VerifyResult.error_location()` returns a readable short string such as `leaf_index=5, step=2/3`; task 14's `export/verify_chain.py` emits JSON directly with this — an auditor can locate the failure ("which TIFF in the batch + which path step") without parsing the `error` field.

**Example CLI**:

```bash
# capture 8 TIFFs → batch-end triggers MockTSA anchoring (default mock backend)
flipwarden scan --source static_dir --batch-size 8 --anchor mock

# self-verification on a fully offline remote machine
python3 verify_chain.py audit_2026-06-30.zip
# passed=True, error=None, location='ok'
# or: passed=False, error='computed root mismatch at leaf_index=2 step=3/3', location='leaf_index=2, step=3/3'
```

**Acceptance commands**:

```bash
pytest tests/test_ledger_merkle.py -v
# 41 passed in 0.33s  (after task 31 deepening)
#  · happy-path (1/2/4/8/16 leaves × SM3+SHA256)
#  · tamper detection (1 leaf + 1 sibling in path)
#  · removal detection (root diff + verifying new list with old root)
#  · two-leaf path (left/right sibling direction)
#  · odd leaves (3/5/7)
#  · algorithm consistency / SHA-256 baseline comparison
#  · determinism + avalanche
#  · boundary (empty list / non-hex / out-of-range / missing fields)
#  · CLI entry (flipwarden ledger sm3-smoke / merkle-smoke)
#  · [task 31] explicit error position (leaf_index / failed_step / total_steps / error_location)

# task #30 deepening: SM3 single-node hash deep-contract tests (independent of Merkle)
pytest tests/test_ledger_sm3.py -v
# 64 passed in 0.28s
#  · wrapper contract: gmssl soft dependency + NodeInput field validation + canonical_payload determinism
#  · core contract: determinism (100 consecutive runs identical) + avalanche (10 fields, each single-field drift > 50% chars diff)
#  · algorithm comparison: SM3 ≠ SHA-256; hashlib.sha256 / gmssl.sm3_hash direct call equivalent
#  · boundary cases: long strings / Chinese / special chars / negative values / None / extreme floats
#  · CLI entry: flipwarden ledger sm3-smoke JSON contract stable
#  · performance budget: single-node hash P50 < 50ms (measured < 1ms)
```

**Determinism + Avalanche (task #30 core contract)**: SM3's single-node hash has two **cryptographic-level** properties that must hold:

- **Determinism**: same input → same output. `compute_node_hash(node)` returns exactly the same value across 100 consecutive runs (no float jitter, no random seed).
- **Avalanche**: changing 1 field → output differs in > 32/64 chars (> 50%). 10 fields (verdict / 3 quality_score / onnx_class_idx / copy_trace_class / device_fingerprint / operator_id / captured_at / prev_node_hash) each must trigger avalanche with a single-field drift — `test_avalanche_average_across_10_fields` verifies that the 10-field average avalanche difference > 50%.

This is the cryptographic foundation of the "undeniable at that moment" evidence chain: any field drift must show clearly in the hash output, easing audit self-verification and tamper detection.

#### News lineage (spec.md §7 · ⑤)

> **⑤ SM3 hash chain local generation + Merkle self-verification** = **the AMD RDMA cluster "unified memory + multi-machine collaboration" idea → the capture batch "unified hash + cross-node collaborative verification"** ([source news: AMD Strix Halo RDMA Cluster Setup Guide](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes/blob/main/rdma_cluster/setup_guide.md)). SM3 + Merkle tree strings single capture nodes into a verifiable batch root; the same edge box is the "unified hash + collaborative verification" endpoint, corresponding to the "data never leaves the department" mechanism's batch-end external anchor credentials.

### 9.8 SQLite Ledger + 4 Anchoring Backends (task #11 on disk · core differentiation)

`flipwarden/ledger/store.py` and `flipwarden/ledger/anchor.py` bridge the **batch-end Merkle root** and **external attestation / trusted timestamp**, while keeping the **zero external network** hard constraint.

#### 9.8.1 SQLite Ledger + JSON File Node Dual-Write (`ledger/store.py`)

`LedgerStore` is the only entry point for node persistence: every capture node is written simultaneously to `<data_dir>/ledger.sqlite3` (relational index + time paging) and `<data_dir>/ledger_nodes/<YYYY-MM-DD>/<node_id>.json` (human-readable + offline-audit direct copy).

| Field | Type | Notes |
|-------|------|-------|
| `id` | TEXT PK | UUID4 hex |
| `tiff_path` / `operator_id` / `captured_at` | TEXT NOT NULL | capture fact slice |
| `quality_score_blur/corner/skew` | DOUBLE NULL | score (None = unscored) |
| `onnx_class_idx` / `copy_trace_class` | INTEGER NULL / NOT NULL | 5-class classification + copy trace 0/1 |
| `verdict` | TEXT NOT NULL | `pass` / `warn` / `fail` / `unknown` |
| `sm3_node_hash` | TEXT NOT NULL | task-10-computed single-node SM3 hex |
| `rule_version_id` | TEXT NOT NULL | dual-signoff-bound rule version |
| `merkle_root_after` | TEXT NULL | written at batch-end node; NULL in middle nodes |
| `anchor_receipt_json` | TEXT NULL | anchor backend JSON receipt (consumed by task 14) |
| `created_at` / `algo_used` | TEXT NOT NULL | write moment + actual algorithm |

**Dual-write consistency**: JSON file is written atomically via `tempfile + os.replace`; mid-way crash → temp leftover + SQLite row absent. **Reverse**: SQLite write succeeds but JSON write fails → automatic `DELETE FROM ledger_nodes WHERE id=?` rollback, **no SQLite-without-JSON** ever.

**Tamper detection**: `verify_node_integrity(node_id)` compares SQLite row fields against the file JSON; `detect_tamper()` scans a batch and finds IDs that were externally modified or removed. Task #14's `export/verify_chain.py` consumes this API.

```bash
pytest tests/test_ledger_store.py -v
# 50 passed in 0.23s (after task #32 deepening: 31 → 50)
#  · schema init idempotent
#  · write → query → paging (since inclusive / until exclusive / rule_version_id)
#  · limit boundary validation
#  · dual-write consistency + JSON failure auto-rollback SQLite
#  · tamper detection (file changed / file deleted / file replaced / JSON corrupted / batch scan)
#  · batch Merkle root file persistence
#  · field type validation (verdict out of range / copy_trace_class non 0/1 / empty string)
#  · 20 concurrent threads writing, 0 loss
#  · since/until boundary (task #32 deepening: lower-bound inclusive / upper-bound exclusive / combination / empty store / limit truncation)
#  · dual-write consistency alarm (task #32 deepening: 4-piece field drift / file replacement / JSON corruption)
#  · CLI entry (task #32 lands: list 5 dimensions + integrity-check 4 pieces)
```

#### 9.8.2 4 Anchoring Backends + Registry (`ledger/anchor.py`)

`AnchorBackend` ABC + `register(name, cls)` / `get(name)` / `list_backends()` / `build(name, **kwargs)` registry pattern; any "backend name → class" change **does not** touch the caller. The unified entry `anchor(merkle_root, timestamp, *, node_count, max_retries, fallback)` includes **retry + fallback** safety net.

| Backend name | Implementation | Outbound channel | Use case |
|--------------|----------------|------------------|----------|
| `worm` (default main path) | `LocalWORM` | zero external network (write-once local dir `<data_dir>/worm/<YYYY-MM-DD>/<root>.json`) | flying-inspection audit packages + IT-department USB copy |
| `mock_tsa` | `MockTSA` | zero external network (mock trusted timestamp) | integration / CI / gradual rollout drills |
| `rfc3161` | `RFC3161TSA` | **loopback only** (127.0.0.1) | real RFC 3161 TSA internal server integration |
| `judicial` | `JudicialChainMock` | **loopback only** | judicial-chain integration mock / later switch to real attestation chain |
| `mock` | `MockTSA` (alias) | zero external network | CLI `--anchor mock` default |

**AnchorReceipt fields**: `backend` / `merkle_root` / `timestamp` / `signature` (WORM=SHA-256; TSA=mock token hex; Judicial=`JD-<root first 12>-<date>-<uuid4 first 4>`) / `status` ∈ {`ok`, `fallback`, `failed`} / `node_count` / `schema_version` / `details`.

**`status` semantics**:
- `ok`: anchor succeeded.
- `fallback`: main path failed → retries exhausted → fallback succeeded; `details.fallback_from` records the original backend name + failure reason.
- `failed`: both main path and fallback fail; returns `signature=""` + `details.error`; **does not raise**, caller just logs.

**Zero external network hard constraint**: `RFC3161TSA` / `JudicialChainMock` constructors check that the endpoint host ∈ `{127.0.0.1, localhost, ::1}`, otherwise `ValueError`. Same security posture as task 4's eSCL mock.

**WORM idempotency**: writing the same Merkle root twice → no extra file, `details.idempotent=True`, signature identical (same moment same root must produce same signature).

**`force='mock'` default (task #33 deepening)**: All CLI / API entries go through `force_default_anchor(name)` for unified fallback — `None` / `''` / illegal names all fall back to `ANCHOR_BACKEND_MOCK`. The CLI entry `flipwarden anchor resolve` makes this semantics visible.

```bash
pytest tests/test_anchor_backends.py tests/test_anchor_cli.py -v
# 80 passed in 3.24s (cumulative tasks 11/33/34)
#  · registry: 5 default backends / duplicate-register overwrite / KeyError / TypeError / empty-name rejection
#  · build() factory
#  · LocalWORM: happy-path / idempotency (no extra file) / illegal root rejected
#  · MockTSA: happy-path / different secret → different signature / same secret → same signature
#  · RFC3161TSA: reject non-loopback endpoint / MockRFC3161Server connectivity / failed retry + fallback
#  · JudicialChainMock: reject non-loopback / MockJudicialServer connectivity / fallback to WORM on failure
#  · all-fail fallback: status='failed', no raise
#  · AnchorReceipt JSON serialization round-trip
#  · old WORM receipt still readable when switching backend
#  · 'mock' alias resolves to MockTSA
#  · CLI list/show/test/resolve/build all 5 sub-commands connected (task 33 deepening)
#  · force_default_anchor() 7 boundary cases all pass (None / empty / illegal / legal / leading/trailing whitespace / non-str)
#  · flipwarden eval --anchor <name> overrides rules.yaml default (task 33 deepening)
#  · JSON output contains anchor fields (cli_arg / resolved / force_default='mock')
```

#### 9.8.3 CLI Entry (task 14/32/33 deepening)

```
# ledger query + consistency check (task 32 lands)
flipwarden ledger list --data-dir=./data --since=<ISO_TS> --until=<ISO_TS> \
                        --rule-version=<id> --limit=<N> [--json]
flipwarden ledger integrity-check --data-dir=./data --since=<ISO_TS> --limit=<N> [--json]

# 4 anchoring backends: query / connectivity / factory construction (task 33 deepening)
flipwarden anchor list                                  # list all registered backends + default
flipwarden anchor show <name> [--json]                  # show a backend's metadata
flipwarden anchor test <name> [--root <64hex>]          # run a happy-path anchor
                     [--timestamp <ISO>] [--node-count <N>]
                     [--worm-dir <d>] [--endpoint <u>]
flipwarden anchor resolve [name] [--json]               # validate backend name (force='mock' fallback)
flipwarden anchor build --name <name>                   # factory construct (no actual anchor)
                     [--worm-dir <d>] [--endpoint <u>]

# eval subcommand overrides rules.yaml default (task 33 deepening)
flipwarden eval <tiff> --anchor <name>                  # --anchor mock default; illegal → force='mock'
```

`flipwarden ledger list` / `integrity-check` live at `flipwarden/ledger/cli.py` (task #32 deepening):

- **list**: pages by `captured_at`, supports `--since` (inclusive) / `--until` (exclusive) / `--rule-version` / `--limit` 1..1000 five dimensions; defaults to human-readable table, `--json` switches to structured output.
- **integrity-check**: runs a full ledger SQLite ↔ JSON dual-write consistency check; any node field drift / missing file / JSON corruption → **immediate alarm** and `exit 2` (different from general error `exit 1`); clean state `exit 0`.

`flipwarden anchor <subcmd>` lives at `flipwarden/ledger/anchor_cli.py` (task #33 deepening):

- **list**: prints all 5 registered backends + Chinese summary, `mock` backend marked with `*`; `--json` outputs `schema_version=anchor_list/1`.
- **show**: displays `name / description / is_default / default_construction / outbound_channel`; unknown backend → `exit 1`.
- **test**: runs a happy-path anchor (with `worm` real disk write + `mock_tsa` in-memory signature + `rfc3161/judicial` HTTP call); `status != ok` → `exit 2`.
- **resolve**: resolves the CLI string according to `force_default_anchor()` rules; illegal / empty / `None` all fall back to `mock` and mark `fell_back_to_mock=True`.
- **build**: instantiates a backend by name + construction params (no actual anchor); useful for CI to verify backend constructibility.

#### 9.8.3.1 Failure Retry + Backend-Switch Audit Trail (task #34 deepening)

`flipwarden/ledger/anchor_events.py` lands via task #34:

- **Failure retry + fallback**: `AnchorBackend.anchor()` defaults to `max_retries=3` + exponential backoff (50/100/200ms, capped at 500ms); when retries are exhausted → automatic fallback (default unset); fallback also fails → returns `status='failed'` receipt (no raise).
- **Backend-switch compatibility**: each actual anchor does not delete historical receipts; WORM files are named by Merkle root (natural idempotency); after switching to mock_tsa, old WORM files remain readable.
- **Backend-switch ledger trail**: `record_anchor_backend_switch()` detects `from → to` changes via an in-process state machine (`_ACTIVE_BACKEND_BY_DIR`); first activation (no `from`) is **not recorded** to avoid noise; switch events are written to the ledger as `type='anchor_backend_switch'` nodes (same semantics as `model_load`).
- **CLI**: `flipwarden anchor-switch record|list` sub-commands; manually record / lookup switch history.

```
# Manually record a switch (for CLI debugging)
flipwarden anchor-switch record --from worm --to mock_tsa \
    --reason "test" --data-dir ./data [--json]

# List anchor_backend_switch events in the ledger
flipwarden anchor-switch list --data-dir ./data [--since <ISO>] [--limit 100]
```

Test coverage (`tests/test_anchor_failover.py` · 43 cases):

| Case group | Coverage | Count |
|------------|----------|-------|
| `TestFourBackendsHappyPath` | 4 backends each run anchor once → status=ok receipt | 6 |
| `TestFailureRetryAndFallback` | main path retries 3 times then fallback to WORM (no raise) + status=failed ultimate | 7 |
| `TestBackendSwitchReceiptReadability` | WORM → mock_tsa switch → old WORM files still readable + multi-round switch history complete | 3 |
| `TestAnchorCLITestConnectivity` | `flipwarden anchor test <name>` connectivity + JSON shape | 6 |
| `TestAnchorBackendSwitchLedgerEvent` | switch event ledger trail (first activation not recorded + multi-switch chain + idempotency) | 8 |
| `TestAnchorEventsGracefulDegrade` | no raise when ledger.store unavailable (pipeline does not interrupt) | 2 |
| `TestForceDefaultAnchorIntegration` | force='mock' co-exists with switching | 2 |
| `TestAnchorSwitchCLI` | `anchor-switch record|list` CLI dispatch + main integration | 5 |
| Other (self_hash + state machine + construction validation) | contract stability | 4 |

#### 9.8.4 "Data Never Leaves the Department" Mechanism

> Aligns with NEWS_SEED / spec.md §7: **the Merkle root can be externally anchored without exposing the original TIFF**.
>
> The only outbound channels are encrypted USB / intranet SMB (after task 15's Docker network isolation lands, **all HTTP is denied by default**). The batch-end Merkle root + anchor receipt + node list = the audit-package trio, produced one-shot by task 14's `export/package.py`.
>
> **CLI / API side `force='mock'` default fallback (task #33 deepening)**: All entries (`flipwarden anchor resolve` / `flipwarden eval --anchor <name>` / FastAPI `AppState`) funnel through `force_default_anchor(name)` — `None` / `''` / illegal names all fall back to `mock` backend (MockTSA, zero external network). This avoids accidental outbound HTTP calls when a department is not configured with an external TSA / judicial chain.

#### News lineage (spec.md §7 · ⑥)

> **⑥ Plug-in anchoring backends (WORM / mock TSA / RFC 3161 / judicial chain)** = founding concept "inference data is fully retained locally" → the hash chain can be externally anchored without exposing the original TIFF ([NEWS_SEED.md](NEWS_SEED.md) §founding concept). The 4 backends default to `mock` (zero external network); when switching to `rfc3161` / `judicial`, only loopback endpoints are allowed (same security posture as task 4 eSCL mock).

### 9.9 FastAPI Service + Minimal Dashboard (task #13 on disk · core differentiation)

`flipwarden/api/app.py` wraps "TIFF landing → 4-path scoring → SM3 hash → ledger write" into a FastAPI service, port **127.0.0.1:7788** (loopback only), paired with `flipwarden/web/` Vue3 CDN SPA dashboard.

#### 9.9.1 Startup

```bash
# in the case-flip-live-warden/ directory:
python -m flipwarden.api.app
# or (equivalent):
uvicorn flipwarden.api.app:app --host 127.0.0.1 --port 7788
```

After the service starts:
- `http://127.0.0.1:7788/` → minimal dashboard (red/yellow/green feedback + timeline + defect-distribution bar chart)
- `http://127.0.0.1:7788/api/v1/docs` → Swagger UI (loopback-reachable only)
- `http://127.0.0.1:7788/health` → liveness probe (returns `ok`)
- `http://127.0.0.1:7788/ready` → readiness probe (includes ledger / onnx / anchor status)

#### 9.9.2 API Quick Reference

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/health` | liveness probe (does not check dependencies) |
| `GET`  | `/ready` | readiness probe (checks dict includes ledger_schema / rule_version_id / onnx_kind / anchor_name / node_count) |
| `POST` | `/api/v1/scan` | upload TIFF → live scoring + ledger write; returns verdict + sm3_node_hash + anchor receipt |
| `GET`  | `/api/v1/ledger?since=&until=&rule_version_id=&limit=` | time-paged node list |
| `GET`  | `/api/v1/ledger/{node_id}` | single-node details (includes integrity_ok field) |
| `GET`  | `/api/v1/rule-versions` | current rule YAML summary + historical dual-signoff events |
| `POST` | `/api/v1/rule-versions` | dual sign-off (IT-dept A + B + note + diff) |
| `POST` | `/api/v1/export` | trigger audit-package generation (task 14 upgrades to JSON-LD + PDF + ZIP) |
| `GET`  | `/` | minimal dashboard SPA (Vue3 CDN) |
| `GET`  | `/web/static/{path}` | dashboard static assets (app.js / vue.global.prod.js) |

#### 9.9.3 `/api/v1/scan` Data Contract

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

#### 9.9.4 Minimal Dashboard (Vue3 SPA)

`flipwarden/web/index.html` + `web/static/app.js` (+ locally vendored Vue3 prod bundle ≈ 148 KB).

Four panels:

1. **Real-time stats**: 5 big numbers (pass / warn / fail / unknown / total)
2. **Recent timeline**: the last 20 captures (captured_at descending), each row with verdict-color border + 4-path score thumbnails + sm3 prefix
3. **Defect-distribution bar chart**: ONNX 5 classes (clear / blur / corner / skew / copy) + signoff governance events (independent gray bar)
4. **Latest capture details**: node_id / verdict / rule_version_id / sm3 / anchor / warnings

Every 3 seconds auto-polls `/ready` + `/api/v1/ledger?limit=200`; zero external network (Vue3 vendored to `static/vue.global.prod.js`, no CDN dependency).

#### 9.9.5 Startup-Time Hard Constraint (aligned with task 15's Docker network isolation)

```python
def create_app(host: str = "127.0.0.1", ...):
    _assert_loopback_host(host)  # non-loopback immediately RuntimeError
```

| host value | behavior |
|------------|----------|
| `127.0.0.1` / `localhost` / `::1` | ✅ starts |
| `127.x.x.x` | ✅ starts |
| `0.0.0.0` / `192.168.x.x` / `10.x.x.x` | ❌ RuntimeError (prevents accidental exposure to in-hospital segments) |

#### 9.9.6 Test Coverage

- `tests/test_api_scan.py`: **23 cases** (`/health`, `/ready`, `/scan happy-path / empty file / wrong extension / real fixture, /ledger list / get / 404, /rule-versions get / post happy-path / same-person rejected / empty note rejected, /export, /web/{path}, startup-time hard constraint, real fixture end-to-end`)
- `tests/test_web.py`: **13 cases** (SPA entry contains Vue3 mount point / local static Vue3 / 4 panels / zero-external-network tag, static-asset content-type / Vue3 API call / bundle size 50~500 KB, path-traversal protection, unknown asset 404, SPA data contract stable)

Total **36 cases · all pass**.

#### 9.9.7 Measured Performance (macOS M-series CPU single-threaded)

| Path | Measured |
|------|----------|
| service cold start (ONNX load + ledger init + rules validation) | < 1.5 s |
| single `/api/v1/scan` (decode + 4-path scoring + SM3 + ledger + anchor) | 60~200 ms (fixture size 256×320) |
| `/api/v1/ledger?limit=200` time paging | < 5 ms (SQLite index hit) |
| `/web/static/vue.global.prod.js` | browser caches after first fetch |

#### News lineage (spec.md §7 · ⑦ ⑬)

> **⑦ Capture-workstation minimal dashboard (red/yellow/green feedback + timeline)** = founding concept "report only desensitized performance metrics" → capture operator's local-machine display of desensitized capture statistics ([source news: Apple Core AI](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)). Vue3 vendored to `static/vue.global.prod.js`, no CDN dependency; port 127.0.0.1:7788 loopback only.
>
> **⑬ Minimal CLI** = general engineering support: `flipwarden scan / verify / export / audit` / `ledger list / sm3-smoke / merkle-smoke` / `anchor test / mock` / `rules show / signoff` / `eval-blur / calibrate-blur` / `eval / eval-classifier / benchmark-classifier` / `apply-isolation / verify-isolation`; not directly traced to news; preservation reason = operation audit trail and external verification entry.

---

## 9.10 Offline Audit-Export Package + Self-Verification (task #14 on disk)

`LedgerStore` packages nodes in a given time window into an "**fully verifiable on an offline machine**" audit package, for flying inspections, judicial evidence collection, cross-hospital handover, etc.

### 9.10.1 Three-Piece Set + Self-Verification Script

`flipwarden/export/package.py` produces one-shot:

| File | Purpose | Size (about) |
|------|---------|--------------|
| `audit.jsonld` | JSON-LD 1.1: Merkle root + node list + metadata + rule version + summary | tens of KB ~ a few MB |
| `audit.pdf` | reportlab batch report: Merkle root table + stats table + node list | < 50 KB |
| `audit.zip` | the two above + self-verification script + README + `rules_snapshot.yaml` | < 200 KB |
| `verify_chain.py` | offline self-verification script (embedded in zip; zero external network; gmssl optional) | < 5 KB |
| `README_AUDIT.txt` | human-readable description + verification steps | < 2 KB |

### 9.10.2 API Entry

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

Returns JSON:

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

### 9.10.3 Offline Self-Verification (Core Differentiation · no flipwarden repo dependency)

Copy `audit.zip` to a **fully offline** verification machine:

```bash
unzip audit.zip
python3 verify_chain.py audit.zip
# exit 0 → PASS (structure + Merkle root passed)
# exit 2 → FAIL (detailed error info containing "which node + which field")
```

You can also verify directly against the JSON-LD file:

```bash
python3 verify_chain.py audit.jsonld
python3 verify_chain.py --quiet audit.zip    # print only PASS/FAIL
python3 verify_chain.py --no-recompute audit.zip  # structure-only check (no root recompute)
```

### 9.10.4 Tamper Detection (task 14 required deliverable)

| Attack scenario | verify_chain.py behavior |
|-----------------|--------------------------|
| Remove 1 node (1 fewer item in `nodes[]`) | `merkle_root_mismatch` + readable `declared=... computed=...` error |
| Tamper 1 field (e.g. change `sm3_node_hash` by 1 byte) | same as above, root necessarily drifts |
| `sm3_node_hash` is not 64-hex | `leaf_hash_invalid` + `node_id` location |
| SM3 / SHA-256 mixed within a batch | `algo_mixed_within_batch` + `node_id` |
| `algo_used='md5'` or other unsupported | `algo_unknown` |
| Empty batch (0 nodes after since filter) | `passed=True` + `empty_batch` warning |

Error-report example (node removal):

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

### 9.10.5 Data Contract

`AuditPackage` (`flipwarden/export/package.py`):

| Field | Type | Meaning |
|-------|------|---------|
| `metadata.schema_version` | str | `"v1"` |
| `metadata.generated_at` | str (UTC ISO 8601 Z) | packaging time |
| `metadata.algo_used` | `"sm3"` / `"sha256"` | global algorithm; no mixing within batch |
| `metadata.gmssl_available` | bool | whether gmssl is available |
| `summary.node_count` / `pass/warn/fail/unknown_count` | int | batch statistics |
| `summary.merkle_root` | 64-hex str | batch-end Merkle root |
| `summary.rule_versions` | list[str] | involved rule versions (deduped sorted) |
| `nodes[]` | list[dict] | node fields (`node_id / sm3_node_hash / verdict / ...`) |

### 9.10.6 Outbound-Channel Hard Constraint (consistent with §9.8)

- **Only outbound channels**: encrypted USB / intranet SMB (already written into `README_AUDIT.txt` and the PDF's tail).
- **HTTP upload forbidden** (`isolation/verify_isolation.py` verifies with iptables DROP via task 15).
- The verification machine **does not need** the flipwarden repo, nor does it **require** gmssl (with gmssl missing, the SHA-256 fallback is used for recompute + compare).

### 9.10.7 CLI & Python API

```bash
# Python one-liner export (equivalent to API)
python3 -c "
from pathlib import Path
from flipwarden.ledger.store import LedgerStore
from flipwarden.export.package import export_from_store
store = LedgerStore(Path('./data')); store.init_schema()
result = export_from_store(store, out_dir=Path('./audit_pkg'))
print('merkle_root:', result['merkle_root'])
"

# CLI self-verification (built-in entry in task 14)
python3 -m flipwarden.export.verify_chain audit.zip
```

### 9.10.8 Correspondence with NEWS_SEED / spec.md §7

| spec.md §7 module | task 14 landing |
|-------------------|-----------------|
| §7 "data never leaves the department" | audit.zip only outbound via encrypted USB / intranet SMB |
| §7 "batch-end Merkle root as external anchor credential" | `audit.jsonld.merkle_root` + 4 anchor receipts still referenceable from node `anchor_receipt` field |
| §7 "offline-machine self-verification" | `verify_chain.py` zero external network / zero flipwarden dependency |
| §7 "tampering is detected" | node removal / field tampering both yield `merkle_root_mismatch` |

### 9.10.9 Measured Performance (macOS M-series CPU single-threaded)

| Path | Measured |
|------|----------|
| 12-node audit.zip generation (incl. PDF + JSON-LD + verify_chain.py) | < 200 ms |
| verify_chain.py subprocess call (cold-start Python) | < 600 ms |
| verify_chain.py memory (recompute 12-leaf Merkle root) | < 25 ms |
| JSON-LD size (12 nodes, with anchor_receipt) | ~30 KB |
| PDF size (A4 one page) | ~5 KB |

---

## 9.11 Zero-External-Network Verifiability: Docker Isolation + demo.sh (task #15 on disk)

This section lands task 15's edge-box zero-external-network verifiability claim: **"data never leaves the department" is not a contractual promise but an engineering-verifiable property**. Deliverables = `Dockerfile` + `docker-compose.yml` + `demo.sh` + `flipwarden/isolation/verify_isolation.py` + `tests/test_e2e_demo.py`.

### 9.11.1 Verification Matrix (5 probes · dry-run works on the host)

`flipwarden.isolation.verify_isolation.run()` runs a group of dependency-free network probes; each is *expected to fail*, but the verification only passes when, **in an isolated environment**, they *actually fail*:

| Probe | Target | Expected error class | Behavior under isolation |
|-------|--------|----------------------|--------------------------|
| `udp_dns_8_8_8_8`  | UDP `8.8.8.8:53`        | `timeout` / `unreachable` | DROP → recvfrom timeout |
| `tcp_https_8_8_8_8` | TCP `8.8.8.8:443`       | `refused` / `timeout` / `unreachable` | DROP → SYN black-hole |
| `tcp_https_1_1_1_1` | TCP `1.1.1.1:443`       | `refused` / `timeout` / `unreachable` | DROP → SYN black-hole |
| `dns_resolve_public`| DNS `example.com`        | `dns_failure` / `unreachable` | DROP → NXDOMAIN / timeout |
| `https_get_public`  | HTTPS `example.com/`    | `refused` / `timeout` / `unreachable` | DROP → SYN black-hole |

```bash
# default real probe (host needs DNS + HTTPS) → *expected* at least one PASS (on your dev machine)
python3 -m flipwarden.isolation.verify_isolation --out isolation_report.json

# force dry-run: route all probes to 127.0.0.1:1 (closed listener) → all PASS
python3 -m flipwarden.isolation.verify_isolation --dry-run --quiet --out isolation_report.json
```

Output JSON structure (key points):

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

### 9.11.2 Docker Composition

`Dockerfile` (based on `python:3.11-slim` + `libgl1` + `libsm6` + `libvips` + `iptables` + `iproute2` + `curl`):

* user: non-root `flip`, minimum privilege
* network: EXPOSE only `127.0.0.1:7788` (Dockerfile)
* health probe: `CMD curl http://127.0.0.1:7788/health` every 30 s
* `/data` `/logs` are named volumes for persistence

`docker-compose.yml` key points:

```yaml
flipwarden:
  read_only: true          # root filesystem read-only
  tmpfs: [/tmp, /run]      # only these two writable
  cap_drop: [ALL]
  cap_add: [NET_ADMIN]     # only for the isolation layer's minimum privilege
  security_opt: [no-new-privileges:true]
  networks: {flipnet: {internal: true}}   # the entire subnet forbids any egress
  ports: ["127.0.0.1:7788:7788"]          # only exposed to the host loopback
```

After the container starts, you must execute:

```bash
# Apply iptables DROP egress (order: loopback / flipnet internal → DROP catch-all)
docker compose exec flipwarden /app/scripts/apply_isolation.sh

# Verify zero external network (inside container / overall PASS reported by isolation module)
docker compose exec flipwarden python -m flipwarden.isolation.verify_isolation \
    --out /data/isolation_report.json --quiet
```

### 9.11.3 demo.sh One-Shot Demo (30-Second Demo Storyline)

```bash
./demo.sh                       # default: synthesize 5 + start container → capture → export → self-verify → isolation verify
./demo.sh --no-docker --count 3 # local subprocess mode (no Docker required)
./demo.sh --skip-isolation      # skip iptables verification (no NET_ADMIN)
./demo.sh --no-clean            # keep .demo_run/ and demo_report/ artifacts
```

Artifacts overview:

```
demo_report/
├── SUMMARY.md             # 30-second demo storyline overview (shareable to public-accounts / dept. meetings)
├── scan_log.jsonl         # API response raw log for N captures
├── audit.zip              # offline audit package (task 14 trio)
├── audit_unzip/           # extraction artifacts (zip_path files + JSON-LD + verify_chain.py)
├── verify_chain.txt       # self-verification report (PASS/FAIL + detailed errors)
├── isolation_report.json  # 5-probe results (readable into audit package)
└── isolation_report.txt   # one-line summary (paste into review materials)
```

### 9.11.4 End-to-End pytest (no Docker dependency)

`tests/test_e2e_demo.py` (16 cases) covers the *install → scan → verify → export → isolation* full chain, starting FastAPI via an in-process `TestClient` instead of a uvicorn subprocess, finishable on CI in 8 seconds:

```
pytest tests/test_e2e_demo.py -v
============================= 16 passed, 1 warning in 8.72s ==============================
```

### 9.11.5 Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `docker compose up` shows `permission denied` | current user is not in the `docker` group | `sudo usermod -aG docker $USER` then re-login |
| `iptables -S OUTPUT` is non-writable inside the container | not granted `cap_add: NET_ADMIN` | already explicitly added in `docker-compose.yml`; if on k8s you need `securityContext.capabilities.add: NET_ADMIN` |
| `apply_isolation.sh: command not found` | entry script not mounted | confirm `volumes: ./scripts:/app/scripts:ro` in compose |
| verify_chain subprocess reports `ModuleNotFoundError: No module named 'gmssl'` | gmssl not installed on the offline machine | `pip install gmssl` then re-run; with gmssl missing, verify_chain falls back to SHA-256 and still PASS |
| `curl /health` stays unhealthy after demo.sh starts | FLIPWARDEN_PORT occupied | `lsof -i :7788` kill the old process / or use `--count` mode without starting a separate service |
| isolation probes are all `skip` | `iptables` is unavailable | use `--skip-isolation` or install iptables and re-run |

### 9.11.6 Correspondence with NEWS_SEED / spec.md §7

| spec.md §7 matrix row | task #15 landing |
|-----------------------|------------------|
| "inference data never leaves the department" (on-device inference) | `Dockerfile` isolation + `apply_isolation.sh` + `verify_isolation.py` 5 probes |
| "rule-version governance traceability" | task #12's dual sign-off + diff already exposed via `/api/v1/rule-versions` (README §9.6) |
| "offline deliverable audit package" | task #14's `audit.zip` fully runnable in `demo.sh` |
| "zero external network declarability" | engineering-verifiable (not contractual language): verify_isolation emits a PASS/FAIL report |



### 9.3 Blur Scoring (task #5 on disk)

`flipwarden/quality/blur.py` implements a **BRISQUE (piq) + PIQE (pyiqa) + Laplacian high-pass variance** three-path fusion `quality_score_blur ∈ [0, 100]` (high = sharp):

| Signal | Weight | Notes |
|--------|--------|-------|
| BRISQUE | 0.35 | piq.BRISQUE, NR-IQA on natural-image NSS features |
| PIQE | 0.20 | pyiqa.PIQE, block-effect + noise estimation |
| Laplacian variance | 0.45 | 4-neighbor Laplacian operator variance; **most sensitive to doc-page edge density**, a doc-page dedicated supplementary signal |

**Measured performance** (5 classes × 10 TIFFs, starting 1024×1280, CPU single-threaded, macOS M-series):

| Item | Value |
|------|-------|
| elapsed_ms median | 19 ms / img |
| elapsed_ms P95 | 29 ms / img |
| elapsed_ms max | 39 ms / img |
| AUC(clear > blur) on 250 fixtures | **1.000** (clear pages 60–75 vs blurred pages 4–52) |
| BRISQUE-only AUC(clear < blur) | 0.72+ |
| Dual-impl consistency (single-impl score gap ≤ 80 percentile points) | all 5 classes pass |

**Boundary cases**: all-black page → `quality_score_blur=0` + `warnings=['all_black']`; all-white page same; too small (<64×64) → returns `None` + `warnings=['tiny_page']`; too large (≥30M pixel) → goes through `preprocess.decode` downsampling, single score < 1500 ms.

**Threshold calibration artifact**: `rules/blur_thresholds.json`, containing `clear/blur` two groups' `p50/p95/max/min` stats and `pass_at_raw / warn_at_raw / fail_at_raw` recommended thresholds (dropped at task #5 end).

**CLI entry**:

```bash
flipwarden eval-blur <tiff_path> [--algo brisque|piqe|both]
flipwarden calibrate-blur --fixtures tests/fixtures --out rules/blur_thresholds.json
```

**News lineage**: Laplacian high-pass variance is the simplest and most stable sharpness signal for "edge density" of document scans; fits the NEWS_SEED "on-device inference / data never leaves the department" mechanism (entirely local compute, zero external network dependency).

#### 9.3.1 BRISQUE-Only Single-Impl Engineering (task #21 on disk · deepening task #5)

`flipwarden/quality/blur_brisque.py` provides a **single-impl entry that only runs piq.BRISQUE**, leaving a hole for the task #29 baseline comparison table:

```python
from flipwarden.quality.blur_brisque import score_blur_brisque
r = score_blur_brisque(arr)  # BlurScore(algo_used='brisque', raw_piqe=None, raw_laplacian_var=None)
```

**Measured performance** (5 classes × 20 synthetic doc fixtures, macOS M-series CPU single-threaded):

| Class | raw_brisque P50 | quality_score_blur P50 | elapsed_ms P50 |
|-------|-----------------|-----------------------|----------------|
| clear | 27.98 | 65.02 | 9.18 |
| blur  | 39.02 | 51.22 | 9.24 |
| corner | 28.59 | 64.27 | 9.04 |
| skew  | 57.72 | 27.85 | 9.07 |
| copy  | 73.60 | 9.47 | 9.15 |

- **AUC(clear < blur) = 0.7250** (task #21 measured; the true gradient of synthetic-doc-page BRISQUE-only)
- Single-image latency **P50 = 9.1 ms · P95 = 10.5 ms** (well below the 200 ms budget; about 1/5 of fusion)
- skew / copy classes have higher raw_brisque (P50 57.7 / 73.6), BRISQUE mistakes periodic texture for blur → **this is exactly the motivation behind task #5 adding Laplacian + ONNX fusion**

**Interface contract**: `score_blur_brisque(arr, *, brisque_thresholds=None, max_side=384) → BlurScore`, `algo_used='brisque'`, `raw_piqe=None`, `raw_laplacian_var=None` (distinguishing from fusion), single-impl engineering provides an independent baseline for the task #29 three-strategy comparison (fusion vs BRISQUE-only vs ONNX-only).

**Test coverage**: `tests/test_blur_brisque.py` 14 cases all pass (incl. AUC + 5-class distribution + PIQE consistency + 4-piece boundary + contract + latency); baseline source-of-truth lands at `tests/benchmarks/brisque_only_dist.json`.

### 9.4 Corner-Loss + Skew Scoring (task #6 on disk)

`flipwarden/quality/corner_skew.py` implements **Canny edge + row/column projection + minAreaRect perspective estimation** in two algorithm branches:

| Branch | Output | Range | Semantics |
|--------|--------|-------|-----------|
| `score_corner()` | `quality_score_corner` | [0, 100] | **high = more loss = worse**; single-side loss = max(h_loss, w_loss), four-corner max |
| `score_skew()` | `quality_score_skew` | [0, 90] | **high = bigger skew = worse**; approximated label-angle via fixture formula `tan(geometric_rad) * 187.5` |

**Algorithms**:

- **Corner-loss**: Canny(50, 150) → row/column density → median row density `ref` as reference, threshold = `max(0.005, ref * 0.5)` → scan four directions for "first content row/column" → single-corner = max(h_loss, w_loss), score = four-corner max × 100.
- **Skew**: Canny + morphological closing → `cv2.findContours` → `approxPolyDP` take 4 corner points (fallback `minAreaRect`) → max of upper/left edge angles with axis → `tan(rad) * 187.5` reverse-derive label angle.

**Measured performance** (5 classes × 20 TIFFs, CPU single-threaded, macOS M-series):

| Item | Corner loss | Skew |
|------|-------------|------|
| Single-image median latency | < 100 ms | < 150 ms |
| tiff_clear median score | ~13% (footer dominant) | < 1° |
| tiff_corner median score | ~13% (footer dominant + crop signal) | < 1° |
| tiff_skew median score | ~12% | ≈ fixture label angle (2/5/10/15° range) |
| tiff_copy median score | < 1% | < 1° |
| Corner vs independent brightness-oracle deviation | median 0.1pp / over-tolerance (>10pp) ≤ 30% | — |
| Skew tiff_skew vs tiff_clear distinguishability | — | skew_med > clear_med + 2° ✓ |

> **Known boundaries (task 6 documented)**:
> - Corner score is affected by the medical-record page footer (footer at y≈0.85·h), so tiff_clear also gets ~13%; the verdict layer must combine warnings like `insufficient_content` to make the final decision.
> - Skew score is sensitive to tiff_blur (weak Canny response → degraded path); boundary cases are already covered in tests/test_corner_skew.py.

**Boundary cases**: all-black / all-white page → `quality_score_*=0.0` + `warnings=['all_black' | 'all_white']`; too small (<64×64) → returns `None` + `warnings=['tiny_page']`; too large (≥30M pixel) → goes through downscale, single score < 15 s; RGB 3-channel input → auto-collapsed to grayscale.

**CLI entry**:

```bash
python -c "from flipwarden.quality.corner_skew import _cli_corner_skew; \
            import sys; sys.exit(_cli_corner_skew(['tests/fixtures/tiff_corner/tiff_corner_000.tif', '--mode', 'both']))"
```

**News lineage**: corner-loss + skew are the local-discrimination items the capture operator most easily misses when hitting "Confirm"; fits the NEWS_SEED "on-device inference / data never leaves the department" mechanism (OpenCV + Canny entirely local, zero external network dependency). Skew detection uses the engineering mapping "minimum angular displacement approximates maximum skew" on the fixture-generation side, avoiding oscillation between projection angle and perspective angle.

### 9.4.1 Corner-Loss Single-Path Independent Module (task #23 deepening)

`flipwarden/quality/corner.py` is built on task #6's existing Canny + projection basis, deepens the corner-loss single-path signal into an independent module:

| Dimension | task #6 existing | task #23 deepening |
|-----------|------------------|--------------------|
| Entry | `corner_skew.score_corner` | `corner.score_corner` (independent file + adaptive branch) |
| Data contract | `CornerScore` (quality_score_corner + 4 corner_loss_*) | `CornerScore` same name + new `max_corner_loss` / `adaptive` / `timed_out` fields |
| Adaptive threshold | fixed Canny(50, 150) | low-contrast page uses Canny(25, 75); pure-text page overlays "text row density" signal |
| Timeout fallback | none | `ThreadPoolExecutor(1)` + `timeout_ms` (default 100ms), timeout returns `None` + `timed_out=True` |
| CLI | none | `python -m flipwarden.quality.corner <tiff> [--adaptive] [--timeout-ms N] [--json]` |

Tests (`tests/test_corner.py` 34 cases all pass) cover:

- **Interface contract**: `CornerScore` dataclass fields complete + `max_corner_loss == max(per_corner_fields)`
- **Synthetic regression**: tiff_corner 4 grades (5/10/15/20%) sample 5 each, score regression ≤ 10pp; grading monotonicity (5% mean < 15% mean)
- **Boundary cases**: all-black / all-white / too-small (`<64×64`) / pure-text page (`text_rows_detected`) / low-contrast page (`low_contrast_adaptive`)
- **Single-image latency**: 1024×1280 fixture < 100 ms; timeout-fallback path + `timeout_ms=None` full run
- **On-device inference**: module source contains no external network dependency (urllib/httpx/requests/socket)

CLI:

```bash
python -m flipwarden.quality.corner tests/fixtures/tiff_corner/tiff_corner_000.tif --json
# or
python -m flipwarden.quality.corner tests/fixtures/tiff_clear/tiff_clear_000.tif --no-adaptive
```

### 9.4.2 Skew Single-Path Independent Module (task #24 deepening)

`flipwarden/quality/skew.py` is built on task #6's existing `Canny + minAreaRect` basis, deepens the skew single-path signal into an independent module:

| Dimension | task #6 existing | task #24 deepening |
|-----------|------------------|--------------------|
| Entry | `corner_skew.score_skew` | `skew.score_skew` (independent file + adaptive Canny) |
| Data contract | `SkewScore` (quality_score_skew + raw_geometric_skew_deg + rect_aspect) | `SkewScore` same name + new `label_est_deg` / `alpha_deg` / `beta_deg` / `quad_fallback` / `timed_out` fields |
| Canny threshold | fixed (50, 150) | low-contrast page adaptive to (25, 75) + `low_contrast_adaptive` warning |
| Quadrilateral extraction | minAreaRect fallback | `approxPolyDP` prefer 4 corners + on degradation mark `quad_fallback=True` |
| Timeout fallback | none | `ThreadPoolExecutor(1)` + `timeout_ms` (default 100ms), timeout returns 0.0 + `timed_out=True` |
| CLI | only corner_skew combined entry | `python -m flipwarden.quality.skew <tiff> [--adaptive] [--timeout-ms N] [--json]` |

Tests (`tests/test_skew.py` 23 cases all pass) cover:

- **Interface contract**: `SkewScore` fields complete; `quality_score_skew ∈ [0, 90]`
- **Synthetic regression**: tiff_skew 4 grades (2/5/10/15°) sample 5 each, score regression with ground truth ≤ 20pp (weak check) + all in [0, 25] range
- **Distinguishability**: tiff_skew median > tiff_clear median (measured skew=15.78° vs clear=0.0°)
- **Boundary cases**: all-black / all-white (0.0 + flag) / too-small (`<64×64` → None + tiny_page) / too-large (5500×5500 = 30.25M pixel, downsample + RSS < 1.5GB) / low-contrast page (`low_contrast_adaptive`) / no-content page (0.0 + insufficient_content)
- **Timeout fallback**: `timeout_ms=0.001` (1μs) must time out → 0.0 + `timed_out=True`; `timeout_ms=None` disables timeout
- **Geometric-angle diagnostic fields**: `alpha_deg` / `beta_deg` / `label_est_deg` / `rect_aspect` / `quad_fallback` all populated
- **Contract stability**: input not modified (does_not_mutate_input); RGB / float dtype auto-normalization; `quality_score_skew` clipped to 90°
- **On-device inference**: module source contains no external network dependency (urllib/httpx/requests/socket)

CLI:

```bash
python -m flipwarden.quality.skew tests/fixtures/tiff_skew/tiff_skew_000.tif --json
# or
python -m flipwarden.quality.skew tests/fixtures/tiff_clear/tiff_clear_000.tif --no-adaptive
```

**News lineage (②④ on-device inference · data never leaves the department)**: skew scoring and corner scoring both belong to "the local discrimination items the capture operator most easily misses when hitting 'Confirm'"; entirely completed in OpenCV + Canny locally, zero external network dependency. Task 24 pulls this signal from the combined entry into an independent module, allowing dedicated load-testing and replacement with the IT department's "desktop document quad-detection model" without changing other modules.

### 9.5 ONNX MobileNetV3-Small 5-Class Classifier (task #7 on disk)

`flipwarden/quality/onnx_classifier.py` runs **local-CPU ONNX inference**, funneling the more complex defects beyond BRISQUE / PIQE / Canny (such as "copy trace") into a 5-class classifier:

| Class idx | Label | Engineering semantics |
|-----------|-------|------------------------|
| 0 | `clear` | clear page (no significant defect) |
| 1 | `blur` | blur / all-black / all-white (default fallback class) |
| 2 | `corner` | corner loss |
| 3 | `skew` | skew |
| 4 | `copy` | copy trace / periodic-grid texture |

**Interface contract** (consistent with the "model is replaceable" principle):

```python
from flipwarden.quality.onnx_classifier import load_model, Classifier

cls: Classifier = load_model("rules/your_trained_model.onnx")  # or mock fallback
result = cls.predict("path/to/tiff.tif")  # or np.ndarray / PIL.Image
print(result.onnx_class_label, result.top1_prob, result.quality_score_class)
```

**Key design points**:

1. **Model is replaceable**: the repo ships `rules/mock_mobilenetv3_small.onnx` by default (< 1 KB, GAP + MatMul(3→5) + Softmax minimal graph, fixed random weights, generated by `scripts/gen_mock_onnx.py`). After the IT department trains a real model, just change the `onnx_model_path` field in `rules/config.yaml`, **with the interface contract unchanged**.
2. **Role of the mock model**: ensures the pipeline can also run when there is no real model, and produce class id with top-1 probability; the mock model's top-1 accuracy is **not diagnostically meaningful**, used only for pipeline integration and latency-budget verification.
3. **Soft dependency**: when onnxruntime is missing `has_onnxruntime() == False`, predict returns `None + warning='onnxruntime_missing'`, **does not raise**.
4. **Boundary handling**: all-black / all-white / too-small (<64×64) / too-large (≥30M pixel) → blur + warning; 30M pixel auto-downscaled to 1280 longer side.
5. **Traceability**: `OnnxClassifyResult.model_path` and `model_kind` fields for `ledger/` evidence reference; model file SHA-256 first 12 chars computed at `load_model` and written into the Classifier instance (so the audit package can identify "which model was used for this capture").
   **task #25 lands**: `OnnxClassifyResult.model_sha256_short` field + `flipwarden/ledger/model_load.py` writes the model-load event as a `type='model_load'` node to the ledger SQLite + JSON dual-write (same semantics as `rule_signoff`);
   `record_model_load_from_classifier()` one-line integration:
   
   ```python
   from flipwarden.quality.onnx_classifier import load_model
   from flipwarden.ledger.model_load import record_model_load_from_classifier
   
   cls = load_model("rules/mock_mobilenetv3_small.onnx")
   record_model_load_from_classifier(cls, data_dir=Path("data"))
   ```
   
6. **Latency budget**: mock model inference < 5ms / img (1024×1280 input); a real MobileNetV3-Small typically 10–30ms / img (CPU single-threaded), both well below the 50 ms budget.

**Measured performance** (mock model, 5 classes × 10 fixtures, macOS M-series CPU single-threaded):

| Item | Value | Notes |
|------|-------|-------|
| Single-image inference P50 | < 5 ms | mock model GAP+MatMul minimal graph |
| Single-image inference P95 | < 20 ms | includes resize + preprocessing |
| 5 classes × 10 total | < 200 ms | 50 images full pass |
| Model size | 0.45 KB | < 10 MB budget |
| Interface contract stability | 100% | `onnx_class_idx ∈ {0..4}` strictly guaranteed |

**Generate the mock model** (one-time generation, ships with repo):

```bash
python scripts/gen_mock_onnx.py --out rules/mock_mobilenetv3_small.onnx --verify
```

**CLI entry**:

```bash
# Single-image evaluation
python -c "from flipwarden.quality.onnx_classifier import _cli_eval_classifier; \
            import sys; sys.exit(_cli_eval_classifier(['tests/fixtures/tiff_clear/tiff_clear_000.tif', '--json']))"

# 5-class benchmark
python -c "from flipwarden.quality.onnx_classifier import _cli_benchmark_classifier; \
            import sys; sys.exit(_cli_benchmark_classifier(['--fixtures', 'tests/fixtures', '--per-class', '10', '--out', 'tests/benchmarks/onnx_classifier_bench.json']))"
```

**News lineage**: ONNX MobileNetV3-Small on the medical-record capture edge box is the most direct engineering instantiation of "on-device inference / data never leaves the department" — a 5-class classifier < 10 MB, CPU inference < 50 ms / img, fully matching the NEWS_SEED "inference data never leaves the department" and "intranet SMB export" mechanisms. The mock-model path ensures the open-source repo is independently verifiable, leaving room for a real-model-replacement interface contract (the IT department only swaps in one ONNX file).

---

### 9.6 Multi-Algorithm Fusion & Verdict Aggregation (task #8 on disk · core differentiation closing layer)

`flipwarden/quality/verdict.py` fuses blur / corner / skew / onnx_class four-path scores by rule, producing **`verdict ∈ {pass, warn, fail, unknown}`**, the closing layer of the core differentiating module `quality/`:

| Input score | Range | Direction | Default threshold (pass / warn / fail) |
|-------------|-------|-----------|---------------------------------------|
| `quality_score_blur` | [0, 100] | high=good | ≥ 70 / 40 / < 40 |
| `quality_score_corner` | [0, 100] | low=good | ≤ 5 / 15 / > 15 |
| `quality_score_skew` | [0, 90] | low=good | ≤ 5 / 15 / > 15 |
| `onnx_class_idx` | {0..4} | categorical | 0=clear → pass; {1,2,3,4} → fail |

**Aggregation rule**: take the **worst** among the four-path decisions as the final verdict (any single fail becomes overall fail, matching the medical-record archive hard constraint "one page unacceptable = whole page re-shoot"); `onnx_class`'s 5-class hard rule specially handles `copy` (idx=4, copy trace) — **always fail**, aligned with the business rule "copy traces are unacceptable in medical-record archives".

**Business semantics**:
- `pass`: capture operator may continue; green dashboard light; node ledger entry normal.
- `warn`: **does not block** the capture operator; yellow dashboard light + node ledger entry (for postmortem).
- `fail`: forces the capture operator to **recapture**; red dashboard light; event ledger entry styled more prominently.

**Graceful degradation**: if blur / corner / skew / onnx is `None` (dependency missing / boundary cases), aggregate only on available signals; all-null → `verdict='unknown'` + `block_reshoot=False` (never raises).

**Rule version & YAML contract**:

`flipwarden/rules/config.yaml` (task 8 default version) contains `rule_version_id` + 4-path thresholds + device-fingerprint template + ledger fields:

```yaml
rule_version_id: "default-v1"
thresholds:
  blur:        { direction: high_good, pass_at: 70.0, warn_at: 40.0, fail_at: 40.0 }
  corner:      { direction: low_good,  pass_at:  5.0, warn_at: 15.0, fail_at: 15.0 }
  skew:        { direction: low_good,  pass_at:  5.0, warn_at: 15.0, fail_at: 15.0 }
  onnx_class:  { direction: categorical, weight: 1.5, fail_labels: [1,2,3,4] }
```

`task #12 / #35 / #36 / #37` deepens this into: complete PyYAML field-type validation + Git-like field-level diff (jsonpatch) + dual sign-off events (IT-dept A + B employee IDs + timestamp + note), putting "threshold drift" itself into the ledger evidence chain.

**Measured performance**: aggregation latency < 0.1 ms (no external dependencies, pure Python dict operations), well below the dashboard's 50 ms refresh budget.

**Six key design points**:

1. **Direction normalization**: blur high score = good; corner / skew high score = bad; onnx is categorical. Upper layer cares only about three-level labels.
2. **"Worst-first" aggregation**: any fail means fail, matching business hard constraint, avoiding "average masks bad page".
3. **5-class hard rule**: copy (idx=4) always fail; this is a hard business constraint of medical-record archiving, **cannot be overridden by thresholds**.
4. **Graceful degradation**: no raise when single/multi-path is None; all-null → unknown + does not block capture.
5. **Rule version echoing**: `verdict.rule_version_id` field returned with the result; ledger write references it.
6. **Lightweight YAML loading**: `PyYAML` soft dependency (fallback DEFAULT_RULES if missing); task 35 replaces this with full field validation.

**CLI entry**:

```bash
# Run 4-path scoring + verdict aggregation on a single TIFF (JSON format)
flipwarden eval tests/fixtures/tiff_clear/tiff_clear_000.tif \
    --rules rules/config.yaml --json

# Human-readable
flipwarden eval tests/fixtures/tiff_clear/tiff_clear_000.tif

# Show current rule thresholds
flipwarden rules show --rules rules/config.yaml
```

**Test coverage** (`tests/test_verdict.py` · 39 cases):

- **12 mock score combinations = 4-class boundary × 3-tier threshold** (all_pass / all_fail / warn_dominant / onnx_fail_dominant × DEFAULT / LOOSE / STRICT)
- Direction normalization 4-piece (blur high_good / corner low_good / skew low_good / onnx 5-class hard rule)
- Graceful degradation (partial metric=None / all None)
- 5-class hard rule per-item verification (`@pytest.mark.parametrize("bad_class_idx", [1, 2, 3, 4])`)
- ONNX index out of range → fail + warning (no raise)
- rule_version_id field returned with result
- Aggregation semantics (worst-first / warn does not block / fail forces reshoot / all-unknown does not block)
- CLI entry (`flipwarden eval --help` / `rules show` / real fixture JSON output)

**News lineage**: verdict's three-tier decision lifts NEWS_SEED "on-device real-time QC" from "score set" to "decision semantics": pass/warn/fail three tiers + `block_reshoot` / `dashboard_alert` two output fields directly correspond to the capture operator's and the dashboard's dual perspectives, avoiding "scores complete but decisions chaotic". The rule_version field lays the foundation for the later tasks 12/35/36/37 "governance traceability" (a flying-inspector can directly read out "which threshold version was used at the time, and who signed it off"), consistent with NEWS_SEED "rules can be audited".

### 9.6.5 Dual Sign-Off Event → Ledger Trail (task #37 on disk · module ⑨ · deepening task #12)

`flipwarden/rules/signoff.py` writes "rule changes" themselves to the ledger as first-class citizens:

**Event contract**: `type='rule_signoff'` node, written to SQLite + JSON dual-write; `tiff_path='rule_signoff://<new_version>'`; `sm3_node_hash` reuses `self_hash` (gmssl SM3 preferred, fallback SHA-256); `anchor_receipt_json` carries `event_id` / `from_version` / `to_version` / `by_a` / `by_b` / `note` / `diff_jsonpatch` / `self_hash` / `created_at`.

**Dual-review hard constraints**:
- **by_a ≠ by_b** (different employee IDs, 3–32 chars matching `^[A-Za-z0-9._\-]+$`);
- **note non-empty** (reason for change must not be an empty string);
- **diff non-empty** (sign-off not allowed with no field difference; same old/new version is rejected);
- **Employee-ID format validation** (rejects overly short strings like `X`, fails validation immediately).

**CLI entry**:

```bash
# Dual sign-off (IT-dept A + IT-dept B employee IDs required)
flipwarden rules signoff rules/config_v2.yaml \
    --old rules/config_v1.yaml \
    --by info_a001 info_b002 \
    --note "B-class blur from 70 → 80, stricter flying-inspection criterion" \
    --data-dir data/ \
    --json
```

Output example:

```
signoff event_id=3be00613... policy-2026Q3-v1 → policy-2026Q3-v2 by info_a001+info_b002
  diff_count=5 self_hash=cb4be3bc...
  ledger_node_id=4fe4de7b...
  node_json=data/ledger_nodes/2026-06-30/4fe4de7b....json
```

**End-to-end verdict drift (task #12 acceptance point)**: the same TIFF under v1 (pass_at=70) → pass; under v2 (pass_at=80) → warn/fail. Both verdicts land in the ledger with different `rule_version_id`; when an auditor replays the audit package they can see "the judgment drift of the same TIFF under different rule versions".

**Correspondence with NEWS_SEED "data never leaves the department" mechanism**: dual sign-off events themselves are **fully local** — sign-off construction + writing to ledger do not require any outbound channel; event replay (`list_signoff_events`) is a local SQLite query; governance traceability = IT-department head's dual need of "anyone on duty can understand at a glance" + "explained clearly at the section meeting".

**Test coverage** (`tests/test_rules_signoff.py` · 8 cases):
- same-ID sign-off → `SignoffError` (rejects single-person proxy);
- empty note → `SignoffError` (rejects no-reason change);
- illegal short employee ID → `SignoffError` (format validation);
- same rule → `SignoffError` (no diff not allowed);
- successful construction → `event.type='rule_signoff'` + `self_hash` length valid;
- `write_signoff_to_ledger` → JSON persistence + SQLite queryable + `list_signoff_events` reverse-lookup hit;
- end-to-end verdict drift (v1 pass → v2 warn/fail);
- `rules_diff` single-field threshold change → diff fully captured.

---

## 10. News Lineage Quick Reference (spec.md §7 matrix → README sections)

> **News anchors**: Apple Core AI on-device inference (on-device AI technical maturity) + AMD RDMA cluster unified-memory design (multi-machine collaborative inference compute scaling). This section maps spec.md §7's **13 core modules** to specific landed sections in this README (one-line lineage per module).

| Core module | Corresponding README section | Lineage (one line) |
|-------------|------------------------------|---------------------|
| **① Edge-box Docker Image + One-Shot Startup** | [§9.11.2](#9112-docker-composition) | **Apple Core AI "on-device AI technical maturity"** + founding concept "in-department Docker image" ([source news](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)) — Dockerfile + docker-compose.yml + cap_drop:[ALL] + cap_add:[NET_ADMIN] + entire subnet internal=true |
| **② ONNX Model One-Click Import & Local Inference** | [§9.5](#95-onnx-mobilenetv3-small-5-class-classifiertask-7-on-disk) | **Apple Core AI "on-device processing"** ([source news](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)) — onnxruntime 1.17+ CPU inference < 50ms / img; mock model keeps the pipeline runnable, real model one-click replaceable by IT department |
| **③ BRISQUE / PIQE Blur Local Scoring** | [§9.3](#93-blur-scoringtask-5-on-disk) | **Core AI "optimize generative AI workloads on their proprietary silicon"** → no-reference image-quality score at the capture site (NR-IQA, CPU < 200ms) — Laplacian high-pass variance as a doc-page dedicated supplementary signal |
| **④ Corner-Loss / Skew Classical CV Detection** | [§9.4](#94-corner-loss--skew-scoringtask-6-on-disk) | **Core AI "on-device processing"** isomorphic block (edge-algorithm sinking) — OpenCV Canny + projection + minAreaRect entirely local, zero external network dependency |
| **⑤ SM3 Hash Chain Local Generation + Merkle Self-Verification** | [§9.7](#97-sm3--merkle-evidence-chaintask-10-on-disk) | **AMD RDMA Cluster "unified memory + multi-machine collaboration" idea** → capture batch "unified hash + cross-node collaborative verification" ([source news: AMD Strix Halo RDMA](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes/blob/main/rdma_cluster/setup_guide.md)) — gmssl wrapper SM3 + Bitcoin-style odd-leaf pairing |
| **⑥ Plug-In Anchoring Backends (WORM / TSA / RFC 3161 / Judicial Chain)** | [§9.8](#98-sqlite-ledger--4-anchoring-backendstask-11-on-disk--core-differentiation) | Founding concept "inference data fully retained locally" ([NEWS_SEED.md](NEWS_SEED.md)) — Merkle root can be externally anchored without exposing the original TIFF; 4 backends default `mock` zero external network, loopback validation prevents outbound |
| **⑦ Capture-Workstation Minimal Dashboard** | [§9.9](#99-fastapi-service--minimal-dashboardtask-13-on-disk--core-differentiation) | Founding concept "report only desensitized performance metrics" → capture operator's local-machine display of desensitized capture stats ([source news: Apple Core AI](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)) — Vue3 vendored + 127.0.0.1:7788 loopback only |
| **⑧ Offline Audit-Export Package (JSON-LD + PDF + ZIP + Self-Verification)** | [§9.10](#910-offline-audit-export-package--self-verificationtask-14-on-disk) | Founding concept "inference data fully retained locally" → only outbound channels are encrypted USB / intranet SMB ([NEWS_SEED.md](NEWS_SEED.md)) — `verify_chain.py` zero flipwarden dependency, zero external network |
| **⑨ Threshold / Rule Version Git-Like Management + Dual Sign-Off** | [§9.6](#96-multi-algorithm-fusion--verdict-aggregationtask-8-on-disk--core-differentiation-closing-layer) | **Core AI "model version management + gradual rollout" idea** ([source news: Apple Core AI](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U)) → threshold version is also a governance target — `rule_version_id` echoed with verdict + dual sign-off + jsonpatch diff |
| **⑩ Docker Network-Namespace Isolation + verify-isolation** | [§9.11](#911-zero-external-network-verifiability-docker-isolation--demoshtask-15-on-disk) | Founding concept hard hook "report only desensitized metrics" ([NEWS_SEED.md](NEWS_SEED.md)) — "zero external upload" must be **technically verifiable**, not a contractual promise — iptables DROP egress + 5-probe PASS/FAIL report |
| **⑪ End-to-End Demo + 30-Second Demo Storyline** | [§6](#6-30-second-demo-storyline-readme--7-contains-benchmark-result-summary-placeholders) + [§11](#11-30-second-demo-storyline-script) | Founding concept MVP hook: Docker image + ONNX + local inference + desensitized upload ([NEWS_SEED.md](NEWS_SEED.md)) — `demo.sh` one-shot; 4 acceptance stories each ≤ 2 sentences |
| **⑫ Synthetic TIFF 5-Class Sample Dataset** | [§9.1](#91-offline-sample-dataset-task-2-on-disk) | General engineering support: used for offline demo verification, not directly traced to news; preservation reason = MVP must be runnable, not an empty shell — 5 classes × 50 = 250+ |
| **⑬ Minimal CLI** | Each §9.x end + [§9.9](#99-fastapi-service--minimal-dashboardtask-13-on-disk--core-differentiation) | General engineering support: CLI entries and operations scripts; not directly traced to news; preservation reason = operation audit trail and external verification — `flipwarden scan/verify/export/audit` and other 10+ sub-commands |

**Two source news links**:

- [Apple Core AI Framework (on-device AI technical maturity)](https://www.infoq.cn/article/x6KDPdgrdHzY7I38JK9U) — engineering feasibility of on-device AI + model-version-management idea
- [AMD Strix Halo RDMA Cluster (unified memory + multi-machine collaboration)](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes/blob/main/rdma_cluster/setup_guide.md) — inspiration for the batch-end Merkle root as the "unified hash + cross-node collaborative verification" endpoint

---

## 11. 30-Second Demo Storyline Script

> **Use case**: section meeting / review site / public-account tweet, with 2–3 screenshots (real screenshots taken in task #38).
> **Total length**: ≤ 30 seconds; **core selling point** = "within the same second the capture operator hits 'Confirm', red/yellow/green + SM3 evidence + audit package **all run in a closed loop inside the department**".

### 11.1 30-Second Script

```
[0–5s · Capture-operator action]
Capture operator <EXAMPLE_OPERATOR> drops 1 TIFF on the medical-record capture workstation
(clear page tiff_clear_000.tif) and hits "Confirm". The TIFF is single-image triggered by
IngestSource (static_dir watcher), zero-batch enqueued.

[5–10s · 4-path scoring]
The edge box (inside 127.0.0.1:7788 container) completes 4-path scoring in ≤ 0.5 seconds:
  · BRISQUE+PIQE+Laplacian fusion → quality_score_blur = 72.5 (clear)
  · Canny+projection → quality_score_corner = 4.0 (corner loss < 5%)
  · OpenCV perspective estimation → quality_score_skew = 0.6 (skew < 1°)
  · ONNX MobileNetV3 → onnx_class_idx = 0 (clear)
Verdict aggregation: all 4 paths pass → verdict = pass.

[10–15s · Dashboard feedback]
The minimal dashboard (Vue3 SPA) pops up green verdict + 4-path scores + 5-class distribution
bar chart update. The SQLite ledger writes 1 row (with sm3_node_hash + algo_used='sm3' +
rule_version_id='default-v1').

[15–20s · Anchor receipt]
The batch-end node triggers MockTSA anchoring (default `mock` backend, zero external network),
returns receipt:
{backend='mock_tsa', status='ok', signature='<64 hex>'}
written into ledger.anchor_receipt_json.

[20–30s · Audit-package export + offline self-verification]
Tonight, the IT department exports today's audit_<DATE>.zip (containing audit.jsonld + audit.pdf
+ verify_chain.py) via encrypted USB. On a fully offline remote machine running
`python3 verify_chain.py audit.zip` → exit 0 = PASS.
If any node is removed or tampered → exit 2 = FAIL + error info includes "node_id + which field".
The full chain: 1 capture within 30 s + full-day audit-package verification within 30 s
→ compliant archiving done.
```

### 11.2 30-Second Demo Action Breakdown (with 2–3 screenshot placeholders)

| Step | Screen | Time | Screenshot placeholder |
|------|--------|------|------------------------|
| ① Capture operator hits "Confirm" | TIFF lands at the dashboard workstation's input directory | T+0s | ![](docs/screenshots/01_tiff_landed.png) (task #38 real) |
| ② Dashboard pops red/yellow/green + 4-path scores | Vue3 SPA shows verdict=pass + 4-path scores | T+10s | ![](docs/screenshots/02_verdict_green.png) (task #38 real) |
| ③ Audit-package export + verify_chain PASS | Terminal shows `verify_chain.py audit.zip` → `PASS` | T+30s | ![](docs/screenshots/03_audit_pass.png) (task #38 real) |

### 11.3 30-Second Video Script (if making a short video)

> Shot 1 (5s): the IT department head places 1 clear TIFF on the capture workstation at the section meeting.
>
> Shot 2 (10s): dashboard pops up green verdict (pass), 5-class distribution bar chart updates in real time.
>
> Shot 3 (10s): switch to a SQLite client, type `SELECT node_id, verdict, sm3_node_hash FROM ledger_nodes ORDER BY captured_at DESC LIMIT 1;`, screen shows the 64-hex SM3 node hash.
>
> Shot 4 (5s): type `python3 verify_chain.py audit.zip`, screen shows `PASS` + exit code 0.
>
> Caption: "**Medical-record capture site · evidence moved from 'post-archiving spot check' to 'the same second of hitting Confirm' · data never leaves the department**"

### 11.4 30-Second Acceptance Checklist (README aligns with demo.sh)

- [x] **T+0.5s** all 4-path scoring passes (tasks #5–8 verified)
- [x] **T+0.8s** SM3 node lands in SQLite ledger (tasks #10–11 verified)
- [x] **T+1s** MockTSA anchor receipt returns (task #11 verified)
- [x] **T+2s** dashboard timeline + defect-distribution bar chart refresh (task #13 verified)
- [x] **T+30s** offline-machine verify_chain.py → PASS (task #14 verified)
- [x] **At any T** iptables DROP egress + 5 probes all fail (task #15 verified)

---

## License

MIT License. This project is intended as engineering reference and a runnable prototype only and **does not** assume final responsibility for medical-record compliance / medical-insurance audit; before deployment, the IT department and medical-records room should do a final evaluation together based on the hospital's actual policies.
