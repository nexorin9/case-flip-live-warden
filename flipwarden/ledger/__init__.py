"""Ledger layer: SM3 single-node hash + Merkle batch + SQLite + 4 anchor backends.

Public re-exports（Phase 3c / task 10–11 起逐任务追加）：

SM3 单节点哈希（task 10/30 深化）：
    NodeInput, NodeHashResult, compute_node_hash, compute_node_hash_from_mapping,
    canonical_payload, has_gmssl, ALGO_SM3, ALGO_SHA256, HEX_LEN

Merkle 树（task 10/31 深化）：
    Dir, MerkleStep, MerklePath, VerifyResult,
    compute_root, build_path, verify_chain, verify_chain_from_dicts

SQLite 本地账本（task 11/32 深化）：
    LedgerStore, LedgerNodeRecord, new_node_id, LEDGER_SCHEMA_VERSION, LEDGER_COLUMNS

4 种锚定后端（task 11/33/34 深化）：
    AnchorBackend, AnchorReceipt, AnchorError,
    LocalWORM, MockTSA, RFC3161TSA, JudicialChainMock,
    register, get, list_backends, build,
    MockRFC3161Server, MockJudicialServer,
    ANCHOR_STATUS_OK, ANCHOR_STATUS_FALLBACK, ANCHOR_STATUS_FAILED

CLI（task 32 落地 + task 33 深化）：
    _cli_ledger_list, _cli_ledger_integrity_check,
    _cli_ledger_dispatch, build_ledger_list_parser,
    _cli_anchor_dispatch, build_anchor_parser,
    _cli_anchor_list, _cli_anchor_show, _cli_anchor_test,
    _cli_anchor_resolve, _cli_anchor_build,
    force_default_anchor
"""
from .sm3 import (
    ALGO_CHOICES,
    ALGO_SHA256,
    ALGO_SM3,
    HEX_LEN,
    NodeHashResult,
    NodeInput,
    canonical_payload,
    compute_node_hash,
    compute_node_hash_from_mapping,
    has_gmssl,
)
from .merkle import (
    Dir,
    MerklePath,
    MerkleStep,
    VerifyResult,
    build_path,
    compute_root,
    verify_chain,
    verify_chain_from_dicts,
)
from .store import (
    LEDGER_COLUMNS,
    LEDGER_SCHEMA_VERSION,
    LedgerNodeRecord,
    LedgerStore,
    new_node_id,
)
from .anchor import (
    ANCHOR_BACKEND_JUDICIAL,
    ANCHOR_BACKEND_LOCALWORM,
    ANCHOR_BACKEND_MOCK,
    ANCHOR_BACKEND_MOCK_TSA,
    ANCHOR_BACKEND_NAMES,
    ANCHOR_BACKEND_RFC3161,
    ANCHOR_RECEIPT_SCHEMA_VERSION,
    ANCHOR_STATUS_FAILED,
    ANCHOR_STATUS_FALLBACK,
    ANCHOR_STATUS_OK,
    AnchorBackend,
    AnchorError,
    AnchorReceipt,
    JudicialChainMock,
    LocalWORM,
    MockJudicialServer,
    MockRFC3161Server,
    MockTSA,
    RFC3161TSA,
    build,
    get,
    list_backends,
    register,
)
from .model_load import (
    ModelLoadEvent,
    build_model_load_event,
    list_model_load_events,
    record_model_load_from_classifier,
    write_model_load_to_ledger,
)
from .cli import (
    _cli_ledger_dispatch,
    _cli_ledger_integrity_check,
    _cli_ledger_list,
    build_ledger_list_parser,
)
from .anchor_cli import (
    DEFAULT_JUDICIAL_ENDPOINT,
    DEFAULT_RFC3161_ENDPOINT,
    DEFAULT_TEST_NODE_COUNT,
    DEFAULT_TEST_ROOT,
    DEFAULT_TEST_TIMESTAMP,
    _cli_anchor_build,
    _cli_anchor_dispatch,
    _cli_anchor_list,
    _cli_anchor_resolve,
    _cli_anchor_show,
    _cli_anchor_test,
    build_anchor_parser,
    force_default_anchor,
)
from .anchor_events import (
    AnchorBackendSwitchEvent,
    build_anchor_switch_event,
    clear_active_backend,
    get_active_backend,
    list_anchor_switch_events,
    record_anchor_backend_switch,
    set_active_backend,
    write_anchor_switch_to_ledger,
)

__all__ = [
    # sm3
    "ALGO_CHOICES",
    "ALGO_SHA256",
    "ALGO_SM3",
    "HEX_LEN",
    "NodeHashResult",
    "NodeInput",
    "canonical_payload",
    "compute_node_hash",
    "compute_node_hash_from_mapping",
    "has_gmssl",
    # merkle
    "Dir",
    "MerklePath",
    "MerkleStep",
    "VerifyResult",
    "build_path",
    "compute_root",
    "verify_chain",
    "verify_chain_from_dicts",
    # store
    "LEDGER_COLUMNS",
    "LEDGER_SCHEMA_VERSION",
    "LedgerNodeRecord",
    "LedgerStore",
    "new_node_id",
    # anchor
    "ANCHOR_BACKEND_JUDICIAL",
    "ANCHOR_BACKEND_LOCALWORM",
    "ANCHOR_BACKEND_MOCK",
    "ANCHOR_BACKEND_MOCK_TSA",
    "ANCHOR_BACKEND_NAMES",
    "ANCHOR_BACKEND_RFC3161",
    "ANCHOR_RECEIPT_SCHEMA_VERSION",
    "ANCHOR_STATUS_FAILED",
    "ANCHOR_STATUS_FALLBACK",
    "ANCHOR_STATUS_OK",
    "AnchorBackend",
    "AnchorError",
    "AnchorReceipt",
    "JudicialChainMock",
    "LocalWORM",
    "MockJudicialServer",
    "MockRFC3161Server",
    "MockTSA",
    "RFC3161TSA",
    "build",
    "get",
    "list_backends",
    "register",
    # model_load (task 25 · ONNX 模型加载留痕)
    "ModelLoadEvent",
    "build_model_load_event",
    "write_model_load_to_ledger",
    "list_model_load_events",
    "record_model_load_from_classifier",
    # cli (task 32 · ledger list / integrity-check)
    "build_ledger_list_parser",
    "_cli_ledger_dispatch",
    "_cli_ledger_list",
    "_cli_ledger_integrity_check",
    # cli (task 33 · anchor list / show / test / resolve / build)
    "build_anchor_parser",
    "_cli_anchor_dispatch",
    "_cli_anchor_list",
    "_cli_anchor_show",
    "_cli_anchor_test",
    "_cli_anchor_resolve",
    "_cli_anchor_build",
    "force_default_anchor",
    "DEFAULT_TEST_ROOT",
    "DEFAULT_TEST_TIMESTAMP",
    "DEFAULT_TEST_NODE_COUNT",
    "DEFAULT_RFC3161_ENDPOINT",
    "DEFAULT_JUDICIAL_ENDPOINT",
    # anchor_events (task 34 · 锚定后端切换留痕)
    "AnchorBackendSwitchEvent",
    "build_anchor_switch_event",
    "record_anchor_backend_switch",
    "write_anchor_switch_to_ledger",
    "list_anchor_switch_events",
    "get_active_backend",
    "set_active_backend",
    "clear_active_backend",
]