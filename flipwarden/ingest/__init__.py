"""Ingest layer: static_dir polling + eSCL protocol mock (127.0.0.1 only).

Public surface (re-exported here so callers can do
``from flipwarden.ingest import build, StaticDirSource, ...``):

- :class:`IngestEvent` — the lightweight envelope pushed to the callback.
- :class:`IngestSource` — the ABC every concrete source subclasses.
- :class:`StaticDirSource` — polling + optional watchdog directory watcher.
- :class:`EsclMockSource` — localhost-only HTTP/XML eSCL stub.
- :func:`register`, :func:`get`, :func:`build`, :func:`list_sources`,
  :func:`is_registered`, :func:`unregister` — registry surface.

Registry defaults are populated on import: ``static_dir`` and
``escl_mock`` are always available out of the box.
"""

from __future__ import annotations

from .base import Callback, IngestEvent, IngestSource
from .registry import (
    IngestRegistryError,
    IngestRegistryTypeError,
    build,
    get,
    is_registered,
    list_sources,
    register,
    unregister,
)

# Concrete sources are imported last so the registry module sees them
# first; importing them here also gives callers a stable surface.
from .escl_mock import EsclMockSource  # noqa: E402
from .static_dir import StaticDirSource  # noqa: E402

__all__ = [
    # base surface
    "IngestEvent",
    "IngestSource",
    "Callback",
    # concrete sources
    "StaticDirSource",
    "EsclMockSource",
    # registry surface
    "register",
    "get",
    "build",
    "list_sources",
    "is_registered",
    "unregister",
    "IngestRegistryError",
    "IngestRegistryTypeError",
]