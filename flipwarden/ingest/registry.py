"""Ingest source registry — name-based factory over IngestSource subclasses.

Why a registry (and not just `cls(...)`)?
-----------------------------------------

The API / CLI / scan pipeline should not have to know which subclass
implements "static directory" or "eSCL mock".  When we want to flip a
deployment from watching a local folder to talking to a Brother MFP,
or when QA wants to swap implementations to test error paths, we want
to change one string (``--ingest=escl_mock``) and have the rest of the
code remain untouched.

The registry is therefore intentionally tiny:

- :func:`register` adds a name → subclass mapping (overwrites allowed
  for tests / dynamic re-config; safe to do before first :func:`get`).
- :func:`get` looks up a name and returns the **subclass** (not an
  instance), so callers stay in control of construction parameters.
- :func:`build` is a convenience factory: ``build(name, **kwargs)``
  returns a fresh instance — equivalent to ``get(name)(**kwargs)``.
- :func:`list_sources` returns the sorted registered names for CLI
  help and for tests asserting the default surface area.

Thread-safety: a single :class:`threading.RLock` guards the dict so
register / get / build / list_sources can race safely. The standard
motivations apply: a CLI ``--ingest <name>`` runs on the main thread
while the API may concurrently ``build`` from a FastAPI worker.

Validation: every registered class must be a concrete (or further-
abstract) subclass of :class:`flipwarden.ingest.base.IngestSource`. We
fail-fast at registration time so a typo in a downstream plugin module
does not silently produce a misconfigured source at scan time.

The registry is intentionally module-level, not a singleton class: the
simpler module API is friendlier for ``flipwarden.ingest.registry``
imports in user code, and there is no state to coordinate beyond the
name → class dict itself.
"""

from __future__ import annotations

import threading
from typing import Dict, List, Type

from .base import IngestSource


class IngestRegistryError(KeyError):
    """Raised when an unknown ingest source name is requested."""


class IngestRegistryTypeError(TypeError):
    """Raised when a non-IngestSource class is registered."""


_LOCK = threading.RLock()
_REGISTRY: Dict[str, Type[IngestSource]] = {}


def register(name: str, cls: Type[IngestSource], *, overwrite: bool = False) -> None:
    """Register an IngestSource subclass under ``name``.

    Parameters
    ----------
    name:
        Stable identifier (lowercase, no spaces).  Used by CLI / API
        to look the source up by string.
    cls:
        Subclass of :class:`IngestSource`. Must be a class — not an
        instance. Must inherit from :class:`IngestSource` directly or
        transitively.
    overwrite:
        If ``True``, allow replacing an existing registration. Default
        ``False`` — keeps plugins honest and prevents the accidental
        shadowing that comes from double imports.

    Raises
    ------
    IngestRegistryTypeError:
        ``cls`` is not a class, or does not subclass ``IngestSource``.
    ValueError:
        ``name`` is empty / has whitespace.
    """
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError(f"ingest registry name must be non-empty, no-whitespace string (got {name!r})")
    if not isinstance(cls, type):
        raise IngestRegistryTypeError(
            f"ingest registry entry must be a class, got instance: {cls!r}"
        )
    if not issubclass(cls, IngestSource):
        raise IngestRegistryTypeError(
            f"ingest registry entry must subclass IngestSource, got {cls!r}"
        )

    with _LOCK:
        if name in _REGISTRY and not overwrite:
            existing = _REGISTRY[name]
            if existing is not cls:
                raise IngestRegistryError(
                    f"ingest registry name {name!r} already registered to {existing.__name__}; "
                    f"use overwrite=True to replace"
                )
        _REGISTRY[name] = cls


def unregister(name: str) -> None:
    """Remove a registration. Missing names are ignored (idempotent).

    Provided mainly so tests can clean up after themselves without
    having to import internals.
    """
    with _LOCK:
        _REGISTRY.pop(name, None)


def get(name: str) -> Type[IngestSource]:
    """Return the registered subclass for ``name``.

    Raises
    ------
    IngestRegistryError:
        ``name`` is not registered.  The error message lists the known
        names so users can fix typos in one round trip.
    """
    with _LOCK:
        if name not in _REGISTRY:
            known = ", ".join(sorted(_REGISTRY)) or "<empty>"
            raise IngestRegistryError(
                f"unknown ingest source {name!r}; known: {known}"
            )
        return _REGISTRY[name]


def build(name: str, **kwargs) -> IngestSource:
    """Construct a fresh instance of the registered source ``name``.

    Equivalent to ``get(name)(**kwargs)``. ``kwargs`` are forwarded
    verbatim to the source constructor, so source-specific options
    (e.g. ``watch_dir=...`` for ``static_dir``, ``ingest_dir=...`` for
    ``escl_mock``) are supported without the registry needing to know
    about them.
    """
    return get(name)(**kwargs)


def list_sources() -> List[str]:
    """Return the sorted list of registered source names."""
    with _LOCK:
        return sorted(_REGISTRY)


def is_registered(name: str) -> bool:
    """Cheap membership check (does not raise)."""
    with _LOCK:
        return name in _REGISTRY


def clear() -> None:
    """Wipe the registry. Tests-only convenience; not exposed publicly."""
    with _LOCK:
        _REGISTRY.clear()


# ---- default registrations --------------------------------------------------
#
# We import the concrete sources here (rather than at module top of
# flipwarden.ingest.__init__) to avoid a circular import: base.py does
# not depend on its concrete subclasses, and the registry wants the
# concrete classes available but does not need to drive them.
#
# Importing the subclasses at module import time registers them, so
# user code only needs `from flipwarden.ingest.registry import build`
# (or use the convenience re-export from flipwarden.ingest).

def _register_defaults() -> None:
    """Idempotent default registrations. Safe to call multiple times."""
    # Imports inside the function so circular import / partial-init
    # surprises stay local.  If a subclass module fails to import for
    # an environment-specific reason (missing optional dep, etc.),
    # the registry still works for whatever else is available.
    try:
        from .static_dir import StaticDirSource

        register("static_dir", StaticDirSource)
    except ImportError:  # pragma: no cover - defensive
        pass

    try:
        from .escl_mock import EsclMockSource

        register("escl_mock", EsclMockSource)
    except ImportError:  # pragma: no cover - defensive
        pass


_register_defaults()