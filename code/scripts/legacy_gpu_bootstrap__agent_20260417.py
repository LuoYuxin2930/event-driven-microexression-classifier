from __future__ import annotations

import collections
import collections.abc
import sys
from pathlib import Path


HTNET_ROOT = Path(r"C:\Users\win11\Desktop\evet_camera\code\HTNet")
LEGACY_SITE_PACKAGES = HTNET_ROOT / ".venv37" / "Lib" / "site-packages"
LEGACY_COLLECTIONS_NAMES = (
    "Mapping",
    "MutableMapping",
    "Sequence",
    "MutableSequence",
    "Set",
    "MutableSet",
    "Callable",
    "Iterable",
)


def patch_legacy_requests_collections() -> None:
    for name in LEGACY_COLLECTIONS_NAMES:
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))


def extend_legacy_site_packages() -> None:
    legacy_path = str(LEGACY_SITE_PACKAGES)
    if LEGACY_SITE_PACKAGES.exists() and legacy_path not in sys.path:
        sys.path.append(legacy_path)


def bootstrap() -> None:
    patch_legacy_requests_collections()
    extend_legacy_site_packages()


__all__ = [
    "HTNET_ROOT",
    "LEGACY_SITE_PACKAGES",
    "bootstrap",
    "extend_legacy_site_packages",
    "patch_legacy_requests_collections",
]
