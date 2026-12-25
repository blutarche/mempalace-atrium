from __future__ import annotations

import importlib.util
import sys
from types import ModuleType


def _refuse_to_embed(*args, **kwargs):
    raise RuntimeError("the mempalace 'embedding' extra is not installed")


# mempalace is an optional extra. Tests patch its embedding factory by name,
# which needs an importable module even when the extra is absent.
if importlib.util.find_spec("mempalace") is None:
    package = ModuleType("mempalace")
    embedding = ModuleType("mempalace.embedding")
    embedding.get_embedding_function = _refuse_to_embed
    package.embedding = embedding
    sys.modules["mempalace"] = package
    sys.modules["mempalace.embedding"] = embedding
