from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
from collections.abc import Sequence


class QdrantTokenError(ValueError):
    pass


_COLLECTION_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,254}$")


def _encode_json(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(encoded).rstrip(b"=").decode("ascii")


def issue_collection_token(
    *,
    signing_key: str,
    subject: str,
    collections: Sequence[str],
    expires_at: int,
    access: str = "prw",
) -> str:
    """Issue a Qdrant HS256 JWT with collection-only access.

    The signing key remains Core-owned. Callers receive only the returned token.
    """
    if not signing_key:
        raise QdrantTokenError("signing key must not be empty")
    if not subject or any(character.isspace() for character in subject):
        raise QdrantTokenError("subject must be a nonempty, whitespace-free identifier")
    if access not in {"r", "rw", "prw"}:
        raise QdrantTokenError("access must be r, rw, or prw")
    if not isinstance(expires_at, int) or expires_at <= 0:
        raise QdrantTokenError("expiration must be a positive integer")
    if not collections:
        raise QdrantTokenError("at least one collection scope is required")
    if len(set(collections)) != len(collections):
        raise QdrantTokenError("collection scopes must be unique")
    if any(not _COLLECTION_NAME.fullmatch(collection) for collection in collections):
        raise QdrantTokenError("collection scope must use a safe Qdrant collection name")

    header = _encode_json({"alg": "HS256", "typ": "JWT"})
    payload = _encode_json(
        {
            "access": [
                {"access": access, "collection": collection}
                for collection in collections
            ],
            "exp": expires_at,
            "sub": subject,
        }
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    signature = hmac.new(signing_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode('ascii')}"
