from __future__ import annotations

import base64
import hashlib
import hmac
import json
import unittest

from mempalace_atrium.qdrant_auth import QdrantTokenError, issue_collection_token


def _decode_part(part: str) -> dict[str, object]:
    padding = "=" * (-len(part) % 4)
    return json.loads(base64.urlsafe_b64decode(part + padding))


class QdrantAuthTests(unittest.TestCase):
    def test_issues_hs256_collection_scoped_prw_token(self) -> None:
        token = issue_collection_token(
            signing_key="core-test-key",
            subject="demo-runtime",
            collections=[
                "demo-serving",
                "demo-generation-123",
            ],
            expires_at=1_900_000_000,
        )

        encoded_header, encoded_payload, encoded_signature = token.split(".")
        self.assertEqual(_decode_part(encoded_header), {"alg": "HS256", "typ": "JWT"})
        self.assertEqual(
            _decode_part(encoded_payload),
            {
                "access": [
                    {"access": "prw", "collection": "demo-serving"},
                    {"access": "prw", "collection": "demo-generation-123"},
                ],
                "exp": 1_900_000_000,
                "sub": "demo-runtime",
            },
        )
        expected = hmac.new(
            b"core-test-key",
            f"{encoded_header}.{encoded_payload}".encode("ascii"),
            hashlib.sha256,
        ).digest()
        self.assertTrue(hmac.compare_digest(base64.urlsafe_b64decode(encoded_signature + "="), expected))

    def test_rejects_invalid_or_duplicate_collection_scope(self) -> None:
        with self.assertRaisesRegex(QdrantTokenError, "unique"):
            issue_collection_token(
                signing_key="core-test-key",
                subject="demo-runtime",
                collections=["demo-serving"] * 2,
                expires_at=1_900_000_000,
            )
        with self.assertRaisesRegex(QdrantTokenError, "safe"):
            issue_collection_token(
                signing_key="core-test-key",
                subject="demo-runtime",
                collections=["other/collection"],
                expires_at=1_900_000_000,
            )

if __name__ == "__main__":
    unittest.main()
