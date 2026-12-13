"""SHA-256 fingerprints: content-addressed storage keys, stable IDs, and cache identities.

Changing how any input is encoded changes every stored key and identity, so the bytes hashed
here must stay exactly as they are.
"""

import hashlib
import hmac
from collections.abc import Iterable


def fingerprint(data: bytes | str) -> str:
    """Return the SHA-256 hex digest of the bytes (text is encoded as UTF-8)."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def fingerprint_parts(parts: Iterable[str], separator: str = "\n") -> str:
    """Return the SHA-256 hex digest of the parts in order, each followed by the separator.

    The separator keeps ("ab", "c") and ("a", "bc") apart.
    """
    digest = hashlib.sha256()
    for part in parts:
        digest.update(f"{part}{separator}".encode())
    return digest.hexdigest()


def signature(key: str, message: str) -> str:
    """Return the HMAC-SHA-256 hex digest of the message under the key."""
    return hmac.new(key.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def signature_matches(key: str, message: str, sent: str) -> bool:
    """True when `sent` is the message's signature under the key (compared in constant time)."""
    return hmac.compare_digest(signature(key, message).encode(), sent.encode("utf-8"))
