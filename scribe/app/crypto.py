"""
crypto.py - patient data is encrypted before it is written to the database.

  * AES-256-GCM (authenticated): a changed byte in the file is detected, not silently read.
  * Each value is bound to its table, column and row ("additional data"), so a value copied
    from one patient's row into another's does not decrypt.
  * MR numbers are also stored as a keyed hash (blind index), so "this patient's earlier visits"
    can still be looked up without storing the MR number in clear.

The key comes from SCRIBE_DATA_KEY (base64, 32 bytes; generate with `python -m app.crypto`).
Without it a key file is created in the data folder. That still protects copies of the database
and backups that leave without the key, but not a stolen disk: in a hospital set SCRIBE_DATA_KEY
from the server's secret store, or keep the data folder on an encrypted disk.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import secrets
from typing import Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

log = logging.getLogger("scribe")
PREFIX = "enc1:"


class DataKeyError(RuntimeError):
    pass


class Cipher:
    def __init__(self, key: bytes, source: str):
        if len(key) != 32:
            raise DataKeyError("The data key must be 32 bytes (base64 of 32 random bytes)")
        self.source = source                    # "environment" or "key file" (shown to the admin)
        self._aes = AESGCM(hashlib.sha256(b"healthsync/enc/" + key).digest())
        self._index = hashlib.sha256(b"healthsync/index/" + key).digest()

    def encrypt(self, value: Optional[str], aad: str) -> Optional[str]:
        if value is None or is_encrypted(value):
            return value
        nonce = secrets.token_bytes(12)
        ct = self._aes.encrypt(nonce, value.encode(), aad.encode())
        return PREFIX + base64.b64encode(nonce + ct).decode()

    def decrypt(self, value: Optional[str], aad: str) -> Optional[str]:
        if value is None or not is_encrypted(value):
            return value                         # not encrypted yet (old row, migrated at start-up)
        raw = base64.b64decode(value[len(PREFIX):])
        try:
            return self._aes.decrypt(raw[:12], raw[12:], aad.encode()).decode()
        except InvalidTag as e:
            raise DataKeyError(f"Cannot decrypt {aad}: wrong SCRIBE_DATA_KEY, or the data was changed") from e

    def index(self, value: str) -> str:
        """Same input -> same output, but the MR number cannot be read back from it."""
        return hmac.new(self._index, value.strip().upper().encode(), hashlib.sha256).hexdigest()


def is_encrypted(value) -> bool:
    return isinstance(value, str) and value.startswith(PREFIX)


def load_cipher(data_dir: str, env_key: str = "") -> Cipher:
    if env_key.strip():
        try:
            key = base64.b64decode(env_key.strip(), validate=True)
        except ValueError as e:
            raise DataKeyError("SCRIBE_DATA_KEY is not valid base64") from e
        return Cipher(key, "environment")
    path = os.path.join(data_dir, "data.key")
    if not os.path.exists(path):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(secrets.token_bytes(32))
        log.warning("Created a data key at %s. Set SCRIBE_DATA_KEY instead on a hospital server "
                    "(the key should not sit next to the data it protects).", path)
    with open(path, "rb") as f:
        return Cipher(f.read(), "key file")


if __name__ == "__main__":
    print(base64.b64encode(secrets.token_bytes(32)).decode())
