"""Auth domain errors. HTTP mapping lives in ``api/errors.py``."""

from qumind.core.errors import ConfigurationError, QumindError


class InvalidApiKey(QumindError):  # noqa: N818  # name fixed by the task/spec
    """Unknown, malformed, or revoked key. One message for all cases (no oracle)."""

    code = "invalid_api_key"
    default_message = "The API key is missing or invalid"


class SecretDecryptionError(QumindError):
    """A stored secret could not be decrypted (tampered, wrong key, unknown version)."""

    code = "secret_decryption_failed"
    default_message = "A stored secret could not be decrypted"


class InvalidSecretKeyError(ConfigurationError):
    code = "invalid_secret_encryption_key"
    default_message = "The secret encryption key is not configured correctly"
