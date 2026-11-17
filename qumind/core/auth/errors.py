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


class ClientAppNotFound(QumindError):  # noqa: N818  # name mirrors InvalidApiKey
    code = "client_app_not_found"
    default_message = "Client app not found"


class ApiKeyNotFound(QumindError):  # noqa: N818
    code = "api_key_not_found"
    default_message = "API key not found or already revoked"


class InvalidWebhookUrl(QumindError):  # noqa: N818
    code = "invalid_webhook_url"
    default_message = "The webhook URL must be a public HTTPS URL on an allowed port"
