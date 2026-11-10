class RagError(Exception):
    """Error base de la aplicación."""


class ConfigError(RagError):
    """Configuración inválida o incompleta."""


class ProviderError(RagError):
    """Fallo de un provider externo (Cloudflare, Bedrock, S3...)."""

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status
