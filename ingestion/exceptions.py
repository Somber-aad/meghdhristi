class IngestionError(Exception):
    """Base error for the ingestion layer."""


class ConfigError(IngestionError):
    """Source configuration is missing or invalid."""


class AuthRequiredError(IngestionError):
    """A source needs credentials that are not present."""


class SourceUnreachableError(IngestionError):
    """A source could not be reached over the network."""


class ValidationError(IngestionError):
    """Acquired data failed basic validation."""
