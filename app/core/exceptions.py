"""Application exceptions. The API layer maps each one to an HTTP status code."""

from __future__ import annotations


class RagError(Exception):
    """Base class for expected, user-presentable failures."""

    status_code = 500
    code = "internal_error"


class ConfigurationError(RagError):
    """A provider or setting is missing or invalid."""

    status_code = 503
    code = "configuration_error"


class DocumentError(RagError):
    """A document is empty, corrupt or cannot be parsed."""

    status_code = 422
    code = "document_error"


class UnsupportedDocumentError(DocumentError):
    status_code = 415
    code = "unsupported_document_type"


class DocumentTooLargeError(DocumentError):
    status_code = 413
    code = "document_too_large"


class NotFoundError(RagError):
    status_code = 404
    code = "not_found"


class EmptyIndexError(RagError):
    """A query was made before any document was ingested."""

    status_code = 409
    code = "empty_index"


class ConflictError(RagError):
    status_code = 409
    code = "conflict"


class ProviderError(RagError):
    """An upstream model API failed."""

    status_code = 502
    code = "provider_error"


class ProviderTimeoutError(ProviderError):
    status_code = 504
    code = "provider_timeout"


class StructuredOutputError(ProviderError):
    """A model did not return output matching the requested schema."""

    code = "invalid_model_output"
