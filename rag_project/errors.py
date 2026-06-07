"""Application-specific exceptions."""

from __future__ import annotations


class ProviderApiError(RuntimeError):
    """Raised when the model provider rejects or fails an API request."""

