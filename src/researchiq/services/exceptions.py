"""Domain errors. Services raise these; the API layer maps them to HTTP."""


class InvalidUploadError(Exception):
    pass


class FileTooLargeError(Exception):
    pass


class DocumentNotFoundError(Exception):
    pass


class ProcessingConflictError(Exception):
    pass


class DocumentNotReadyError(Exception):
    pass


class EmbeddingConfigurationError(Exception):
    pass


class EmbeddingProviderError(Exception):
    """The message never contains provider responses or document text."""


class RetrievalError(Exception):
    """Search could not query the database."""


class RerankerConfigurationError(Exception):
    pass


class RerankerProviderError(Exception):
    """The message never contains provider responses or document text."""


class RerankerTimeoutError(RerankerProviderError):
    pass


class LLMConfigurationError(Exception):
    pass


class LLMProviderError(Exception):
    """The message never contains provider responses or prompt text."""


class LLMTimeoutError(LLMProviderError):
    pass


class ChatSessionNotFoundError(Exception):
    pass


class ChatConflictError(Exception):
    pass


class ChatStorageError(Exception):
    pass


class EvaluationError(Exception):
    """The evidence could not be judged, so no answer may be generated."""


class ExtractionError(Exception):
    """The message is safe to show to the document's owner."""
