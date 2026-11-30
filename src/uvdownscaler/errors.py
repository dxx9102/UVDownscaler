"""Project-specific exceptions with actionable messages."""


class UVDownscalerError(RuntimeError):
    """Base exception for user-facing UVDownscaler failures."""


class ConfigurationError(UVDownscalerError):
    """Raised when configuration is absent or invalid."""


class DataValidationError(UVDownscalerError):
    """Raised when NetCDF structure or metadata is incompatible."""


class MissingDataError(DataValidationError):
    """Raised when a required field contains non-finite values."""


class CheckpointCompatibilityError(UVDownscalerError):
    """Raised when a checkpoint does not match the requested model/data contract."""
