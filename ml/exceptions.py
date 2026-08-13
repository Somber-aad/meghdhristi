class MlError(Exception):
    """Base error for the ml layer."""


class DataUnavailableError(MlError):
    """No real prepared time series exists yet for a variable, or what
    exists is too short/gappy to train on. Never caught-and-faked —
    callers surface this as a blocked status, per docs/DECISIONS.md's
    prohibition on fabricating production data.
    """
