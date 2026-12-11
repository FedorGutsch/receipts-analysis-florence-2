class ReceiptAppError(Exception):
    """Base error for expected application failures."""


class NotFoundError(ReceiptAppError):
    pass


class ValidationError(ReceiptAppError):
    pass


class OcrError(ReceiptAppError):
    pass


class StorageError(ReceiptAppError):
    pass
