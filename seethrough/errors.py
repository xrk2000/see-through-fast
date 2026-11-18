"""Failure classification shared by engines and adapters; no GPU dependencies."""

def is_fatal_cuda_error(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        text = str(error).lower()
        if any(token in text for token in (
            'illegal memory access', 'illegal address', 'device-side assert',
            'unspecified launch failure', 'cuda_error_illegal_address', 'cuda_error_launch_failed',
        )):
            return True
        if 'cuda' in text and any(token in text for token in (
            'unknown error', 'launch failure', 'launch failed', 'context is destroyed',
            'context has been destroyed', 'misaligned address',
        )):
            return True
        error = error.__cause__ or error.__context__
    return False
