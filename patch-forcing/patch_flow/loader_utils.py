"""Small iterator helpers for step-based training on finite datasets."""


def repeat_batches(loader):
    """Restart a finite DataLoader at each epoch, with a fresh shuffle."""
    while True:
        saw_batch = False
        for batch in loader:
            saw_batch = True
            yield batch
        if not saw_batch:
            raise RuntimeError("Training DataLoader produced no batches")
