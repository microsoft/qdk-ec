from deqagram._nodes import DeqFile

__all__ = ["parse"]

def parse(source: str) -> DeqFile:
    """Parse with name-agnostic decorator attachment.

    Raise ValueError for invalid syntax or decorators with no following statement.
    """
    ...
