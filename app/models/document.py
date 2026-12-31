"""Internal representation of an uploaded document."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class UploadedDocument:
    """A validated upload. Raw bytes are held in memory only for the duration of processing."""

    filename: str
    content_type: str
    data: bytes = field(repr=False)

    @property
    def size_bytes(self) -> int:
        return len(self.data)
