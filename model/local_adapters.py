"""Local-model extension points.

Implement these protocols after placing local weights under model/weights/.
The API implementation is intentionally separate so production code does not
silently download multi-gigabyte checkpoints.
"""


class QwenVLAdapter:
    def complete(self, system: str, user: str, images: list[str] | None = None) -> str:
        raise NotImplementedError("Install a Qwen-VL runtime and implement this local adapter.")


class ColQwenRetrieverAdapter:
    def rank(self, query: str, image_paths: list[str]) -> list[float]:
        raise NotImplementedError("Install a ColQwen runtime and implement this local adapter.")
