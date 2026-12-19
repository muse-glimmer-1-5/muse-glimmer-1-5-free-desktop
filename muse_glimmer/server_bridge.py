from dataclasses import dataclass
from .variants import MODEL_CHECKPOINT, RUNTIME_RELEASE, get_variant


@dataclass(frozen=True)
class LocalEndpointConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    variant: str = "metal-int4-text-vision"

    @property
    def openai_base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


def build_serve_plan(cfg: LocalEndpointConfig) -> dict[str, str | int | list[str]]:
    spec = get_variant(cfg.variant)
    return {
        "checkpoint": MODEL_CHECKPOINT,
        "runtime_release": RUNTIME_RELEASE,
        "variant": spec.name,
        "backend": spec.backend,
        "quantization": spec.quantization,
        "min_memory_gb": spec.min_memory_gb,
        "modalities": list(spec.modalities),
        "pull_command": spec.pull_cmd,
        "serve_command": f"muse-inference serve --host {cfg.host} --port {cfg.port}",
        "openai_base_url": cfg.openai_base_url,
    }
