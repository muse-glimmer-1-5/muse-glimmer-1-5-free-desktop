from dataclasses import dataclass

MODEL_CHECKPOINT = "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch"
RUNTIME_RELEASE = "v0.1.0rc6"


@dataclass(frozen=True)
class VariantSpec:
    name: str
    backend: str
    quantization: str
    min_memory_gb: int
    modalities: tuple[str, ...]
    pull_cmd: str


VARIANTS: dict[str, VariantSpec] = {
    "metal-int4-text-vision": VariantSpec(
        name="metal-int4-text-vision",
        backend="Apple Silicon Metal",
        quantization="INT4",
        min_memory_gb=24,
        modalities=("text", "image", "video"),
        pull_cmd="muse-inference pull glimmer_1_5 --variant metal-int4-text-vision",
    ),
    "cuda-int4-text-vision": VariantSpec(
        name="cuda-int4-text-vision",
        backend="NVIDIA CUDA 13.2 (SM80+)",
        quantization="INT4",
        min_memory_gb=24,
        modalities=("text", "image", "video"),
        pull_cmd="muse-inference pull glimmer_1_5 --variant cuda-int4-text-vision",
    ),
    "cuda-nvfp4-text-vision": VariantSpec(
        name="cuda-nvfp4-text-vision",
        backend="NVIDIA CUDA 13.2 (SM120 Blackwell)",
        quantization="NVFP4",
        min_memory_gb=24,
        modalities=("text", "image", "video"),
        pull_cmd="muse-inference pull glimmer_1_5 --variant cuda-nvfp4-text-vision",
    ),
    "rocm-int4-text-vision": VariantSpec(
        name="rocm-int4-text-vision",
        backend="AMD ROCm 10.0 Linux",
        quantization="INT4",
        min_memory_gb=24,
        modalities=("text", "image", "video"),
        pull_cmd="muse-inference pull glimmer_1_5 --variant cuda-int4-text-vision",
    ),
}


def get_variant(name: str) -> VariantSpec:
    if name not in VARIANTS:
        known = ", ".join(sorted(VARIANTS))
        raise ValueError(f"Unknown Muse Glimmer 1.5 variant '{name}'. Available: {known}")
    return VARIANTS[name]
