"""Configuration and defaults for the MOSS-Image ComfyUI worker.

Mirrors the Krea 2 worker's config conventions (env names, S3 block,
Pod on-demand mode) wherever the two workers share a concept, so the
endpoint setup steps and the app's expectations carry over unchanged.
MOSS-Image-specific fields (model filenames, sampler defaults) live in
src/workflow.py, same split as the Krea 2 worker.
"""

import os


def _env_bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# -- Model / ComfyUI process ──────────────────────────────────────────────────
# Lowercase deliberately — see src/model_link.py's REPO_ID comment. Must match
# the literal string configured in the RunPod endpoint's Model field, not the
# Hub's mixed-case canonical id. Points at the slim fork repo holding only
# the three needed files (see README.md).
HF_REPO = os.getenv("HF_REPO", "klassas/moss-image-slim")
# Where the Dockerfile installs ComfyUI itself (core only, no models baked
# in — weights come from Model Cache via src/model_link.py at runtime).
COMFY_DIR = os.getenv("COMFY_DIR", "/opt/ComfyUI")
COMFY_HOST = os.getenv("COMFY_HOST", "127.0.0.1")
COMFY_PORT = int(os.getenv("COMFY_PORT", "8188"))
# Cold start: ComfyUI's own process boot (before any model weights load —
# those load lazily per-prompt) plus this worker's model_link.py symlinking.
COMFY_BOOT_TIMEOUT_S = int(os.getenv("COMFY_BOOT_TIMEOUT_S", "120"))
# Per-job ceiling: the first prompt after boot pays weight-load time
# (~13 GB of quantized weights) on top of inference. 50 steps at
# 1024x1024 is much slower than the Krea 2 worker's 8-step Turbo, so
# this stays generous.
COMFY_INFERENCE_TIMEOUT_S = int(os.getenv("COMFY_INFERENCE_TIMEOUT_S", "900"))
# A known ComfyUI regression around pinned-memory allocation has been
# reported fixed by --disable-pinned-memory. Off by default; flip via env
# var without a rebuild if cold starts show it.
COMFY_DISABLE_PINNED_MEMORY = _env_bool("COMFY_DISABLE_PINNED_MEMORY", "0")

MODEL_TAG = os.getenv("MODEL_TAG", "moss-image-comfy")


def model_tag() -> str:
    return MODEL_TAG


# -- Inference defaults ───────────────────────────────────────────────────────
# The app sends no size for a plain text-to-image request, so these are the
# output dimensions then. 1024x1024 (~1M pixels) is both the official
# plugin workflow's EmptyFlux2LatentImage size and the native template's
# default, and the size class OpenMOSS recommends first.
DEFAULT_WIDTH = int(os.getenv("DEFAULT_WIDTH", "1024"))
DEFAULT_HEIGHT = int(os.getenv("DEFAULT_HEIGHT", "1024"))
# OpenMOSS official values (the official plugin's example workflow and
# the model card's user guide): 50 steps, cfg 3, euler / sgm_uniform.
# ComfyUI's own native template ships a faster trade-off (25 steps /
# cfg 2.5 / er_sde / simple, from the native-support PR) — this worker
# follows the official values, as the template's own notes suggest for
# results closer to the official ones.
DEFAULT_STEPS = int(os.getenv("DEFAULT_STEPS", "50"))
DEFAULT_CFG_SCALE = float(os.getenv("DEFAULT_CFG_SCALE", "3.0"))
DEFAULT_SEED = -1
# Sampler / scheduler: euler / sgm_uniform are the defaults (official
# plugin workflow). The app may override per request from the same
# allow-lists the Qwen / Krea 2 workers use.
DEFAULT_SAMPLER = os.getenv("DEFAULT_SAMPLER", "euler")
DEFAULT_SCHEDULER = os.getenv("DEFAULT_SCHEDULER", "sgm_uniform")
ALLOWED_SAMPLERS = (
    "euler", "er_sde", "dpmpp_2m", "dpmpp_2m_sde", "heun", "lcm",
)
ALLOWED_SCHEDULERS = (
    "simple", "beta", "normal", "karras", "sgm_uniform", "exponential",
)

# Skip-layer guidance (see src/workflow.py): the official workflows skip
# single layer 22 in the negative branch. The native template runs it
# for the first half of sampling (end_percent 0.5); the official plugin
# workflow uses 1.0. Template value is the default here.
SLG_SINGLE_LAYERS = os.getenv("SLG_SINGLE_LAYERS", "22")
SLG_END_PERCENT = float(os.getenv("SLG_END_PERCENT", "0.5"))

# MOSS-Image requires width/height to be positive multiples of 16 (the
# FLUX.2 VAE's latent grid), per the official user guide.
MOD_VALUE = 16

# -- Limits ───────────────────────────────────────────────────────────────────
# The app composes long tile-based prompts (character/scene blocks), so
# the prompt ceiling is much higher than the H3 worker's 2000.
MAX_PROMPT_LENGTH = 8000
MAX_STEPS = 100
# OpenMOSS recommends 1M / 1.5M / 2M total pixels, with extrapolation up
# to ~4M. The ceiling only guards against absurd requests, it is not a
# recommendation.
MAX_RESOLUTION_AREA = int(os.getenv("MAX_RESOLUTION_AREA", str(2048 * 2048)))
MIN_DIMENSION = 128
UPLOAD_TIMEOUT = 60

# -- Extra LoRAs (optional, up to 3 slots) ────────────────────────────────────
# Same mechanism as the Qwen / Krea 2 workers: slots are configured
# by env vars, files are fetched at boot, and the app steers each slot
# per request with lora_strength{,_2,_3} (0 = slot skipped for that job).
# EXTRA_LORA_KEY{,_2,_3} are object keys in the default S3 bucket;
# EXTRA_LORA_URL{,_2,_3} is the alternative source for a slot (a set URL
# wins over that slot's key). Native ComfyUI loads MOSS-Image LoRAs with
# the standard LoraLoaderModelOnly node, so the mechanism carries over
# unchanged. Changing LoRAs needs only an env edit and a worker restart,
# never a rebuild.
EXTRA_LORA_KEY = os.getenv("EXTRA_LORA_KEY", "")
EXTRA_LORA_STRENGTH = float(os.getenv("EXTRA_LORA_STRENGTH", "0.5"))
EXTRA_LORA_KEY_2 = os.getenv("EXTRA_LORA_KEY_2", "")
EXTRA_LORA_STRENGTH_2 = float(os.getenv("EXTRA_LORA_STRENGTH_2", "0.5"))
EXTRA_LORA_KEY_3 = os.getenv("EXTRA_LORA_KEY_3", "")
EXTRA_LORA_STRENGTH_3 = float(os.getenv("EXTRA_LORA_STRENGTH_3", "0.5"))
EXTRA_LORAS = [
    (EXTRA_LORA_KEY, EXTRA_LORA_STRENGTH),
    (EXTRA_LORA_KEY_2, EXTRA_LORA_STRENGTH_2),
    (EXTRA_LORA_KEY_3, EXTRA_LORA_STRENGTH_3),
]
EXTRA_LORA_URL = os.getenv("EXTRA_LORA_URL", "")
EXTRA_LORA_URL_2 = os.getenv("EXTRA_LORA_URL_2", "")
EXTRA_LORA_URL_3 = os.getenv("EXTRA_LORA_URL_3", "")
EXTRA_LORA_URLS = [EXTRA_LORA_URL, EXTRA_LORA_URL_2, EXTRA_LORA_URL_3]

# Fields the app sends that this worker accepts and drops: `workflow` is
# the placeholder asset the app still ships for its image models — this
# worker builds its graph in code (src/workflow.py), same as the Qwen
# worker. The image fields are dropped because MOSS-Image's open weights
# are text-to-image only: there is no reference-image input to feed them
# to (the edit LoRAs in the ecosystem are a separate, later concern).
IGNORED_PARAMS = ("workflow", "image_url")

# -- Edit LoRA (I2I, aki 2026-12-08) ───────────────────────────────────────
# MOSS-Image itself is text-to-image only; image editing comes from the
# community chinoll/Moss-Image-Edit LoRA, repackaged by Comfy-Org as a
# single file in Comfy-Org/MOSS-Image (loras/). The worker fetches it at
# boot (best-effort: a failed fetch only disables edit jobs, T2I keeps
# working) so no endpoint env change is needed. Set EDIT_LORA_URL=""
# to disable editing entirely.
EDIT_LORA_NAME = os.getenv(
    "EDIT_LORA_NAME", "moss_image_edit_lora_rank_64_bf16.safetensors"
)
EDIT_LORA_URL = os.getenv(
    "EDIT_LORA_URL",
    "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/loras/"
    "moss_image_edit_lora_rank_64_bf16.safetensors",
)
# Edit-template sampling values (the LoRA author's shipped settings,
# ComfyUI's MOSS-Image Image Edit LoRA template): 30 steps, CFG 4,
# euler / normal, skip-layer guidance through the whole run. Applied
# only when the request does not send its own steps/cfg/scheduler.
EDIT_STEPS = int(os.getenv("EDIT_STEPS", "30"))
EDIT_CFG_SCALE = float(os.getenv("EDIT_CFG_SCALE", "4.0"))
EDIT_SCHEDULER = os.getenv("EDIT_SCHEDULER", "normal")
EDIT_SLG_END_PERCENT = float(os.getenv("EDIT_SLG_END_PERCENT", "1.0"))
MAX_REF_IMAGES = 4

# -- S3 / object storage ──────────────────────────────────────────────────────
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "")
S3_REGION = os.getenv("S3_REGION", "auto")
S3_ACCESS_KEY_ID = os.getenv("S3_ACCESS_KEY_ID", "")
S3_SECRET_ACCESS_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "")
S3_BUCKET_DEFAULT = os.getenv("S3_BUCKET_DEFAULT", "")
S3_PUBLIC_BASE_URL = os.getenv("S3_PUBLIC_BASE_URL", "")

# -- On-demand Pod mode (SERVE_MODE=api, see src/watchdog.py) ─────────────────
SERVE_MODE = os.getenv("SERVE_MODE", "serverless")
POD_API_PORT = os.getenv("POD_API_PORT", "8000")
POD_IDLE_TIMEOUT_S = int(os.getenv("POD_IDLE_TIMEOUT_S", "180"))
POD_MAX_LIFETIME_S = int(os.getenv("POD_MAX_LIFETIME_S", "10800"))
RUNPOD_POD_ID = os.getenv("RUNPOD_POD_ID", "")
RUNPOD_API_KEY = os.getenv("RUNPOD_API_KEY", "")
