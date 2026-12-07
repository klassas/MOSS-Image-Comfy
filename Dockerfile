FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

# Model Cache mounts the endpoint's Model repo under
# /runpod-volume/huggingface-cache/hub/ but does NOT set HF_HOME for us —
# confirmed on a live worker (both HF_HOME and HF_HUB_CACHE unset). The
# Flux/Krea/Wan2.2 workers set it here themselves; same here.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HF_HOME=/runpod-volume/huggingface-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ComfyUI itself, via comfy-cli (its torch is replaced with a cu130 build in
# the next step).
#
# Version floor: native MOSS-Image support — the CLIPLoader type
# "moss_image", EmptyFlux2LatentImage and the model's built-in flow
# shift — was merged into ComfyUI core on 2026-10-16 (PR #17095) and
# first shipped in release v0.42.0; on anything older the loader's type
# list simply has no "moss_image" entry and the graph is rejected.
# Pinned to 0.46.2, the same release the Qwen-Image / Krea 2 workers
# use, rather than "latest", so a future ComfyUI release cannot change
# node behavior under this worker without a deliberate version bump
# here. Bump only after re-verifying src/workflow.py's node graph
# against the new release's node schemas.
ARG COMFYUI_VERSION=0.46.2
ARG COMFY_DIR=/opt/ComfyUI
ENV COMFY_DIR=${COMFY_DIR}
RUN pip install --no-cache-dir comfy-cli && \
    comfy --workspace ${COMFY_DIR} --skip-prompt install \
        --version ${COMFYUI_VERSION} --cuda-version 12.8 --nvidia && \
    test -f ${COMFY_DIR}/main.py

# Swap torch for a cu130 build. On cu128 torch, ComfyUI's comfy_kitchen
# disables its CUDA and Triton kernel backends ("You need pytorch with cu130
# or higher to use optimized CUDA operations") and runs this worker's
# quantized weights — the transformer file is int8_convrot — through the
# eager fallback. torchaudio's newest cu130 build is 2.11.0, so the trio is
# pinned to the matching 2.11 set. cu130 wheels bundle their own CUDA
# runtime but need a host driver that supports CUDA 13.0 (>= 580) —
# restrict the endpoint's allowed CUDA versions accordingly.
ARG TORCH_VERSION=2.11.0
ARG TORCHAUDIO_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
# Explicit +cu130 local versions (PyPI also publishes torch==2.11.0, as a
# different CUDA build); no --force-reinstall, so ComfyUI's other pinned deps
# are only touched if torch actually requires it.
RUN python -m pip install --no-cache-dir --timeout 300 --retries 5 \
        --index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://pypi.org/simple \
        torch==${TORCH_VERSION}+cu130 torchaudio==${TORCHAUDIO_VERSION}+cu130 \
        torchvision==${TORCHVISION_VERSION}+cu130 && \
    python -c "import torch, torchaudio, torchvision; \
print(f'torch={torch.__version__} cuda={torch.version.cuda} torchaudio={torchaudio.__version__} torchvision={torchvision.__version__}'); \
assert torch.version.cuda and torch.version.cuda.startswith('13'), torch.version.cuda"

# This worker's own deps (runpod, requests, websocket-client for
# src/comfy_client.py, boto3 for src/storage.py) — separate from whatever
# comfy-cli installed into the same environment for ComfyUI itself.
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --timeout 180 --retries 5 \
    -r requirements.txt

# Application code
COPY src/ src/

# Verify imports at build time. handler.py is excluded — importing it starts
# the ComfyUI subprocess and blocks on model linking. Everything else is
# pure Python with no GPU/process dependency, so any dependency mismatch or
# typo fails the build here instead of at the next worker cold start.
RUN python -c "\
from src.config import MODEL_TAG, HF_REPO, COMFY_DIR, model_tag; \
from src.validator import validate_input; \
from src.workflow import build_workflow, OUTPUT_NODE_ID, UNET_NAME, CLIP_NAME, VAE_NAME; \
from src.comfy_client import ComfyClient, ComfyError; \
from src.model_link import link_model_cache, ModelLinkError; \
from src.storage import upload_image; \
from src.errors import format_error; \
import runpod, boto3, websocket; \
wf = build_workflow(prompt='a cat', width=1024, height=1024, seed=1); \
assert OUTPUT_NODE_ID in wf, wf.keys(); \
assert wf['sampler']['inputs']['latent_image'] == ['empty_latent', 0], wf['sampler']; \
assert wf['empty_latent']['class_type'] == 'EmptyFlux2LatentImage', wf['empty_latent']; \
assert wf['sampler']['inputs']['negative'] == ['encode_negative', 0], wf['sampler']; \
assert wf['encode_negative']['class_type'] == 'CLIPTextEncode', wf['encode_negative']; \
assert wf['clip_loader']['inputs']['type'] == 'moss_image', wf['clip_loader']; \
assert wf['sampler']['inputs']['steps'] == 50 and wf['sampler']['inputs']['cfg'] == 3.0, wf['sampler']; \
assert wf['sampler']['inputs']['sampler_name'] == 'euler' and wf['sampler']['inputs']['scheduler'] == 'sgm_uniform', wf['sampler']; \
assert wf['sampler']['inputs']['model'] == ['slg', 0], wf['sampler']; \
assert wf['slg']['class_type'] == 'SkipLayerGuidanceDiTSimple', wf['slg']; \
assert wf['slg']['inputs']['single_layers'] == '22' and wf['slg']['inputs']['model'] == ['unet_loader', 0], wf['slg']; \
wf = build_workflow(prompt='lora', extra_loras=[('a.safetensors', 0.8), None, ('b.safetensors', 1.0)]); \
assert wf['lora_extra']['inputs']['model'] == ['unet_loader', 0], wf['lora_extra']; \
assert wf['slg']['inputs']['model'] == ['lora_extra_3', 0], wf['slg']; \
assert 'lora_extra_2' not in wf, wf.keys(); \
p = validate_input({'prompt': 'x', 'workflow': {'1': {}}}); \
assert p['mode'] == 't2i' and p['ignored_params'] == ['workflow'], p; \
assert p['steps'] == 50 and p['cfg_scale'] == 3.0, p; \
p = validate_input({'prompt': 'x', 'ref_images': [{'base64': 'AAAA'}]}); \
assert p['mode'] == 'edit' and p['steps'] == 30 and p['cfg_scale'] == 4.0, p; \
assert p['scheduler'] == 'normal', p; \
wf = build_workflow(prompt='edit', edit_images=['ref.jpg']); \
assert wf['encode']['class_type'] == 'TextEncodeMOSSImageEdit', wf['encode']; \
assert wf['encode']['inputs']['edit_format'] == 'Moss-Image-Edit', wf['encode']; \
assert wf['encode']['inputs']['images.image_0'] == ['ref_scale_0', 0], wf['encode']; \
assert wf['lora_edit']['inputs']['strength_model'] == 1.0, wf['lora_edit']; \
assert wf['slg']['inputs']['model'] == ['lora_edit', 0], wf['slg']; \
assert p['lora_strength'] == 0.5 and p['lora_strength_2'] == 0.5, p; \
print(f'All imports OK (tag={MODEL_TAG} model={model_tag()} repo={HF_REPO} comfy_dir={COMFY_DIR})')"

# Only relevant when SERVE_MODE=api (the on-demand Pod deploy path, see
# src/watchdog.py). Serverless (the default) never
# binds this — EXPOSE is documentation for `docker run -p`/Pod port
# mapping, not a switch.
EXPOSE 8000

CMD ["python", "-u", "src/handler.py"]
