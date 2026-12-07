"""ComfyUI node graph for MOSS-Image (SFT), built in code per job.

Two official references were cross-checked node by node:

1. ComfyUI's native template (Comfy-Org/workflow_templates:
   image_moss_image_t2i.json, subgraph "Text to Image (MOSS-Image)").
   MOSS-Image is supported by ComfyUI core since v0.42.0 (PR #17095,
   merged 2026-10-16), so — unlike the plan this worker was first
   sketched under — no custom nodes are needed:

       UNETLoader ──> SkipLayerGuidanceDiTSimple ──> KSampler.model
       CLIPLoader (type "moss_image") ──> CLIPTextEncode x2 ──> KSampler
       EmptyFlux2LatentImage ──> KSampler.latent_image
       VAELoader ──> VAEDecode.vae
       KSampler ──> VAEDecode ──> SaveImage

2. The official OpenMOSS plugin's example workflow
   (OpenMOSS/MOSS-Image, comfyui/moss-image/example_workflows/
   moss-image-api.json), which carries the model's official sampling
   values. The plugin itself (a single MOSSImageHFLoader node over a
   Diffusers folder) is NOT used: the native loaders above do the same
   job with single files and keep this worker identical in shape to
   the Krea 2 worker.

Where the two references differ, this worker follows the official
plugin / user-guide values, as the native template's own notes
recommend for results closer to the official ones:

- Steps / CFG / sampler / scheduler: 50 / 3 / euler / sgm_uniform
  (template ships a faster 25 / 2.5 / er_sde / simple trade-off).
- Skip-layer guidance: single_layers "22", start_percent 0. Template
  end_percent is 0.5 (kept); the plugin runs it to 1.0 (available via
  the SLG_END_PERCENT env var).

Template details kept exactly:

- CLIPLoader type "moss_image" — the Qwen3.5-9B encoder is not a
  qwen_image-type load; a wrong type is the usual first failure.
- The latent node is EmptyFlux2LatentImage (FLUX.2 VAE grid), not
  EmptyLatentImage.
- No ModelSampling node: the native model carries the official flow
  shift (5) as its own default. (The plugin route inserts
  ModelSamplingSD3 shift 5 explicitly because its loader builds the
  model differently; the native template has no such node.)
- The negative prompt is a real second CLIPTextEncode — unlike Krea 2
  Turbo, MOSS-Image is not cfg-distilled, so negative_prompt works.

Two template branches are deliberately not wired:

- The prompt enhancer (TextGenerateV2 + string switches) rewrites the
  user's prompt with the Qwen3.5 encoder before encoding. The app
  composes its prompts deliberately, so the request prompt goes
  straight into CLIPTextEncode — the same call the Qwen / Krea 2
  workers made for their templates' enhancer branches.
- The layout/bounding-box branch (CreateBoundingBoxes +
  MOSSImageLayoutPrompt) is a canvas-side drawing tool; the app has
  no box input to feed it. A JSON layout prompt can still be sent as
  plain prompt text.
"""

# Model files, as laid out in Comfy-Org/MOSS-Image (the Model Cache
# snapshot is symlinked into these exact category dirs by
# model_link.py). The template's own set: INT8 ConvRot transformer +
# W4A8 GPTQ text encoder — the combination the official template ships
# for ~12-13 GB total. (BF16 files exist in the same repo for a future
# 48 GB variant; they are not in the slim repo.)
UNET_NAME = "moss_image_sft_int8_convrot.safetensors"
CLIP_NAME = "qwen3.5_9b_w4a8_gptq.safetensors"
VAE_NAME = "flux2-vae_small.safetensors"
# Community edit LoRA (chinoll/Moss-Image-Edit, Comfy-Org repack);
# fetched at boot by src/storage.py, see config.EDIT_LORA_URL.
EDIT_LORA_NAME = "moss_image_edit_lora_rank_64_bf16.safetensors"

OUTPUT_NODE_ID = "save_image"


def build_workflow(
    *,
    prompt: str,
    negative_prompt: str = "",
    width: int = 1024,
    height: int = 1024,
    seed: int = 0,
    steps: int = 50,
    cfg: float = 3.0,
    sampler_name: str = "euler",
    scheduler: str = "sgm_uniform",
    filename_prefix: str = "moss/job",
    extra_loras: list | None = None,
    slg_single_layers: str = "22",
    slg_end_percent: float = 0.5,
    edit_images: list | None = None,
    edit_lora_name: str | None = None,
) -> dict:
    """Returns the API-format graph: {node_id: {"class_type", "inputs"}}.

    With edit_images (filenames already in ComfyUI's input dir) the
    graph follows ComfyUI's MOSS-Image Image Edit LoRA template: the
    edit LoRA on the model line at strength 1.0, each reference scaled
    to 1.0 MP, and TextEncodeMOSSImageEdit (edit_format
    "Moss-Image-Edit", VAE connected) for both prompt branches.
    """
    nodes: dict[str, dict] = {
        "unet_loader": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": UNET_NAME, "weight_dtype": "default"},
        },
    }

    # Optional LoRA chain on the model branch: UNETLoader -> [LoRA x N]
    # -> SkipLayerGuidanceDiTSimple -> KSampler.model (community MOSS
    # workflows put LoRA loaders on the model line before the SLG node
    # the same way). Slots that are None (not configured, or set to
    # strength 0 for this job) are skipped.
    model_ref = ["unet_loader", 0]
    if edit_images:
        nodes["lora_edit"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": edit_lora_name or EDIT_LORA_NAME,
                "strength_model": 1.0,
            },
        }
        model_ref = ["lora_edit", 0]
    for i, item in enumerate(extra_loras or []):
        if not item:
            continue
        lora_name, lora_strength = item
        if not lora_name:
            continue
        node_id = "lora_extra" if i == 0 else f"lora_extra_{i + 1}"
        nodes[node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lora_name,
                "strength_model": float(lora_strength),
            },
        }
        model_ref = [node_id, 0]

    nodes.update({
        "clip_loader": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": CLIP_NAME,
                "type": "moss_image",
                "device": "default",
            },
        },
        "vae_loader": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": VAE_NAME},
        },
        "encode": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["clip_loader", 0], "text": prompt},
        },
        "encode_negative": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["clip_loader", 0], "text": negative_prompt},
        },
        "empty_latent": {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        # Skip-layer guidance on the model line (official: skip single
        # layer 22 in the negative branch). double_layers stays empty —
        # MOSS-Image is a single-stream DiT.
        "slg": {
            "class_type": "SkipLayerGuidanceDiTSimple",
            "inputs": {
                "model": model_ref,
                "double_layers": "",
                "single_layers": slg_single_layers,
                "start_percent": 0.0,
                "end_percent": slg_end_percent,
            },
        },
    })

    if edit_images:
        # Reference images: load + scale each to 1.0 MP in 16px steps
        # (the template's reference size), then encode the instruction
        # together with them. Both branches use the edit node with the
        # same references and edit_format, per the template.
        ref_inputs = {}
        for i, filename in enumerate(edit_images):
            nodes[f"ref_load_{i}"] = {
                "class_type": "LoadImage",
                "inputs": {"image": filename},
            }
            nodes[f"ref_scale_{i}"] = {
                "class_type": "ImageScaleToTotalPixels",
                "inputs": {
                    "image": [f"ref_load_{i}", 0],
                    "upscale_method": "lanczos",
                    "megapixels": 1.0,
                    "resolution_steps": 16,
                },
            }
            ref_inputs[f"images.image_{i}"] = [f"ref_scale_{i}", 0]
        for node_id, text in (
            ("encode", prompt),
            ("encode_negative", negative_prompt),
        ):
            nodes[node_id] = {
                "class_type": "TextEncodeMOSSImageEdit",
                "inputs": {
                    "clip": ["clip_loader", 0],
                    "prompt": text,
                    "edit_format": "Moss-Image-Edit",
                    "image_strength": 1.0,
                    "vae": ["vae_loader", 0],
                    **ref_inputs,
                },
            }

    nodes["sampler"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["slg", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "positive": ["encode", 0],
            "negative": ["encode_negative", 0],
            "latent_image": ["empty_latent", 0],
            "denoise": 1.0,
        },
    }
    nodes["decode"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["sampler", 0], "vae": ["vae_loader", 0]},
    }
    nodes[OUTPUT_NODE_ID] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["decode", 0], "filename_prefix": filename_prefix},
    }
    return nodes
