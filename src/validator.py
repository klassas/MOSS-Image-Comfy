"""Input validation for the MOSS-Image ComfyUI worker.

The field set is the Qwen-Image worker's, minus the image inputs: flat
fields prompt / negative_prompt / width / height / steps / cfg_scale /
sampler_name / scheduler / seed, plus a `workflow` object this worker
accepts and ignores — it builds the graph itself in src/workflow.py,
same contract as the Qwen and MiniMax-H3 workers.

MOSS-Image's open weights are text-to-image only, so the image fields the
app can send for other image models (image_url / image_base64 /
ref_images) are accepted and dropped, recorded in `ignored_params` —
never silently, never an error, so the app's shared image-model request
shape works against this endpoint unchanged.
"""

from src import config
from src.errors import ValidationError


def validate_input(inp: dict) -> dict:
    """Validate and normalize job input. Returns a cleaned dict with defaults applied."""
    if not isinstance(inp, dict):
        raise ValidationError(
            "Input must be a JSON object.",
            hint="Send a JSON object with at least a 'prompt' field.",
        )

    prompt = inp.get("prompt", "")
    if not isinstance(prompt, str):
        raise ValidationError("prompt must be a string.")
    prompt = prompt.strip()
    if not prompt:
        raise ValidationError(
            "prompt is required.",
            hint="Provide a text description of the desired image.",
        )
    if len(prompt) > config.MAX_PROMPT_LENGTH:
        raise ValidationError(
            f"prompt exceeds max length ({config.MAX_PROMPT_LENGTH} chars).",
            hint="Shorten your prompt.",
        )

    # A real input here, unlike the Krea 2 worker: MOSS-Image is not
    # cfg-distilled, so the negative prompt is encoded and used (see
    # src/workflow.py). The official workflows' own default is empty;
    # the template suggests "nsfw, worst quality, bad anatomy,
    # watermark, jpeg artifact" when one is wanted.
    negative_prompt = inp.get("negative_prompt", "")
    if not isinstance(negative_prompt, str):
        raise ValidationError("negative_prompt must be a string.")
    if len(negative_prompt) > config.MAX_PROMPT_LENGTH:
        raise ValidationError(
            f"negative_prompt exceeds max length ({config.MAX_PROMPT_LENGTH} chars).",
        )

    steps = inp.get("steps", config.DEFAULT_STEPS)
    if not isinstance(steps, int) or isinstance(steps, bool) \
            or steps < 1 or steps > config.MAX_STEPS:
        raise ValidationError(
            f"steps must be an integer between 1 and {config.MAX_STEPS}.",
            hint=f"You sent steps={steps!r}.",
        )

    cfg_scale = inp.get("cfg_scale", config.DEFAULT_CFG_SCALE)
    if not isinstance(cfg_scale, (int, float)) or isinstance(cfg_scale, bool) \
            or cfg_scale < 0 or cfg_scale > 20:
        raise ValidationError(
            "cfg_scale must be a number between 0 and 20.",
            hint=f"You sent cfg_scale={cfg_scale!r}.",
        )

    sampler_name = inp.get("sampler_name", config.DEFAULT_SAMPLER)
    if sampler_name not in config.ALLOWED_SAMPLERS:
        raise ValidationError(
            "sampler_name is not supported.",
            hint=f"You sent sampler_name={sampler_name!r}.",
        )

    scheduler = inp.get("scheduler", config.DEFAULT_SCHEDULER)
    if scheduler not in config.ALLOWED_SCHEDULERS:
        raise ValidationError(
            "scheduler is not supported.",
            hint=f"You sent scheduler={scheduler!r}.",
        )

    seed = inp.get("seed", config.DEFAULT_SEED)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValidationError("seed must be an integer.")

    # Per-request LoRA strengths (0-2). Defaults come from the endpoint's
    # EXTRA_LORA_STRENGTH{,_2,_3} env vars; 0 skips that slot for the job.
    def _strength(field: str, default: float) -> float:
        v = inp.get(field, default)
        if not isinstance(v, (int, float)) or isinstance(v, bool) \
                or v < 0 or v > 2:
            raise ValidationError(
                f"{field} must be a number between 0 and 2.",
                hint=f"You sent {field}={v!r}.",
            )
        return float(v)

    lora_strength = _strength("lora_strength", config.EXTRA_LORA_STRENGTH)
    lora_strength_2 = _strength("lora_strength_2", config.EXTRA_LORA_STRENGTH_2)
    lora_strength_3 = _strength("lora_strength_3", config.EXTRA_LORA_STRENGTH_3)

    # Size: both-or-neither. The app only ever sends the pair; a plain
    # request sends neither and gets the defaults.
    has_w, has_h = "width" in inp, "height" in inp
    if has_w != has_h:
        raise ValidationError(
            "width and height must be sent together.",
            hint="Send both, or neither to use the defaults.",
        )
    width = inp.get("width", config.DEFAULT_WIDTH)
    height = inp.get("height", config.DEFAULT_HEIGHT)
    if not isinstance(width, int) or not isinstance(height, int) \
            or isinstance(width, bool) or isinstance(height, bool):
        raise ValidationError("width and height must be integers.")
    if width < config.MIN_DIMENSION or height < config.MIN_DIMENSION:
        raise ValidationError(
            f"width and height must be at least {config.MIN_DIMENSION}.",
            hint=f"You sent {width}x{height}.",
        )
    if width % config.MOD_VALUE != 0 or height % config.MOD_VALUE != 0:
        snapped_w = width // config.MOD_VALUE * config.MOD_VALUE
        snapped_h = height // config.MOD_VALUE * config.MOD_VALUE
        raise ValidationError(
            f"width and height must be divisible by {config.MOD_VALUE}.",
            hint=f"You sent {width}x{height}. Try {snapped_w}x{snapped_h}.",
        )
    if width * height > config.MAX_RESOLUTION_AREA:
        raise ValidationError(
            f"Total pixels ({width}x{height}={width * height}) exceeds max ({config.MAX_RESOLUTION_AREA}).",
            hint="Use a smaller size or increase MAX_RESOLUTION_AREA.",
        )

    output_cfg = inp.get("output", {})
    if not isinstance(output_cfg, dict):
        raise ValidationError("output must be a JSON object.")

    ignored = [p for p in config.IGNORED_PARAMS if p in inp]

    return {
        "mode": "t2i",
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "steps": steps,
        "cfg_scale": float(cfg_scale),
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "seed": seed,
        "lora_strength": lora_strength,
        "lora_strength_2": lora_strength_2,
        "lora_strength_3": lora_strength_3,
        "width": width,
        "height": height,
        "ignored_params": ignored,
        "output": {
            "bucket": output_cfg.get("bucket", config.S3_BUCKET_DEFAULT),
            "prefix": output_cfg.get("prefix", "moss-image/"),
            "public": output_cfg.get("public", True),
            "ttl_seconds": output_cfg.get("ttl_seconds", 0),
        },
    }
