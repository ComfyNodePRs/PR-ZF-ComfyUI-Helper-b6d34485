import hashlib
import math
import os
import re
from datetime import datetime

import numpy as np
import safetensors.torch
import torch
from PIL import Image, ImageOps

import folder_paths


class _ZFAnyType(str):
    """ComfyUI wildcard type without depending on another custom-node package."""

    def __ne__(self, other):
        return False


ZF_ANY_TYPE = _ZFAnyType("*")


ASPECT_RATIOS = [
    "original",
    "custom",
    "1:1",
    "3:2",
    "2:3",
    "4:3",
    "3:4",
    "16:9",
    "9:16",
    "21:9",
    "9:21",
    "2:1",
    "1:2",
    "5:4",
    "4:5",
    "3:1",
    "1:3",
]

SCALE_MODES = [
    "none",
    "longest",
    "shortest",
    "width",
    "height",
    "megapixels",
]

ROUND_MULTIPLES = ["1", "8", "16", "32", "64", "128"]
ROUND_MODES = ["nearest", "down", "up"]

EASYSIZE_MODES = ["preset", "custom", "longest_side", "shortest_side"]
EASYSIZE_SIMPLE_MODES = ["preset", "custom"]
EASYSIZE_CROP_METHODS = ["center_crop", "stretch"]
EASYSIZE_RESIZE_ALGOS = ["lanczos", "bilinear", "nearest"]
EASYSIZE_LEGACY_PRESETS = [
    ("SD1.5 512x512 (1:1)", 512, 512),
    ("SD1.5 768x512 (3:2)", 768, 512),
    ("SD1.5 512x768 (2:3)", 512, 768),
    ("SD1.5 768x576 (4:3)", 768, 576),
    ("SD1.5 576x768 (3:4)", 576, 768),
    ("SDXL 1024x1024 (1:1)", 1024, 1024),
    ("SDXL 1152x896 (9:7)", 1152, 896),
    ("SDXL 896x1152 (7:9)", 896, 1152),
    ("SDXL 1344x768 (7:4)", 1344, 768),
    ("SDXL 768x1344 (4:7)", 768, 1344),
    ("SDXL 1216x832 (19:13)", 1216, 832),
    ("SDXL 832x1216 (13:19)", 832, 1216),
    ("SDXL 1280x768 (5:3)", 1280, 768),
    ("SDXL 768x1280 (3:5)", 768, 1280),
    ("SDXL 1536x640 (12:5)", 1536, 640),
    ("SDXL 640x1536 (5:12)", 640, 1536),
    ("SDXL 1600x640 (5:2)", 1600, 640),
    ("SDXL 640x1600 (2:5)", 640, 1600),
    ("FLUX 1024x1024 (1:1)", 1024, 1024),
    ("FLUX 1920x1080 (16:9)", 1920, 1080),
    ("FLUX 1080x1920 (9:16)", 1080, 1920),
    ("FLUX 2048x1152 (16:9)", 2048, 1152),
    ("FLUX 1152x2048 (9:16)", 1152, 2048),
    ("FLUX 1536x640 (12:5)", 1536, 640),
    ("FLUX 640x1536 (5:12)", 640, 1536),
    ("FLUX 1600x1600 (1:1)", 1600, 1600),
    ("FLUX 1280x720 (16:9)", 1280, 720),
    ("FLUX 720x1280 (9:16)", 720, 1280),
    ("FLUX 1366x768 (16:9)", 1366, 768),
    ("FLUX 768x1366 (9:16)", 768, 1366),
    ("FLUX 2560x1440 (16:9)", 2560, 1440),
    ("WAN 832x480 (16:9)", 832, 480),
    ("WAN 480x832 (9:16)", 480, 832),
    ("WAN 896x512 (7:4)", 896, 512),
    ("WAN 512x896 (4:7)", 512, 896),
    ("WAN 1280x720 (16:9)", 1280, 720),
    ("WAN 720x1280 (9:16)", 720, 1280),
    ("WAN 640x480 (4:3)", 640, 480),
    ("WAN 960x720 (4:3)", 960, 720),
    ("WAN 480x640 (3:4)", 480, 640),
    ("WAN 720x960 (3:4)", 720, 960),
    ("WAN 720x720 (1:1)", 720, 720),
    ("WAN 480x480 (1:1)", 480, 480),
    ("WAN 1024x576 (16:9)", 1024, 576),
    ("WAN 576x1024 (9:16)", 576, 1024),
    ("QWEN 1328x1328 (1:1)", 1328, 1328),
    ("QWEN 928x1664 (9:16)", 928, 1664),
    ("QWEN 1664x928 (16:9)", 1664, 928),
    ("QWEN 1104x1472 (3:4)", 1104, 1472),
    ("QWEN 1472x1104 (4:3)", 1472, 1104),
    ("QWEN 1056x1584 (2:3)", 1056, 1584),
    ("QWEN 1584x1056 (3:2)", 1584, 1056),
]


def _build_easysize_presets():
    unique_sizes = {}
    for legacy_name, width, height in EASYSIZE_LEGACY_PRESETS:
        ratio = legacy_name.rsplit("(", 1)[-1].rstrip(")")
        if width % 8 == 0 and height % 8 == 0:
            unique_sizes.setdefault((width, height), ratio)

    def sort_key(item):
        (width, height), _ = item
        orientation = 0 if width > height else 1 if height > width else 2
        return orientation, width * height, max(width, height), min(width, height)

    presets = []
    names_by_size = {}
    for (width, height), ratio in sorted(unique_sizes.items(), key=sort_key):
        orientation = "横图" if width > height else "竖图" if height > width else "方图"
        name = "{}/{}x{} ({})".format(orientation, width, height, ratio)
        presets.append((name, width, height))
        names_by_size[(width, height)] = name

    aliases = {
        legacy_name: names_by_size.get((width, height), legacy_name)
        for legacy_name, width, height in EASYSIZE_LEGACY_PRESETS
    }
    return presets, aliases


EASYSIZE_PRESETS, EASYSIZE_PRESET_ALIASES = _build_easysize_presets()
EASYSIZE_PRESET_NAMES = [item[0] for item in EASYSIZE_PRESETS]
EASYSIZE_PRESET_LOOKUP = {
    **{name: (width, height) for name, width, height in EASYSIZE_PRESETS},
    **{name: (width, height) for name, width, height in EASYSIZE_LEGACY_PRESETS},
}
EASYSIZE_DEFAULT_PRESET = EASYSIZE_PRESET_ALIASES["SDXL 1024x1024 (1:1)"]

LATENT_EXTENSIONS = (".latent", ".safetensors", ".sft")
TENSOR_LATENT_EXTENSIONS = (".pt", ".pth")
DEFAULT_LATENT_FOLDER = os.path.join(os.path.expanduser("~"), "Latent")
DEFAULT_LATENT_NAME = "001 (1)"
DEFAULT_TENSOR_LATENT_NAME = "ComfyPickle_latent_00001"
MAX_FOLDER_INPUTS = 10
MAX_TEXT_SWITCH_INPUTS = 32


def _image_size(image):
    if image is None:
        return 0, 0
    return int(image.shape[2]), int(image.shape[1])


def _parse_ratio(aspect_ratio, custom_width, custom_height, source_width, source_height):
    custom_width = max(1, int(custom_width))
    custom_height = max(1, int(custom_height))

    if aspect_ratio == "original":
        if source_width > 0 and source_height > 0:
            return source_width / float(source_height), source_width, source_height
        return custom_width / float(custom_height), custom_width, custom_height

    if aspect_ratio == "custom":
        return custom_width / float(custom_height), custom_width, custom_height

    if ":" in aspect_ratio:
        left, right = aspect_ratio.split(":", 1)
        try:
            rw = max(1, int(left.strip()))
            rh = max(1, int(right.strip()))
            return rw / float(rh), custom_width, custom_height
        except ValueError:
            pass

    return custom_width / float(custom_height), custom_width, custom_height


def _dims_from_longest(ratio, length):
    length = max(1, int(length))
    if ratio >= 1.0:
        return length, max(1, int(round(length / ratio)))
    return max(1, int(round(length * ratio))), length


def _dims_from_shortest(ratio, length):
    length = max(1, int(length))
    if ratio >= 1.0:
        return max(1, int(round(length * ratio))), length
    return length, max(1, int(round(length / ratio)))


def _dims_from_width(ratio, width):
    width = max(1, int(width))
    return width, max(1, int(round(width / ratio)))


def _dims_from_height(ratio, height):
    height = max(1, int(height))
    return max(1, int(round(height * ratio))), height


def _dims_from_megapixels(ratio, megapixels):
    pixels = max(1.0, float(megapixels) * 1_000_000.0)
    width = int(round(math.sqrt(pixels * ratio)))
    height = int(round(width / ratio))
    return max(1, width), max(1, height)


def _round_one(value, multiple, mode):
    value = max(1, int(value))
    multiple = max(1, int(multiple))
    if multiple <= 1:
        return value
    if mode == "down":
        return max(multiple, (value // multiple) * multiple)
    if mode == "up":
        return max(multiple, int(math.ceil(value / float(multiple))) * multiple)
    return max(multiple, int(math.floor(value / float(multiple) + 0.5)) * multiple)


def _aspect_text(width, height):
    if width <= 0 or height <= 0:
        return "0:0"
    divisor = math.gcd(int(width), int(height))
    return "{}:{}".format(int(width) // divisor, int(height) // divisor)


def _mask_size(mask):
    if mask is None:
        return 0, 0
    if len(mask.shape) == 2:
        return int(mask.shape[1]), int(mask.shape[0])
    return int(mask.shape[-1]), int(mask.shape[-2])


def _easy_base_size(size_mode, preset, width, height, target_length, image=None, mask=None):
    width = max(1, int(width))
    height = max(1, int(height))

    if size_mode == "preset":
        return EASYSIZE_PRESET_LOOKUP.get(preset, (1024, 1024))

    if size_mode == "custom":
        return width, height

    source_width, source_height = _image_size(image)
    if source_width <= 0 or source_height <= 0:
        source_width, source_height = _mask_size(mask)
    if source_width <= 0 or source_height <= 0:
        source_width, source_height = width, height

    ratio = source_width / float(max(1, source_height))
    if size_mode == "longest_side":
        return _dims_from_longest(ratio, target_length)
    if size_mode == "shortest_side":
        return _dims_from_shortest(ratio, target_length)
    return width, height


def _easy_summary(width, height, mode, preset):
    preset = EASYSIZE_PRESET_ALIASES.get(preset, preset)
    return "{}x{} | {} | mode={} | preset={}".format(
        width,
        height,
        _aspect_text(width, height),
        mode,
        preset if mode == "preset" else "n/a",
    )


def _resample_method(name):
    if name == "nearest":
        return Image.Resampling.NEAREST
    if name == "bilinear":
        return Image.Resampling.BILINEAR
    return Image.Resampling.LANCZOS


def _resize_pil(image, width, height, crop_method, resize_algorithm):
    size = (max(1, int(width)), max(1, int(height)))
    resample = _resample_method(resize_algorithm)
    if crop_method == "center_crop":
        return ImageOps.fit(image, size, method=resample)
    return image.resize(size, resample=resample)


def _image_tensor_to_pil(image):
    array = np.clip(image.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def _pil_to_image_tensor(image):
    array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array)


def _mask_tensor_to_pil(mask):
    array = np.clip(mask.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="L")


def _pil_to_mask_tensor(mask):
    array = np.asarray(mask).astype(np.float32) / 255.0
    return torch.from_numpy(array)


def _resize_image_batch(images, width, height, crop_method, resize_algorithm):
    if images is None:
        return torch.zeros((1, height, width, 3), dtype=torch.float32)
    resized = [
        _pil_to_image_tensor(_resize_pil(_image_tensor_to_pil(image), width, height, crop_method, resize_algorithm))
        for image in images
    ]
    return torch.stack(resized, dim=0)


def _resize_mask_batch(mask, width, height, crop_method, resize_algorithm):
    if mask is None:
        return torch.zeros((1, height, width), dtype=torch.float32)
    if len(mask.shape) == 2:
        mask = mask.unsqueeze(0)
    resized = [
        _pil_to_mask_tensor(_resize_pil(_mask_tensor_to_pil(item), width, height, crop_method, resize_algorithm))
        for item in mask
    ]
    return torch.stack(resized, dim=0)


def _normalize_path(path):
    path = os.path.expandvars(os.path.expanduser(str(path).strip().strip('"')))
    return os.path.abspath(path)


def _with_latent_extension(file_name):
    file_name = str(file_name).strip().strip('"')
    if not file_name:
        raise ValueError("Latent file name is empty.")
    if file_name.lower().endswith(LATENT_EXTENSIONS):
        return file_name
    return "{}.latent".format(file_name)


def _with_tensor_latent_extension(file_name):
    file_name = str(file_name).strip().strip('"')
    if not file_name:
        raise ValueError("Tensor latent file name is empty.")
    if file_name.lower().endswith(TENSOR_LATENT_EXTENSIONS):
        return file_name
    return "{}.pt".format(file_name)


def _resolve_latent_file(folder_path, file_name):
    folder_path = _normalize_path(folder_path)
    file_name = _with_latent_extension(file_name)
    return _normalize_path(os.path.join(folder_path, file_name))


def _resolve_tensor_latent_file(folder_path, file_name):
    folder_path = _normalize_path(folder_path)
    file_name = _with_tensor_latent_extension(file_name)
    return _normalize_path(os.path.join(folder_path, file_name))


def _load_latent_file(path):
    path = _normalize_path(path)
    if not os.path.isfile(path):
        raise FileNotFoundError("Latent file not found: {}".format(path))

    latent = safetensors.torch.load_file(path, device="cpu")
    if "latent_tensor" not in latent:
        raise ValueError("Latent file has no latent_tensor key: {}".format(path))

    multiplier = 1.0
    if "latent_format_version_0" not in latent:
        multiplier = 1.0 / 0.18215

    return latent["latent_tensor"].float() * multiplier


def _load_tensor_latent_file(path, wan_has_ref=True, wan_drop_last=False, wan_looped=False):
    path = _normalize_path(path)
    if not os.path.isfile(path):
        raise FileNotFoundError("Tensor latent file not found: {}".format(path))

    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        data = torch.load(path, map_location="cpu")

    if isinstance(data, dict):
        if "samples" in data:
            latent = dict(data)
            if hasattr(latent["samples"], "float"):
                latent["samples"] = latent["samples"].float()
            latent.setdefault("has_ref", wan_has_ref)
            latent.setdefault("drop_last", wan_drop_last)
            latent.setdefault("looped", wan_looped)
            return latent
        if "latent_tensor" in data:
            return {
                "samples": data["latent_tensor"].float(),
                "has_ref": wan_has_ref,
                "drop_last": wan_drop_last,
                "looped": wan_looped,
            }

    if hasattr(data, "float"):
        return {
            "samples": data.float(),
            "has_ref": wan_has_ref,
            "drop_last": wan_drop_last,
            "looped": wan_looped,
        }

    raise ValueError("Unsupported tensor latent content in: {}".format(path))


def _make_latent(path, wan_has_ref=True, wan_drop_last=False, wan_looped=False):
    return {
        "samples": _load_latent_file(path),
        "has_ref": wan_has_ref,
        "drop_last": wan_drop_last,
        "looped": wan_looped,
    }


def _make_tensor_latent(path, wan_has_ref=True, wan_drop_last=False, wan_looped=False):
    return _load_tensor_latent_file(path, wan_has_ref, wan_drop_last, wan_looped)


def _hash_file(path):
    path = _normalize_path(path)
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _list_latent_files(folder_path):
    folder_path = _normalize_path(folder_path)
    if not os.path.isdir(folder_path):
        raise NotADirectoryError("Latent folder not found: {}".format(folder_path))

    files = []
    for name in os.listdir(folder_path):
        path = os.path.join(folder_path, name)
        if os.path.isfile(path) and name.lower().endswith(LATENT_EXTENSIONS):
            files.append(path)
    return sorted(files, key=lambda value: value.lower())


def _list_tensor_latent_files(folder_path):
    folder_path = _normalize_path(folder_path)
    if not os.path.isdir(folder_path):
        raise NotADirectoryError("Tensor latent folder not found: {}".format(folder_path))

    files = []
    for name in os.listdir(folder_path):
        path = os.path.join(folder_path, name)
        if os.path.isfile(path) and name.lower().endswith(TENSOR_LATENT_EXTENSIONS):
            files.append(path)
    return sorted(files, key=lambda value: value.lower())


def _folder_slot_inputs():
    inputs = {}
    inputs["wan_has_ref"] = ("BOOLEAN", {"default": True})
    inputs["wan_drop_last"] = ("BOOLEAN", {"default": False})
    inputs["wan_looped"] = ("BOOLEAN", {"default": False})
    for index in range(1, MAX_FOLDER_INPUTS + 1):
        inputs["address_{}".format(index)] = (
            "STRING",
            {
                "default": DEFAULT_LATENT_FOLDER if index == 1 else "",
                "multiline": False,
            },
        )
    return inputs


def _tensor_folder_slot_inputs():
    inputs = {}
    inputs["wan_has_ref"] = ("BOOLEAN", {"default": True})
    inputs["wan_drop_last"] = ("BOOLEAN", {"default": False})
    inputs["wan_looped"] = ("BOOLEAN", {"default": False})
    for index in range(1, MAX_FOLDER_INPUTS + 1):
        inputs["address_{}".format(index)] = (
            "STRING",
            {
                "default": DEFAULT_LATENT_FOLDER if index == 1 else "",
                "multiline": False,
            },
        )
    return inputs


class _ZFEasySizePresetNode:
    @classmethod
    def VALIDATE_INPUTS(cls, preset):
        if preset in EASYSIZE_PRESET_LOOKUP:
            return True
        return "Unknown EasySize preset: {}".format(preset)


class ZFEasySizeImage(_ZFEasySizePresetNode):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "size_mode": (EASYSIZE_MODES, {"default": "preset"}),
                "preset": (EASYSIZE_PRESET_NAMES, {"default": EASYSIZE_DEFAULT_PRESET}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "target_length": ("INT", {
                    "default": 1024,
                    "min": 64,
                    "max": 8192,
                    "step": 8,
                    "tooltip": "Used by longest_side and shortest_side modes.",
                }),
                "crop_method": (EASYSIZE_CROP_METHODS, {"default": "center_crop"}),
                "resize_algorithm": (EASYSIZE_RESIZE_ALGOS, {"default": "lanczos"}),
            },
            "optional": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT", "STRING")
    RETURN_NAMES = ("image", "mask", "width", "height", "summary")
    FUNCTION = "resize"
    CATEGORY = "ZF Helper/Size"
    DESCRIPTION = "Resize an image and mask with generic landscape, portrait, or square dimensions."
    SEARCH_ALIASES = ["ZF EasySize image", "preset image size", "resize image mask"]

    def resize(
        self,
        size_mode,
        preset,
        width,
        height,
        target_length,
        crop_method,
        resize_algorithm,
        image=None,
        mask=None,
    ):
        out_width, out_height = _easy_base_size(size_mode, preset, width, height, target_length, image, mask)
        out_image = _resize_image_batch(image, out_width, out_height, crop_method, resize_algorithm)
        out_mask = _resize_mask_batch(mask, out_width, out_height, crop_method, resize_algorithm)
        return (out_image, out_mask, out_width, out_height, _easy_summary(out_width, out_height, size_mode, preset))


class ZFEasySizeSettings(_ZFEasySizePresetNode):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "size_mode": (EASYSIZE_SIMPLE_MODES, {"default": "preset"}),
                "preset": (EASYSIZE_PRESET_NAMES, {"default": EASYSIZE_DEFAULT_PRESET}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
            }
        }

    RETURN_TYPES = ("INT", "INT", "STRING")
    RETURN_NAMES = ("width", "height", "summary")
    FUNCTION = "select_size"
    CATEGORY = "ZF Helper/Size"
    DESCRIPTION = "Output width and height from generic landscape, portrait, or square dimensions."
    SEARCH_ALIASES = ["ZF EasySize settings", "preset size settings", "width height preset"]

    def select_size(self, size_mode, preset, width, height):
        out_width, out_height = _easy_base_size(size_mode, preset, width, height, 1024)
        return (out_width, out_height, _easy_summary(out_width, out_height, size_mode, preset))


class ZFResolutionSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "aspect_ratio": (ASPECT_RATIOS, {"default": "original"}),
                "custom_width": ("INT", {
                    "default": 1024,
                    "min": 1,
                    "max": 32768,
                    "step": 1,
                    "tooltip": "Used by custom ratio, and as fallback when original has no image input.",
                }),
                "custom_height": ("INT", {
                    "default": 1024,
                    "min": 1,
                    "max": 32768,
                    "step": 1,
                    "tooltip": "Used by custom ratio, and as fallback when original has no image input.",
                }),
                "scale_mode": (SCALE_MODES, {"default": "none"}),
                "target_length": ("INT", {
                    "default": 1024,
                    "min": 1,
                    "max": 32768,
                    "step": 1,
                    "tooltip": "Target side length for longest, shortest, width, or height modes.",
                }),
                "target_megapixels": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.01,
                    "max": 256.0,
                    "step": 0.01,
                    "tooltip": "Target total megapixels when scale_mode is megapixels.",
                }),
                "round_to_multiple": (ROUND_MULTIPLES, {"default": "8"}),
                "round_mode": (ROUND_MODES, {"default": "nearest"}),
            },
            "optional": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("INT", "INT", "FLOAT", "STRING", "INT", "INT")
    RETURN_NAMES = ("width", "height", "megapixels", "summary", "source_width", "source_height")
    FUNCTION = "select_resolution"
    CATEGORY = "ZF Helper/Settings"

    def select_resolution(
        self,
        aspect_ratio,
        custom_width,
        custom_height,
        scale_mode,
        target_length,
        target_megapixels,
        round_to_multiple,
        round_mode,
        image=None,
    ):
        source_width, source_height = _image_size(image)
        ratio, base_width, base_height = _parse_ratio(
            aspect_ratio,
            custom_width,
            custom_height,
            source_width,
            source_height,
        )

        if scale_mode == "longest":
            width, height = _dims_from_longest(ratio, target_length)
        elif scale_mode == "shortest":
            width, height = _dims_from_shortest(ratio, target_length)
        elif scale_mode == "width":
            width, height = _dims_from_width(ratio, target_length)
        elif scale_mode == "height":
            width, height = _dims_from_height(ratio, target_length)
        elif scale_mode == "megapixels":
            width, height = _dims_from_megapixels(ratio, target_megapixels)
        else:
            if aspect_ratio in ("original", "custom"):
                width, height = int(base_width), int(base_height)
            else:
                base_length = max(int(base_width), int(base_height), 1)
                width, height = _dims_from_longest(ratio, base_length)

        multiple = int(round_to_multiple)
        width = _round_one(width, multiple, round_mode)
        height = _round_one(height, multiple, round_mode)

        megapixels = width * height / 1_000_000.0
        summary = "{}x{} | {} | {:.3f} MP | mode={} | round={} {}".format(
            width,
            height,
            _aspect_text(width, height),
            megapixels,
            scale_mode,
            round_mode,
            multiple,
        )
        return (width, height, float(megapixels), summary, source_width, source_height)


class LoadLatentFromPath:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_name": (
                    "STRING",
                    {
                        "default": DEFAULT_LATENT_NAME,
                        "multiline": False,
                    },
                ),
                "folder_path": (
                    "STRING",
                    {
                        "default": DEFAULT_LATENT_FOLDER,
                        "multiline": False,
                    },
                ),
                "wan_has_ref": ("BOOLEAN", {"default": True}),
                "wan_drop_last": ("BOOLEAN", {"default": False}),
                "wan_looped": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "file_path")
    FUNCTION = "load"
    CATEGORY = "ZF Helper/Latent"
    SEARCH_ALIASES = ["ZF load single latent", "load latent by path", "single latent"]

    def load(self, file_name, folder_path, wan_has_ref=True, wan_drop_last=False, wan_looped=False):
        path = _resolve_latent_file(folder_path, file_name)
        samples = _make_latent(path, wan_has_ref, wan_drop_last, wan_looped)
        return (samples, path)

    @classmethod
    def IS_CHANGED(cls, file_name, folder_path, wan_has_ref=True, wan_drop_last=False, wan_looped=False):
        try:
            path = _resolve_latent_file(folder_path, file_name)
            return "{}:{}:{}:{}".format(_hash_file(path), wan_has_ref, wan_drop_last, wan_looped)
        except Exception:
            return float("NaN")

    @classmethod
    def VALIDATE_INPUTS(cls, file_name, folder_path, wan_has_ref=True, wan_drop_last=False, wan_looped=False):
        try:
            path = _resolve_latent_file(folder_path, file_name)
        except Exception as error:
            return str(error)
        if not os.path.isfile(path):
            return "Invalid latent file path: {}".format(path)
        if not path.lower().endswith(LATENT_EXTENSIONS):
            return "Unsupported latent file extension: {}".format(path)
        return True


class LoadLatentsFromFolderPath:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _folder_slot_inputs()}

    RETURN_TYPES = ("LATENT",) * MAX_FOLDER_INPUTS
    RETURN_NAMES = tuple("latent_{}".format(index) for index in range(1, MAX_FOLDER_INPUTS + 1))
    FUNCTION = "load_batch"
    OUTPUT_IS_LIST = (True,) * MAX_FOLDER_INPUTS
    CATEGORY = "ZF Helper/Latent"
    SEARCH_ALIASES = ["ZF load latent folder", "batch load latent folders", "folder latent"]

    def load_batch(self, **kwargs):
        outputs = []
        has_folder = False
        wan_has_ref = kwargs.get("wan_has_ref", True)
        wan_drop_last = kwargs.get("wan_drop_last", False)
        wan_looped = kwargs.get("wan_looped", False)
        for index in range(1, MAX_FOLDER_INPUTS + 1):
            folder = kwargs.get("address_{}".format(index), "")
            if not str(folder).strip():
                outputs.append([])
                continue

            has_folder = True
            files = _list_latent_files(folder)
            if not files:
                raise FileNotFoundError("No latent files found in folder: {}".format(_normalize_path(folder)))
            outputs.append([
                _make_latent(path, wan_has_ref, wan_drop_last, wan_looped)
                for path in files
            ])

        if not has_folder:
            raise ValueError("At least one folder path is required.")
        return tuple(outputs)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        try:
            digest = hashlib.sha256()
            digest.update(str(kwargs.get("wan_has_ref", True)).encode("ascii"))
            digest.update(str(kwargs.get("wan_drop_last", False)).encode("ascii"))
            digest.update(str(kwargs.get("wan_looped", False)).encode("ascii"))
            for index in range(1, MAX_FOLDER_INPUTS + 1):
                folder = kwargs.get("address_{}".format(index), "")
                if str(folder).strip():
                    for path in _list_latent_files(folder):
                        digest.update(path.encode("utf-8", errors="ignore"))
                        digest.update(_hash_file(path).encode("ascii"))
            return digest.hexdigest()
        except Exception:
            return float("NaN")

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        folders = [
            kwargs.get("address_{}".format(index), "")
            for index in range(1, MAX_FOLDER_INPUTS + 1)
        ]
        folders = [folder for folder in folders if str(folder).strip()]
        if not folders:
            return "At least one folder path is required."

        for folder in folders:
            path = _normalize_path(folder)
            if not os.path.isdir(path):
                return "Invalid latent folder path: {}".format(path)
            if not _list_latent_files(path):
                return "No latent files found in folder: {}".format(path)
        return True


class LoadTensorLatentFromPath:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_name": (
                    "STRING",
                    {
                        "default": DEFAULT_TENSOR_LATENT_NAME,
                        "multiline": False,
                    },
                ),
                "folder_path": (
                    "STRING",
                    {
                        "default": DEFAULT_LATENT_FOLDER,
                        "multiline": False,
                    },
                ),
                "wan_has_ref": ("BOOLEAN", {"default": True}),
                "wan_drop_last": ("BOOLEAN", {"default": False}),
                "wan_looped": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "file_path")
    FUNCTION = "load"
    CATEGORY = "ZF Helper/Latent"
    SEARCH_ALIASES = ["ZF load tensor latent", "load pt latent", "torch latent"]

    def load(self, file_name, folder_path, wan_has_ref=True, wan_drop_last=False, wan_looped=False):
        path = _resolve_tensor_latent_file(folder_path, file_name)
        latent = _make_tensor_latent(path, wan_has_ref, wan_drop_last, wan_looped)
        return (latent, path)

    @classmethod
    def IS_CHANGED(cls, file_name, folder_path, wan_has_ref=True, wan_drop_last=False, wan_looped=False):
        try:
            path = _resolve_tensor_latent_file(folder_path, file_name)
            return "{}:{}:{}:{}".format(_hash_file(path), wan_has_ref, wan_drop_last, wan_looped)
        except Exception:
            return float("NaN")

    @classmethod
    def VALIDATE_INPUTS(cls, file_name, folder_path, wan_has_ref=True, wan_drop_last=False, wan_looped=False):
        try:
            path = _resolve_tensor_latent_file(folder_path, file_name)
        except Exception as error:
            return str(error)
        if not os.path.isfile(path):
            return "Invalid tensor latent file path: {}".format(path)
        if not path.lower().endswith(TENSOR_LATENT_EXTENSIONS):
            return "Unsupported tensor latent file extension: {}".format(path)
        return True


class LoadTensorLatentsFromFolderPath:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _tensor_folder_slot_inputs()}

    RETURN_TYPES = ("LATENT",) * MAX_FOLDER_INPUTS
    RETURN_NAMES = tuple("latent_{}".format(index) for index in range(1, MAX_FOLDER_INPUTS + 1))
    FUNCTION = "load_batch"
    OUTPUT_IS_LIST = (True,) * MAX_FOLDER_INPUTS
    CATEGORY = "ZF Helper/Latent"
    SEARCH_ALIASES = ["ZF load tensor latent folder", "batch load pt latent folders", "folder tensor latent"]

    def load_batch(self, **kwargs):
        outputs = []
        has_folder = False
        wan_has_ref = kwargs.get("wan_has_ref", True)
        wan_drop_last = kwargs.get("wan_drop_last", False)
        wan_looped = kwargs.get("wan_looped", False)
        for index in range(1, MAX_FOLDER_INPUTS + 1):
            folder = kwargs.get("address_{}".format(index), "")
            if not str(folder).strip():
                outputs.append([])
                continue

            has_folder = True
            files = _list_tensor_latent_files(folder)
            if not files:
                raise FileNotFoundError("No tensor latent files found in folder: {}".format(_normalize_path(folder)))
            outputs.append([
                _make_tensor_latent(path, wan_has_ref, wan_drop_last, wan_looped)
                for path in files
            ])

        if not has_folder:
            raise ValueError("At least one folder path is required.")
        return tuple(outputs)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        try:
            digest = hashlib.sha256()
            digest.update(str(kwargs.get("wan_has_ref", True)).encode("ascii"))
            digest.update(str(kwargs.get("wan_drop_last", False)).encode("ascii"))
            digest.update(str(kwargs.get("wan_looped", False)).encode("ascii"))
            for index in range(1, MAX_FOLDER_INPUTS + 1):
                folder = kwargs.get("address_{}".format(index), "")
                if str(folder).strip():
                    for path in _list_tensor_latent_files(folder):
                        digest.update(path.encode("utf-8", errors="ignore"))
                        digest.update(_hash_file(path).encode("ascii"))
            return digest.hexdigest()
        except Exception:
            return float("NaN")

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        folders = [
            kwargs.get("address_{}".format(index), "")
            for index in range(1, MAX_FOLDER_INPUTS + 1)
        ]
        folders = [folder for folder in folders if str(folder).strip()]
        if not folders:
            return "At least one folder path is required."

        for folder in folders:
            path = _normalize_path(folder)
            if not os.path.isdir(path):
                return "Invalid tensor latent folder path: {}".format(path)
            if not _list_tensor_latent_files(path):
                return "No tensor latent files found in folder: {}".format(path)
        return True


class ZHSaveImageNoMetadata:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The images to save without ComfyUI metadata."}),
                "filename_prefix": ("STRING", {
                    "default": "ComfyUI",
                    "tooltip": "The prefix for saved PNG files. Supports ComfyUI filename formatting.",
                }),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "ZF Helper/Image"
    DESCRIPTION = "Saves images to the ComfyUI output directory without prompt or workflow metadata."
    SEARCH_ALIASES = ["ZH save image", "save image no metadata", "clean save image"]

    def save_images(self, images, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None):
        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix,
            self.output_dir,
            images[0].shape[1],
            images[0].shape[0],
        )
        results = []
        for batch_number, image in enumerate(images):
            i = 255.0 * image.cpu().numpy()
            img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
            filename_with_batch_num = filename.replace("%batch_num%", str(batch_number))
            file = "{}_{:05}_.png".format(filename_with_batch_num, counter)
            img.save(os.path.join(full_output_folder, file), pnginfo=None, compress_level=self.compress_level)
            results.append({
                "filename": file,
                "subfolder": subfolder,
                "type": self.type,
            })
            counter += 1

        return {"ui": {"images": results}, "result": (images,)}


class ZFSaveTextTimestamped:
    """Save text to a user-selected folder with a collision-safe timestamped name."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": (
                    "STRING",
                    {
                        "forceInput": True,
                        "multiline": True,
                        "tooltip": "Text to save as a UTF-8 .txt file.",
                    },
                ),
                "directory": (
                    "STRING",
                    {
                        "default": "TXT",
                        "multiline": False,
                        "tooltip": (
                            "Relative paths are created under the ComfyUI output folder. "
                            "Absolute local paths are also supported."
                        ),
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "reverse_prompt",
                        "multiline": False,
                        "tooltip": "Filename prefix. A local timestamp and .txt extension are added automatically.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "file_path")
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (False, False)
    FUNCTION = "save_text"
    OUTPUT_NODE = True
    CATEGORY = "ZF Helper/Text"
    DESCRIPTION = (
        "Saves UTF-8 text to a relative ComfyUI output subfolder or an absolute local folder. "
        "The filename is built from a custom prefix followed by the local timestamp."
    )
    SEARCH_ALIASES = [
        "ZF save text",
        "timestamp text file",
        "save txt",
        "保存TXT",
        "自动时间文本保存",
    ]

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    @staticmethod
    def _resolve_directory(directory):
        raw_directory = os.path.expandvars(os.path.expanduser(str(directory or "").strip()))
        if not raw_directory:
            raw_directory = "TXT"

        if os.path.isabs(raw_directory):
            return os.path.abspath(os.path.normpath(raw_directory))

        output_root = os.path.abspath(folder_paths.get_output_directory())
        target_directory = os.path.abspath(os.path.join(output_root, raw_directory))
        try:
            inside_output = os.path.commonpath([output_root, target_directory]) == output_root
        except ValueError:
            inside_output = False
        if not inside_output:
            raise ValueError(
                "Relative save paths must stay inside the ComfyUI output directory. "
                "Use an absolute path to save elsewhere."
            )
        return target_directory

    @staticmethod
    def _clean_prefix(filename_prefix):
        prefix = str(filename_prefix or "").strip()
        if prefix.lower().endswith(".txt"):
            prefix = prefix[:-4]
        prefix = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", prefix).rstrip(" .")
        return prefix or "text"

    @staticmethod
    def _first_value(value, default=""):
        if isinstance(value, (list, tuple)):
            return value[0] if value else default
        return value if value is not None else default

    @classmethod
    def _text_value(cls, value):
        if not isinstance(value, (list, tuple)):
            return "" if value is None else str(value)
        if not value:
            return ""
        if len(value) == 1:
            return cls._text_value(value[0])
        return "\n".join(cls._text_value(item) for item in value)

    def save_text(self, text, directory="TXT", filename_prefix="reverse_prompt"):
        directory = self._first_value(directory, "TXT")
        filename_prefix = self._first_value(filename_prefix, "reverse_prompt")
        target_directory = self._resolve_directory(directory)
        prefix = self._clean_prefix(filename_prefix)
        os.makedirs(target_directory, exist_ok=True)
        if not os.path.isdir(target_directory):
            raise NotADirectoryError("TXT save target is not a directory: {}".format(target_directory))

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base_name = "{}_{}".format(prefix, timestamp)
        file_path = os.path.join(target_directory, base_name + ".txt")
        collision_index = 1
        while os.path.exists(file_path):
            file_path = os.path.join(target_directory, "{}_{}.txt".format(base_name, collision_index))
            collision_index += 1

        saved_text = self._text_value(text)
        with open(file_path, "x", encoding="utf-8", newline="\n") as handle:
            handle.write(saved_text)

        normalized_file_path = os.path.abspath(file_path)
        return {
            "ui": {"text": ["Saved TXT: {}".format(normalized_file_path)]},
            "result": (saved_text, normalized_file_path),
        }


def _txt_file_path(directory, file_name):
    target_directory = ZFSaveTextTimestamped._resolve_directory(directory)
    stem = str(file_name or "").strip()
    if not stem:
        raise ValueError("TXT file name is required.")
    if stem.lower().endswith(".txt"):
        raise ValueError("Enter the TXT file name without the .txt extension: {}".format(stem))
    if stem in (".", "..") or "/" in stem or "\\" in stem:
        raise ValueError("TXT file name must not contain a folder path: {}".format(stem))
    return os.path.abspath(os.path.join(target_directory, stem + ".txt"))


def _scan_txt_file_names(directory):
    target_directory = ZFSaveTextTimestamped._resolve_directory(directory)
    if not os.path.isdir(target_directory):
        return target_directory, []

    files = []
    with os.scandir(target_directory) as entries:
        for entry in entries:
            if not entry.is_file() or not entry.name.lower().endswith(".txt"):
                continue
            try:
                modified_ns = entry.stat().st_mtime_ns
            except OSError:
                modified_ns = 0
            files.append((entry.name[:-4], modified_ns))
    files.sort(key=lambda item: (-item[1], item[0].casefold()))
    return target_directory, [name for name, _ in files]


def _decode_txt_bytes(data, file_path):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("gb18030")
        except UnicodeDecodeError as error:
            raise ValueError(
                "Unable to decode TXT as UTF-8, UTF-16, or GB18030: {}".format(file_path)
            ) from error


class ZFLoadTextFile:
    """Load one TXT by folder and extension-free file name."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "directory": (
                    "STRING",
                    {
                        "default": "TXT",
                        "multiline": False,
                        "tooltip": (
                            "Relative paths are resolved below the ComfyUI output folder. "
                            "Absolute local paths are also supported."
                        ),
                    },
                ),
                "file_name": (
                    [""],
                    {
                        "tooltip": "TXT file name without its .txt extension or folder path.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "file_path")
    FUNCTION = "load_text"
    CATEGORY = "ZF Helper/Text"
    DESCRIPTION = (
        "Loads one TXT from a relative ComfyUI output subfolder or an absolute local folder. "
        "The file-name field does not include the .txt extension."
    )
    SEARCH_ALIASES = [
        "ZF load text",
        "load txt",
        "读取TXT",
        "加载TXT",
        "扫描TXT文件夹",
    ]

    @classmethod
    def IS_CHANGED(cls, directory="TXT", file_name=""):
        try:
            file_path = _txt_file_path(directory, file_name)
            stat = os.stat(file_path)
            return "{}:{}".format(stat.st_mtime_ns, stat.st_size)
        except (OSError, ValueError):
            return float("NaN")

    @classmethod
    def VALIDATE_INPUTS(cls, directory="TXT", file_name=""):
        try:
            _txt_file_path(directory, file_name)
        except ValueError as error:
            return str(error)
        # Do not require the file to exist during prompt validation.  This node
        # can be connected to a lazy fallback branch which is intentionally not
        # executed.  Existence is checked in load_text() only when ComfyUI
        # actually requests this branch.
        return True

    def load_text(self, directory="TXT", file_name=""):
        file_path = _txt_file_path(directory, file_name)
        if not os.path.isfile(file_path):
            raise FileNotFoundError("TXT file not found: {}".format(file_path))
        with open(file_path, "rb") as handle:
            text = _decode_txt_bytes(handle.read(), file_path)
        return (text, file_path)


class ZFAnyFilter:
    """Apply one explicit condition and output action to arbitrary values."""

    CONDITION_EMPTY = "输入为空"
    CONDITION_NOT_EMPTY = "输入不为空"
    CONDITION_ALWAYS = "始终"
    CONDITION_CONTAINS = "文本包含任一项"
    CONDITION_NOT_CONTAINS = "文本不包含任一项"
    CONDITION_EQUALS = "文本完全等于任一项"
    CONDITION_NOT_EQUALS = "文本不等于任一项"
    CONDITION_STARTS_WITH = "文本以任一项开头"
    CONDITION_ENDS_WITH = "文本以任一项结尾"
    CONDITIONS = (
        CONDITION_EMPTY,
        CONDITION_NOT_EMPTY,
        CONDITION_ALWAYS,
        CONDITION_CONTAINS,
        CONDITION_NOT_CONTAINS,
        CONDITION_EQUALS,
        CONDITION_NOT_EQUALS,
        CONDITION_STARTS_WITH,
        CONDITION_ENDS_WITH,
    )

    OUTPUT_NONE = "无输出（None，跳过此路）"
    OUTPUT_EMPTY_TEXT = "空文本（截断后路）"
    OUTPUT_ORIGINAL = "原样输出"
    OUTPUT_REMOVE = "删除指定内容后输出"
    OUTPUT_ACTIONS = (
        OUTPUT_NONE,
        OUTPUT_EMPTY_TEXT,
        OUTPUT_ORIGINAL,
        OUTPUT_REMOVE,
    )

    TEXT_CONDITIONS = frozenset(
        (
            CONDITION_CONTAINS,
            CONDITION_NOT_CONTAINS,
            CONDITION_EQUALS,
            CONDITION_NOT_EQUALS,
            CONDITION_STARTS_WITH,
            CONDITION_ENDS_WITH,
        )
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "condition": (
                    list(cls.CONDITIONS),
                    {
                        "default": cls.CONDITION_EMPTY,
                        "tooltip": "Choose when the output action is applied.",
                    },
                ),
                "output_action": (
                    list(cls.OUTPUT_ACTIONS),
                    {
                        "default": cls.OUTPUT_NONE,
                        "tooltip": "Choose the result produced when the condition matches.",
                    },
                ),
                "filter_content": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "One literal word, phrase, or symbol per line. Regular expressions are not used.",
                    },
                ),
                "case_sensitive": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Whether text matching distinguishes uppercase and lowercase letters.",
                    },
                ),
            },
            "optional": {
                "value": (
                    ZF_ANY_TYPE,
                    {
                        "forceInput": True,
                        "tooltip": "Accepts any ComfyUI value, including an empty list.",
                    },
                ),
            },
        }

    RETURN_TYPES = (ZF_ANY_TYPE,)
    RETURN_NAMES = ("value",)
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "filter_value"
    CATEGORY = "ZF Helper/Flow"
    DESCRIPTION = (
        "Applies one condition and output action to arbitrary ComfyUI values. None lets an Any Switch "
        "skip the route, while an empty string intentionally stops it on that route."
    )
    SEARCH_ALIASES = [
        "ZF any filter",
        "safe any switch input",
        "empty list guard",
        "任意过滤",
        "文本过滤",
        "过滤嘴",
        "空列表保护",
    ]

    @staticmethod
    def _first(value, default):
        if isinstance(value, (list, tuple)):
            return value[0] if value else default
        return default if value is None else value

    @staticmethod
    def _is_empty(value):
        if value is None:
            return True
        if isinstance(value, str):
            return not value.strip()
        if isinstance(value, (bytes, bytearray, list, tuple, dict, set, frozenset)):
            return len(value) == 0
        if isinstance(value, torch.Tensor):
            return value.numel() == 0
        if isinstance(value, np.ndarray):
            return value.size == 0
        return False

    @staticmethod
    def _rules(text, case_sensitive):
        rules = tuple(dict.fromkeys(line.strip() for line in text.splitlines() if line.strip()))
        if case_sensitive:
            return rules, rules
        return rules, tuple(rule.casefold() for rule in rules)

    @classmethod
    def _matches(cls, value, condition, normalized_rules, case_sensitive):
        if condition == cls.CONDITION_ALWAYS:
            return True
        if condition == cls.CONDITION_EMPTY:
            return cls._is_empty(value)
        if condition == cls.CONDITION_NOT_EMPTY:
            return not cls._is_empty(value)
        if condition not in cls.TEXT_CONDITIONS or not isinstance(value, str) or not normalized_rules:
            return False

        text = value.strip()
        if not case_sensitive:
            text = text.casefold()
        if condition == cls.CONDITION_CONTAINS:
            return any(rule in text for rule in normalized_rules)
        if condition == cls.CONDITION_NOT_CONTAINS:
            return all(rule not in text for rule in normalized_rules)
        if condition == cls.CONDITION_EQUALS:
            return text in normalized_rules
        if condition == cls.CONDITION_NOT_EQUALS:
            return text not in normalized_rules
        if condition == cls.CONDITION_STARTS_WITH:
            return text.startswith(normalized_rules)
        if condition == cls.CONDITION_ENDS_WITH:
            return text.endswith(normalized_rules)
        return False

    @staticmethod
    def _removal_pattern(rules, case_sensitive):
        if not rules:
            return None
        flags = 0 if case_sensitive else re.IGNORECASE
        alternatives = "|".join(re.escape(rule) for rule in sorted(rules, key=len, reverse=True))
        return re.compile(alternatives, flags)

    @classmethod
    def _apply_action(cls, value, output_action, removal_pattern):
        if output_action == cls.OUTPUT_NONE:
            return None
        if output_action == cls.OUTPUT_EMPTY_TEXT:
            return ""
        if output_action == cls.OUTPUT_REMOVE and isinstance(value, str) and removal_pattern is not None:
            return removal_pattern.sub("", value)
        return value

    def filter_value(
        self,
        condition=CONDITION_EMPTY,
        output_action=OUTPUT_NONE,
        filter_content="",
        case_sensitive=True,
        value=None,
    ):
        condition = str(self._first(condition, self.CONDITION_EMPTY))
        output_action = str(self._first(output_action, self.OUTPUT_NONE))
        filter_content = str(self._first(filter_content, "") or "")
        case_sensitive = bool(self._first(case_sensitive, True))

        rules, normalized_rules = self._rules(filter_content, case_sensitive)
        removal_pattern = (
            self._removal_pattern(rules, case_sensitive)
            if output_action == self.OUTPUT_REMOVE
            else None
        )
        values = list(value) if isinstance(value, (list, tuple)) else [value]
        if not values:
            values = [None]

        result = [
            self._apply_action(item, output_action, removal_pattern)
            if self._matches(item, condition, normalized_rules, case_sensitive)
            else item
            for item in values
        ]
        return (result or [None],)


class ZFMultiTextSwitch:
    """A front-end driven single-choice text router with deterministic fallback."""

    @classmethod
    def INPUT_TYPES(cls):
        optional = {
            "text_{}".format(index): (
                "STRING",
                {
                    "forceInput": True,
                    "lazy": True,
                    "tooltip": "Text route {}. Only this route executes when selected.".format(index),
                },
            )
            for index in range(1, MAX_TEXT_SWITCH_INPUTS + 1)
        }
        return {
            "required": {
                "input_count": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": MAX_TEXT_SWITCH_INPUTS,
                        "step": 1,
                        "tooltip": "Number of visible text routes (1-32).",
                    },
                ),
                "selected": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "max": MAX_TEXT_SWITCH_INPUTS,
                        "step": 1,
                        "tooltip": "Active route. 0 is an explicit empty-text output; the node UI stores this value through its route buttons.",
                    },
                ),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("text", "selected_index")
    FUNCTION = "select"
    CATEGORY = "ZF Helper/Text"
    DESCRIPTION = (
        "Shows a configurable number of text inputs and executes exactly the selected route. "
        "No automatic fallback or content guessing is performed."
    )
    SEARCH_ALIASES = ["ZF multi text switch", "text router", "multi route text", "多路文本切换"]

    @staticmethod
    def _requested_route(input_count, selected):
        count = max(1, min(MAX_TEXT_SWITCH_INPUTS, int(input_count)))
        requested = int(selected)
        if requested == 0:
            return 0
        return max(1, min(count, requested))

    def check_lazy_status(self, input_count, selected, **kwargs):
        requested = self._requested_route(input_count, selected)
        if requested == 0:
            return []
        key = "text_{}".format(requested)
        return [key] if key in kwargs and kwargs[key] is None else []

    def select(self, input_count, selected, **kwargs):
        requested = self._requested_route(input_count, selected)
        if requested == 0:
            return ("", 0)
        requested_value = str(kwargs.get("text_{}".format(requested), "") or "")
        return (requested_value, requested)


NODE_CLASS_MAPPINGS = {
    "ZFEasySizeImage": ZFEasySizeImage,
    "ZFEasySizeSettings": ZFEasySizeSettings,
    "ZFResolutionSelector": ZFResolutionSelector,
    "LoadLatentFromPath": LoadLatentFromPath,
    "LoadLatentsFromFolderPath": LoadLatentsFromFolderPath,
    "LoadTensorLatentFromPath": LoadTensorLatentFromPath,
    "LoadTensorLatentsFromFolderPath": LoadTensorLatentsFromFolderPath,
    "ZHSaveImageNoMetadata": ZHSaveImageNoMetadata,
    "ZFSaveTextTimestamped": ZFSaveTextTimestamped,
    "ZFLoadTextFile": ZFLoadTextFile,
    "ZFAnyFilter": ZFAnyFilter,
    "ZFMultiTextSwitch": ZFMultiTextSwitch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZFEasySizeImage": "ZF 简易尺寸（图像）",
    "ZFEasySizeSettings": "ZF 简易尺寸",
    "ZFResolutionSelector": "ZF Resolution Selector",
    "LoadLatentFromPath": "ZF Load Single Latent",
    "LoadLatentsFromFolderPath": "ZF Load Latent Folders",
    "LoadTensorLatentFromPath": "ZF Load Single Tensor Latent",
    "LoadTensorLatentsFromFolderPath": "ZF Load Tensor Latent Folders",
    "ZHSaveImageNoMetadata": "ZH Save Image",
    "ZFSaveTextTimestamped": "ZF Save TXT (Timestamp)",
    "ZFLoadTextFile": "ZF Load TXT",
    "ZFAnyFilter": "ZF Any Filter",
    "ZFMultiTextSwitch": "ZF Multi Text Switch",
}
