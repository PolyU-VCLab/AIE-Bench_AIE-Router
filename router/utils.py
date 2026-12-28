# utils.py
# =============================================================================
#  Shared low-level helpers for the AIE-Router pipeline:
#    - extract_json / pil_to_base64        (LLM output parsing, image encoding)
#    - call_real_grounded_sam_tool         (segmentation worker client)
#    - call_real_editing_tool              (editing worker client)
# =============================================================================
import io
import re
import json
import time
import base64
import requests
from io import BytesIO
from typing import List, Optional

import numpy as np
from PIL import Image
import pycocotools.mask as mask_util

def extract_json(text: str) -> Optional[dict]:
    if not text: return None
    text = re.sub(r"```(?:json)?", "", text).replace("```", "")
    start = text.find("{")
    if start < 0: return None
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                blob = text[start:i+1]
                try: return json.loads(blob)
                except Exception:
                    try:
                        blob2 = re.sub(r"(?<=\{|,)\s*'([^']+)'\s*:", r'"\1":', blob)
                        return json.loads(blob2)
                    except Exception: return None
    return None


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def call_real_grounded_sam_tool(controller_addr: str, image: Image.Image, caption: str, save_path: str = None) -> Image.Image:
    tool_model_name = "grounded_sam"
    try:
        ret = requests.post(controller_addr + "/get_worker_address", json={"model": tool_model_name})
        worker_addr = ret.json().get("address", "")
    except Exception as e: raise RuntimeError(f"[Error] Failed to connect to controller at {controller_addr}: {e}")
    if not worker_addr: raise RuntimeError(f"[Error] No available workers for {tool_model_name}")

    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode()
    datas = {"image": img_b64, "caption": caption, "box_threshold": 0.3, "text_threshold": 0.25}
    
    tic = time.time()
    response = requests.post(worker_addr + "/worker_generate", headers={"User-Agent": "Editing Client"}, json=datas)
    print(f"      [Tool API] grounded_sam finished in {time.time() - tic:.3f}s")
    
    if response.status_code == 200:
        result = response.json()
        if "error_code" in result and result["error_code"] != 0: raise RuntimeError(f"[Worker Error]: {result.get('text')}")
        masks_rle = result.get("masks_rle", [])
        logits = result.get("logits", [])
        if not masks_rle or not logits:
            print("      [Tool API Warning] grounded_sam returned no masks. Returning empty mask.")
            return Image.new("L", image.size, 0)
        max_idx = logits.index(max(logits))
        best_mask_rle = masks_rle[max_idx]
        if isinstance(best_mask_rle["counts"], str): best_mask_rle["counts"] = best_mask_rle["counts"].encode("utf-8")
        m = mask_util.decode(best_mask_rle)
        if m.ndim == 3: m = m[:, :, 0]
        mask_img = Image.fromarray((m * 255).astype(np.uint8), mode="L")
        if save_path: mask_img.save(save_path)
        return mask_img
    else: raise RuntimeError(f"[HTTP Error] {response.status_code}: {response.text}")


def call_real_editing_tool(controller_addr: str, tool_model_name: str, images: List[Image.Image], masks: List[Optional[Image.Image]], instruction: str, save_path: str = None) -> Image.Image:
    try:
        ret = requests.post(controller_addr + "/get_worker_address", json={"model": tool_model_name})
        worker_addr = ret.json().get("address", "")
    except Exception as e: raise RuntimeError(f"[Error] Failed to connect to controller at {controller_addr}: {e}")
    if not worker_addr: raise RuntimeError(f"[Error] No available workers for {tool_model_name}")

    image_and_mask_list = []
    layout_tracker = []
    num_images = len(images)
    
    for i, (img, msk) in enumerate(zip(images, masks)):
        img_buf = BytesIO()
        img.save(img_buf, format="PNG")
        image_and_mask_list.append(base64.b64encode(img_buf.getvalue()).decode())
        layout_tracker.append(f"img{i+1}")
        if num_images == 1 and msk is not None:
            msk_buf = BytesIO()
            msk.save(msk_buf, format="PNG")
            image_and_mask_list.append(base64.b64encode(msk_buf.getvalue()).decode())
            layout_tracker.append(f"mask{i+1}")

    print(f"      [Debug] editing_model payload layout: [{', '.join(layout_tracker)}]")
    datas = {"model": tool_model_name, "images": image_and_mask_list, "instruction": instruction}

    tic = time.time()
    response = requests.post(worker_addr + "/worker_generate", headers={"User-Agent": "Editing Client"}, json=datas)
    print(f"      [Tool API] editing_model ({tool_model_name}) finished in {time.time() - tic:.3f}s")
    
    if response.status_code == 200:
        result = response.json()
        if result.get("error_code") == 0 and result.get("image"):
            output_img = Image.open(BytesIO(base64.b64decode(result.get("image")))).convert("RGB")
            if save_path: output_img.save(save_path)
            return output_img
        else: raise RuntimeError(f"[Worker Error]: {result.get('text')}")
    else: raise RuntimeError(f"[HTTP Error] {response.status_code}: {response.text}")
