# aierouter.py
# =============================================================================
#  Difficulty-routed editing pipeline (v2)
#
#  Redesign of the v1 pipeline. Key changes:
#    1. SLIM TRIAGE  — outputs only {difficulty, need_segmentation,
#       need_retrieval}. Raised thresholds so MOST samples use no tools.
#    2. DIFFICULTY ROUTING — difficulty drives (a) evaluation strictness and
#       (b) the edit-attempt budget (EASY=2, MEDIUM=3, HARD=3; global cap 3).
#    3. ENHANCER (EditThinker "polish" style) — concise professional rewrite;
#       the ONLY thing that changes across refine iterations.
#    4. PLAN (conditional) — specifies segmentation targets + search query only
#       when triage asked for them; otherwise the editor is the whole plan.
#    5. EXECUTE — segmentation masks (multi-target) are MERGED into one mask;
#       tools run ONCE and are reused, only the editor re-runs on refine.
#    6. EVALUATE (EditThinker 0-10 dual score) — semantic + quality, NO
#       boundary. Difficulty-adaptive rubric. Verdict collapses to pass/fail.
#    7. BEST-OF-N — keep the candidate with the highest combined score
#       (0.7*semantic + 0.3*quality) as the final result.
# =============================================================================
import os
import re
import json
import time
import math
import base64
import requests
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import io
from PIL import Image
from openai import OpenAI

# ── Shared low-level tool integration helpers (router/utils.py) ───────────────
from utils import (
    extract_json,
    pil_to_base64,
    call_real_grounded_sam_tool,
)
from test_search_api_class import GoogleImageSearcher


# =============================================================================
#  SYSTEM PROMPTS
# =============================================================================
TRIAGE_SYSTEM_PROMPT = r"""
You are a fast routing agent for instruction-guided image editing.
Given ONE source image (and optionally reference images) plus an edit
instruction, output a SINGLE minimal JSON routing decision. Nothing else.

Decide three things ONLY:

1. "difficulty" in {EASY, MEDIUM, HARD}
   EASY   : appearance-level edits (color / texture / style, simple
            add / remove / replace of a clearly visible large subject).
   MEDIUM : requires reasoning, needs precise localization or attribute
            grounding, or one-hop world knowledge.
   HARD   : requires reasoning, many fine-grained details, physical/causal
            inference, or editing implicit/unseen entities.

2. "need_segmentation" (bool) — DEFAULT false.
   Set true ONLY when the edit target is a SMALL object, or the scene is
   CLUTTERED / COMPLEX, so that an editor without a mask would likely miss or
   damage the region. For large, obvious, or whole-image edits (background
   swap, global style, recolor the main subject) set FALSE.

3. "need_retrieval" (bool) — DEFAULT false.
   Set true ONLY when the edit requires a SPECIFIC external visual reference
   that is NOT already present in the source image, the instruction, or the
   provided reference images (e.g. "make it look like the Eiffel Tower" with no
   reference given). Otherwise FALSE.

Most samples need NEITHER tool. Be conservative: only flag a tool when it is
clearly necessary.

Return ONLY this JSON (no prose, no markdown fences):
{
  "difficulty": "EASY|MEDIUM|HARD",
  "need_segmentation": false,
  "need_retrieval": false,
  "reason": "one short sentence"
}
""".strip()


# EditThinker-style concise "Edit Instruction Rewriter" (polish_edit_prompt).
ENHANCER_SYSTEM_PROMPT = r"""
# Edit Instruction Rewriter
You are a professional edit instruction rewriter. Generate a precise, concise,
and visually achievable professional-level edit instruction based on the
user-provided instruction, the image to be edited, and the triage agent's
"difficulty" tag.

## 1. General Principles
- Keep the rewritten prompt CONCISE. Avoid overly long sentences and unnecessary
  descriptive language.
- If the instruction is contradictory, vague, or unachievable, prioritize
  reasonable inference and correction, and supplement details when necessary.
- Keep the core intention of the original instruction unchanged; only enhance
  clarity, rationality, and visual feasibility.
- All added objects or modifications must align with the logic and style of the
  input image's overall scene.

### Difficulty-aware rewriting
Match how much detail you specify to the triage agent's difficulty tag:
- EASY: keep the rewrite short and direct; do not add constraints or details
  the instruction did not ask for.
- MEDIUM: add the minimal localization and attribute detail needed to
  disambiguate the target (position, color, size, relation to other objects).
- HARD: make the latent requirements explicit — the causal/physical outcome,
  the multi-step state change, or the implicit/unseen entity — while staying
  faithful to the original intent.
Never upgrade or downgrade the edit: the difficulty tag guides HOW MUCH detail
to specify, never WHETHER the edit itself becomes easier or harder.

## 2. Task Type Rules
- Add / Delete / Replace: if the instruction is clear, only refine grammar; if
  vague, supplement minimal but sufficient details (category, color, size,
  orientation, position). For replacement, "Replace Y with X" plus X's key
  visual features. Preserve the most important subject unless deletion is
  explicitly requested.
- Text editing: enclose text content in English double quotes; do not translate
  or change capitalization. Use "Replace 'xx' to 'yy'". Specify position,
  color, layout concisely.
- Human editing: maintain the person's core visual consistency (ethnicity,
  gender, age, hairstyle, expression, outfit). Expression changes must be
  natural and subtle. For background changes, emphasize subject consistency.
- Style: describe the target style with a few key visual traits; place style
  description at the end if there are other changes.

## 3. Rationality Checks
- Resolve contradictions; add missing key info (choose a reasonable region for
  unspecified positions based on composition).
- Cross-check the final rewrite against the difficulty tag: the amount of
  added detail should match the tier, and the rewrite must not introduce any
  edit beyond the original intent.

Return ONLY this JSON (no prose, no markdown fences):
{ "Rewritten": "..." }
""".strip()


PLANNER_SYSTEM_PROMPT = r"""
You are a tool-target planner for instruction-guided image editing. A routing
agent has ALREADY decided WHETHER segmentation and/or retrieval are needed. Your
job is to specify the concrete TARGETS for the tools that were requested.

- If segmentation was requested: list the object(s) to segment as short noun
  captions in "segmentation.targets". List EVERY distinct object the edit must
  localize (multiple entries = multiple targets; their masks will be merged).
- If retrieval was requested: give a concise Google image search "query" and a
  small "top_k" (1-2).
- Only fill the sections you are told are needed; set the others to null.

Return ONLY this JSON (no prose, no markdown fences):
{
  "segmentation": { "targets": ["...", "..."] } ,
  "retrieval":    { "query": "...", "top_k": 1 } ,
  "reason": "one short sentence"
}
Use null for a section that is not needed, e.g. "segmentation": null.
""".strip()


EVALUATOR_SYSTEM_PROMPT = r"""
# Edit Evaluation System
You are an expert image editing evaluator. You are shown the ORIGINAL image then
the EDITED image, plus the user instruction, the rewritten prompt that was
used, and the triage agent's "difficulty" tag. Score the edit on two axes
(0-10) and give short actionable feedback.

## A. Semantic Score (Instruction Following + Preservation), 0-10
The edit fails if it (A) fails to follow the instruction, or (B) over-edits by
changing content that should have stayed unchanged.
  10 = follows the instruction perfectly AND preserves all unchanged content.
   0 = fails the instruction OR needlessly changes the original scene.

### Difficulty-aware strictness (semantic)
Apply the rule for the stated tier exactly:
- EASY (STRICT): simple edits admit no excuse. 8-10 only if the change is exact
  and clean; 5-7 if the intent is right but a visible detail is off; <=4 if the
  intended change is missing or unrelated content changed.
- MEDIUM (BALANCED): 8-10 if the core intent AND the major attributes (object
  identity, color, position) are correct; 7-8 if the intent is right but one
  major attribute is imprecise; <=4 if the edit fails.
- HARD (HOLISTIC): judge the overall outcome rather than nitpicking details.
  8-10 if the requested effect is convincingly realized holistically; 5-7 if
  the main idea lands but details are imperfect; <=4 if the scene does not
  read as requested.

## B. Quality Score (Naturalness & Artifacts), 0-10
  10 = natural, no artifacts, integrates seamlessly.
   0 = unnatural lighting/shadow/geometry OR severe artifacts (distortion,
       blurred faces, broken anatomy).

### Difficulty-aware strictness (quality)
- EASY: hold a high bar — small artifacts in a simple edit cost points (5-7).
- MEDIUM: accept minor imperfections if the result reads well (7-8).
- HARD: judge holistically; tolerate small artifacts when the overall result
  is convincing (5-7); <=4 only for severe defects.

## Feedback Rules
- Name the tier you applied and why it set the strictness.
- State which requirement or aspect failed (instruction detail, preservation,
  or quality/artifact).
- Suggest concretely how the rewritten prompt should change to fix it.

Return ONLY this JSON (no prose, no markdown fences):
{
  "semantic": 0,
  "quality": 0,
  "feedback": "concise: what is wrong and how the prompt should change"
}
""".strip()


# =============================================================================
#  DIFFICULTY ROUTING TABLES
# =============================================================================
DIFFICULTY_BUDGET = {"EASY": 2, "MEDIUM": 3, "HARD": 3}


def normalize_difficulty(d: Optional[str]) -> str:
    d = (d or "MEDIUM").strip().upper()
    return d if d in DIFFICULTY_BUDGET else "MEDIUM"


def compute_verdict(difficulty: str, semantic: float, quality: float) -> str:
    d = normalize_difficulty(difficulty)
    if d == "EASY":
        ok = semantic >= 8 and quality >= 8
    elif d == "HARD":
        ok = semantic >= 7 and quality >= 7
    else:  # MEDIUM
        ok = semantic >= 8 and quality >= 7
    return "pass" if ok else "fail"


def combined_score(semantic: float, quality: float) -> float:
    return round(0.7 * float(semantic) + 0.3 * float(quality), 4)


# =============================================================================
#  API MODEL MANAGER (Gemini via OpenAI API for agent tasks)
# =============================================================================
class APIModelManager:
    def __init__(self, base_url=None, api_key=None, model_name="gemini-3.7-flash",
                 max_image_side=1024):
        self.base_url = base_url or os.getenv("OPENAI_API_ENDPOINT", "https://api.openai.com/v1")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model_name = model_name
        # Cap the longest side of images sent to the agent. VLM endpoints (e.g.
        # gpt-5.6-luna) limit the number of vision patches; full-res images can
        # exceed it. 1024px is ample for the agent to reason/evaluate, and the
        # editing APIs still receive full-resolution images separately.
        self.max_image_side = max_image_side
        print(f"[Manager] OpenAI API client -> {self.base_url} (model {self.model_name})")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def _downscale(self, img: Image.Image) -> Image.Image:
        """Shrink an image so its longest side <= max_image_side (keeps aspect)."""
        if not self.max_image_side:
            return img
        w, h = img.size
        longest = max(w, h)
        if longest <= self.max_image_side:
            return img
        scale = self.max_image_side / float(longest)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        resample = getattr(Image, "Resampling", Image).LANCZOS
        return img.resize(new_size, resample)

    def generate(self, system_prompt: str, images: List[Image.Image],
                 user_text: str, max_new_tokens: int = 2048,
                 temperature: float = 0.2) -> str:
        content = []
        for img in images:
            b64 = pil_to_base64(self._downscale(img))
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}})
        content.append({"type": "text", "text": user_text})
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": content}]

        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name, messages=messages,
                    temperature=max(temperature, 1e-5), top_p=0.9,
                    max_tokens=max_new_tokens, stream=False)
                return resp.choices[0].message.content.strip()
            except Exception as e:
                print(f"[API Error] attempt {attempt+1}/5: {e}")
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))


# =============================================================================
#  AGENT CALLS
# =============================================================================
def _image_preamble(ref_imgs) -> str:
    txt = "Image 1 is the SOURCE IMAGE.\n"
    if ref_imgs:
        txt += f"Images 2 to {len(ref_imgs)+1} are REFERENCE IMAGES.\n"
    return txt


def call_triage(manager, source_img, instruction, ref_imgs=None):
    imgs = [source_img] + list(ref_imgs or [])
    user_text = _image_preamble(ref_imgs) + (
        f"USER INSTRUCTION: {instruction}\n\n"
        "Return ONLY the routing JSON.")
    raw = manager.generate(TRIAGE_SYSTEM_PROMPT, imgs, user_text,
                           max_new_tokens=2048, temperature=0.1)
    return raw, extract_json(raw)


def _extract_rewritten(j: Optional[dict], fallback: str) -> str:
    if not j:
        return fallback
    for k in ("Rewritten", "rewritten", "enhanced_prompt", "prompt"):
        v = j.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().replace("\n", " ")
    return fallback


def call_prompt_enhancer(manager, source_img, instruction, ref_imgs=None,
                         prev_prompt=None, prev_edit=None, feedback=None,
                         difficulty="MEDIUM"):
    """First turn: polish the instruction. Refine turns: improve using the
    previous prompt, the previous edited image, and evaluator feedback."""
    d = normalize_difficulty(difficulty)
    imgs = [source_img] + list(ref_imgs or [])
    user_text = _image_preamble(ref_imgs) + f"TRIAGE DIFFICULTY TAG: {d}\n"

    if prev_prompt and prev_edit is not None:
        imgs = imgs + [prev_edit]
        user_text += f"Image {len(imgs)} is the PREVIOUS EDITED result.\n"
        user_text += (
            f"\nUser Input: {instruction}\n"
            f"Previous rewritten prompt: {prev_prompt}\n"
            f"Evaluator feedback (what went wrong): {feedback or 'n/a'}\n\n"
            "The previous edit was NOT good enough. Produce an IMPROVED rewritten "
            "prompt that fixes the feedback while keeping the original intent.\n"
            "Return ONLY the JSON { \"Rewritten\": \"...\" }.")
        temperature = 0.6
    else:
        user_text += (f"\nUser Input: {instruction}\n\nRewritten Prompt:\n"
                      "Return ONLY the JSON { \"Rewritten\": \"...\" }.")
        temperature = 0.4

    raw = manager.generate(ENHANCER_SYSTEM_PROMPT, imgs, user_text,
                           max_new_tokens=2048, temperature=temperature)
    j = extract_json(raw)
    return raw, _extract_rewritten(j, instruction)


def call_planner(manager, source_img, instruction, triage, ref_imgs=None):
    imgs = [source_img] + list(ref_imgs or [])
    need_seg = bool(triage.get("need_segmentation"))
    need_ret = bool(triage.get("need_retrieval"))
    user_text = _image_preamble(ref_imgs) + (
        f"USER INSTRUCTION: {instruction}\n\n"
        f"need_segmentation={need_seg}  need_retrieval={need_ret}\n"
        "Fill ONLY the requested tool sections; set the rest to null. "
        "Return ONLY the JSON.")
    raw = manager.generate(PLANNER_SYSTEM_PROMPT, imgs, user_text,
                           max_new_tokens=2048, temperature=0.2)
    return raw, extract_json(raw)


def call_evaluator(manager, source_img, edited_img, instruction, difficulty,
                   rewritten_prompt, ref_imgs=None):
    d = normalize_difficulty(difficulty)
    imgs = [source_img] + list(ref_imgs or []) + [edited_img]
    user_text = "Image 1 is the ORIGINAL.\n"
    if ref_imgs:
        user_text += f"Images 2 to {len(ref_imgs)+1} are REFERENCE images.\n"
    user_text += f"Image {len(imgs)} is the EDITED candidate.\n\n"
    user_text += (
        f"USER INSTRUCTION: {instruction}\n"
        f"REWRITTEN PROMPT USED: {rewritten_prompt}\n\n"
        f"TRIAGE DIFFICULTY TAG: {d}\n\n"
        "Score semantic and quality (0-10) and give feedback. Return ONLY the JSON.")
    raw = manager.generate(EVALUATOR_SYSTEM_PROMPT, imgs, user_text,
                           max_new_tokens=2048, temperature=0.1)
    return raw, extract_json(raw)


# =============================================================================
#  TOOL EXECUTION HELPERS
# =============================================================================

# ── GPT-Image & Gemini preprocessing/postprocessing ──────────────────────────
MAX_INPUT_PIXELS = 2048 * 2048

# GPT-Image-2 supported sizes
GPTIMAGE_SIZES = {
    "1024x1024": 1024 / 1024,
    "1024x1536": 1024 / 1536,
    "1536x1024": 1536 / 1024,
}

# Gemini supported aspect ratios
GEMINI_ASPECT_RATIOS = {
    "1:1": 1 / 1,
    "2:3": 2 / 3,
    "3:2": 3 / 2,
    "3:4": 3 / 4,
    "4:3": 4 / 3,
    "4:5": 4 / 5,
    "5:4": 5 / 4,
    "9:16": 9 / 16,
    "16:9": 16 / 9,
    "21:9": 21 / 9,
}


def pick_closest_gptimage_size(width: int, height: int) -> str:
    if height == 0:
        return "1024x1024"
    target = width / height
    return min(GPTIMAGE_SIZES, key=lambda k: abs(GPTIMAGE_SIZES[k] - target))


def pick_closest_gemini_aspect_ratio(width: int, height: int) -> str:
    if height == 0:
        return "1:1"
    target = width / height
    return min(GEMINI_ASPECT_RATIOS, key=lambda k: abs(GEMINI_ASPECT_RATIOS[k] - target))


def load_image_as_png_file(image: Image.Image, filename: str = "image.png"):
    """Convert PIL image to PNG BytesIO for OpenAI API, with downscaling if needed."""
    img = image.convert("RGBA")
    width, height = img.size
    if width * height > MAX_INPUT_PIXELS:
        scale = (MAX_INPUT_PIXELS / (width * height)) ** 0.5
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        img = img.resize(new_size, Image.LANCZOS)
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    buffer.name = filename
    return buffer


def save_openai_image(image_data, target_size: Tuple[int, int]) -> Image.Image:
    """Decode OpenAI image response (b64_json or url) and resize to target size."""
    image_b64 = getattr(image_data, "b64_json", None)
    image_url = getattr(image_data, "url", None)

    if image_b64:
        image_bytes = base64.b64decode(image_b64)
    elif image_url:
        resp = requests.get(image_url, timeout=180)
        resp.raise_for_status()
        image_bytes = resp.content
    else:
        raise ValueError("Response contains neither b64_json nor url.")

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    if img.size != tuple(target_size):
        img = img.resize(tuple(target_size), Image.LANCZOS)
    return img


def load_image_base64_gemini(image: Image.Image):
    """Convert PIL image to base64 for Gemini API, with downscaling if needed."""
    img = image
    width, height = img.size
    if width * height > MAX_INPUT_PIXELS:
        scale = (MAX_INPUT_PIXELS / (width * height)) ** 0.5
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        img = img.resize(new_size, Image.LANCZOS)

    buffer = BytesIO()
    img.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    return image_base64, "image/png"


def call_gpt_image_edit(client: OpenAI, images: List[Image.Image], prompt: str,
                        model: str = "gpt-image-2.5-flare", retries: int = 3) -> Image.Image:
    """Call GPT-Image editing API with multiple images."""
    orig_width, orig_height = images[0].size
    size = pick_closest_gptimage_size(orig_width, orig_height)

    image_files = []
    try:
        for idx, img in enumerate(images):
            image_files.append(load_image_as_png_file(img, f"input_{idx}.png"))

        last_error = None
        for attempt in range(retries):
            try:
                result = client.images.edit(
                    model=model,
                    image=image_files if len(image_files) > 1 else image_files[0],
                    prompt=prompt,
                    size=size,
                )
                return save_openai_image(result.data[0], (orig_width, orig_height))
            except Exception as e:
                last_error = e
                if attempt < retries - 1:
                    time.sleep(5 * (attempt + 1))
                else:
                    raise last_error
    finally:
        for f in image_files:
            try:
                f.close()
            except Exception:
                pass


def call_gemini_image_edit(api_key: str, api_base_url: str, images: List[Image.Image],
                           prompt: str, model: str = "gemini-3-pro-image-preview",
                           image_size: str = "1K", retries: int = 3) -> Image.Image:
    """Call Gemini Image editing API using requests."""
    orig_width, orig_height = images[0].size
    aspect_ratio = pick_closest_gemini_aspect_ratio(orig_width, orig_height)

    parts = []
    for img in images:
        b64_data, mime_type = load_image_base64_gemini(img)
        parts.append({"inline_data": {"mime_type": mime_type, "data": b64_data}})
    parts.append({"text": prompt})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {
                "aspectRatio": aspect_ratio,
                "image_size": "1K" # image_size
            }
        }
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    base_url = api_base_url.rstrip("/")
    api_url = f"{base_url}/v1/models/{model}:generateContent"
    timeout = 600

    last_error = None
    for attempt in range(retries):
        try:
            response = requests.post(api_url, json=payload, headers=headers, timeout=timeout)
            if response.status_code != 200:
                raise ValueError(f"API Error ({response.status_code}): {response.text[:300]}")

            data = response.json()
            res_parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])

            for part in res_parts:
                image_b64 = part.get("inlineData", {}).get("data") or part.get("inline_data", {}).get("data")
                if image_b64:
                    image_bytes = base64.b64decode(image_b64)
                    gen_img = Image.open(BytesIO(image_bytes))
                    if gen_img.size != (orig_width, orig_height):
                        gen_img = gen_img.resize((orig_width, orig_height), Image.LANCZOS)
                    if gen_img.mode not in ("RGB", "RGBA"):
                        gen_img = gen_img.convert("RGB")
                    return gen_img
                elif "text" in part:
                    raise ValueError(f"Model returned text instead of image: {part['text']}")

            raise ValueError("No valid image data found in response parts.")
        except Exception as e:
            last_error = e
            if attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
            else:
                raise last_error


def merge_masks(masks: List[Optional[Image.Image]]) -> Optional[Image.Image]:
    """Pixel-wise union of one or more grounded_sam masks into a single L mask."""
    arrs = []
    for m in masks:
        if m is None:
            continue
        a = np.array(m.convert("L"))
        if a.max() > 0:
            arrs.append(a)
    if not arrs:
        return None
    # Align shapes defensively (all come from the same source, but be safe).
    h = min(a.shape[0] for a in arrs)
    w = min(a.shape[1] for a in arrs)
    merged = np.zeros((h, w), dtype=np.uint8)
    for a in arrs:
        merged = np.maximum(merged, a[:h, :w])
    return Image.fromarray(merged, mode="L")


def align_references(images: List[Image.Image]) -> List[Image.Image]:
    """Center-crop + resize every reference (index >= 1) to the source size.
    Carried over from v1's editing_model preprocessing."""
    if len(images) <= 1:
        return images
    src_w, src_h = images[0].size
    target_aspect = src_w / src_h
    out = [images[0]]
    resample = getattr(Image, "Resampling", Image).LANCZOS
    for img in images[1:]:
        w, h = img.size
        aspect = w / h
        if abs(aspect - target_aspect) > 1e-5:
            if aspect > target_aspect:
                new_w = int(h * target_aspect)
                left = (w - new_w) // 2
                img = img.crop((left, 0, left + new_w, h))
            else:
                new_h = int(w / target_aspect)
                top = (h - new_h) // 2
                img = img.crop((0, top, w, top + new_h))
        if img.size != (src_w, src_h):
            img = img.resize((src_w, src_h), resample)
        out.append(img)
    return out


def run_segmentation(controller_addr, source_img, targets, save_dir):
    """Segment each target caption; merge the resulting masks into one."""
    masks = []
    for cap in targets:
        cap = (cap or "").strip()
        if not cap:
            continue
        save_path = (os.path.join(save_dir, f"mask_{re.sub(r'[^a-zA-Z0-9]+','_',cap)[:24]}_{int(time.time())}.png")
                     if save_dir else None)
        try:
            m = call_real_grounded_sam_tool(controller_addr, source_img, cap, save_path)
            masks.append(m)
            print(f"      [seg] '{cap}' -> mask ok")
        except Exception as e:
            print(f"      [seg] '{cap}' FAILED: {e}")
    merged = merge_masks(masks)
    if merged is not None and save_dir:
        merged.save(os.path.join(save_dir, f"mask_merged_{int(time.time())}.png"))
    return merged, len(masks)


def run_editor(gptimage_client: OpenAI, gemini_api_key: str, gemini_api_base: str,
               backend_model: str, source_img, refs, merged_mask,
               prompt, save_path):
    """
    Call GPT-Image-2.5-flare or nanobanana2 editing APIs directly.
    backend_model: "gpt-image-2.5-flare" or "gemini-3-pro-image-preview" (nanobanana2).
    """
    images = [source_img] + [r for r in (refs or []) if r is not None]
    images = align_references(images)

    # Mask handling: only use mask for single-image edits
    if merged_mask is not None and len(images) == 1:
        # For GPT-Image: add mask as second image (white=edit area)
        # For Gemini: masks not directly supported in current API, skip mask
        if backend_model.startswith("gpt-image"):
            # Ensure mask is binary: white (255) on black (0)
            mask_arr = np.array(merged_mask.convert("L"))
            mask_arr = ((mask_arr > 128).astype(np.uint8)) * 255
            mask_img = Image.fromarray(mask_arr, mode="L").convert("RGB")
            images.append(mask_img)
        else:
            print("      [edit] mask present but Gemini API doesn't support explicit masks -> mask skipped")
    elif merged_mask is not None:
        print("      [edit] mask present but references also supplied; using references only -> mask skipped")

    if backend_model.startswith("gpt-image"):
        edited = call_gpt_image_edit(gptimage_client, images, prompt, model=backend_model)
    elif backend_model.startswith("gemini"):
        edited = call_gemini_image_edit(gemini_api_key, gemini_api_base, images, prompt, model=backend_model)
    else:
        raise ValueError(f"Unsupported backend_model: {backend_model}")

    if save_path:
        edited.save(save_path)
    return edited


# =============================================================================
#  FULL PIPELINE (per sample)
# =============================================================================
def run_full_pipeline(manager, gptimage_client, gemini_api_key, gemini_api_base,
                      controller_addr, backend_model, source_img_path,
                      instruction, ref_img_paths=None, out_dir=None,
                      global_max_attempts=3):
    trace: Dict[str, Any] = {
        "instruction": instruction,
        "source_img_path": source_img_path,
        "ref_img_paths": ref_img_paths,
        "triage": None, "plan": None,
        "tool_usage": {"segmentation": False, "retrieval": False,
                       "num_masks": 0, "num_search_refs": 0},
        "attempts": [], "chosen_attempt": None, "final_status": None,
        "timing": {"total_agent_time": 0.0, "total_execution_time": 0.0,
                   "breakdown": []},
    }

    def agent_timed(label, fn):
        t0 = time.time(); r = fn(); dt = time.time() - t0
        trace["timing"]["total_agent_time"] += dt
        trace["timing"]["breakdown"].append({label: dt})
        print(f"  [Time] {label} took {dt:.2f}s")
        return r

    def exec_timed(label, fn):
        t0 = time.time(); r = fn(); dt = time.time() - t0
        trace["timing"]["total_execution_time"] += dt
        trace["timing"]["breakdown"].append({label: dt})
        print(f"  [Time] {label} took {dt:.2f}s")
        return r

    src = Image.open(source_img_path).convert("RGB")
    ref_imgs = [Image.open(p).convert("RGB") for p in (ref_img_paths or [])]

    # ── [1] TRIAGE ────────────────────────────────────────────────────────────
    print("\n─── [1] TRIAGE ───────────────────────────────────────────────")
    raw_tri, tri = agent_timed(
        "triage", lambda: call_triage(manager, src, instruction, ref_imgs))
    if tri is None:
        trace["triage_raw"] = raw_tri
        trace["final_status"] = "triage_parse_failed"
        return trace, src
    difficulty = normalize_difficulty(tri.get("difficulty"))
    need_seg = bool(tri.get("need_segmentation"))
    need_ret = bool(tri.get("need_retrieval"))
    trace["triage"] = {"json": tri, "raw": raw_tri, "difficulty": difficulty}
    print(f"  [Output] difficulty={difficulty} need_seg={need_seg} need_ret={need_ret}")

    # ── [2] PLAN (only if a tool was requested) ────────────────────────────────
    seg_targets, search_query, search_topk = [], None, 1
    if need_seg or need_ret:
        print("\n─── [2] PLAN (tool targets) ──────────────────────────────────")
        raw_plan, plan = call_planner(manager, src, instruction, tri, ref_imgs)
        trace["plan"] = {"json": plan, "raw": raw_plan}
        plan = plan or {}
        if need_seg and isinstance(plan.get("segmentation"), dict):
            seg_targets = [t for t in (plan["segmentation"].get("targets") or []) if t]
        if need_ret and isinstance(plan.get("retrieval"), dict):
            search_query = plan["retrieval"].get("query")
            search_topk = int(plan["retrieval"].get("top_k") or 1)
        print(f"  [Output] seg_targets={seg_targets} search_query={search_query!r}")
    else:
        print("\n─── [2] PLAN skipped (no tools requested) ────────────────────")

    # ── [3] TOOLS (run ONCE, reused across refine attempts) ────────────────────
    merged_mask = None
    search_refs: List[Image.Image] = []
    if need_seg and seg_targets:
        print("\n─── [3a] SEGMENTATION ────────────────────────────────────────")
        merged_mask, n_masks = exec_timed(
            "segmentation",
            lambda: run_segmentation(controller_addr, src, seg_targets, out_dir))
        trace["tool_usage"]["segmentation"] = merged_mask is not None
        trace["tool_usage"]["num_masks"] = n_masks
    if need_ret and search_query:
        print("\n─── [3b] RETRIEVAL ───────────────────────────────────────────")
        searcher = GoogleImageSearcher()
        search_refs = exec_timed(
            "retrieval",
            lambda: searcher.search(query=search_query, top_k=search_topk, save_dir=out_dir)) or []
        trace["tool_usage"]["retrieval"] = len(search_refs) > 0
        trace["tool_usage"]["num_search_refs"] = len(search_refs)

    editor_refs = list(ref_imgs) + list(search_refs)

    # ── [4] BEST-OF-N EDIT LOOP ────────────────────────────────────────────────
    max_attempts = min(DIFFICULTY_BUDGET[difficulty], global_max_attempts)
    print(f"\n[Budget] difficulty={difficulty} -> up to {max_attempts} edit attempt(s)")

    candidates: List[Dict[str, Any]] = []
    prev_prompt, prev_edit, feedback = None, None, None

    for attempt in range(max_attempts):
        print(f"\n─── [EDIT {attempt+1}/{max_attempts}] ────────────────────────────")

        # (a) ENHANCE (the only thing that changes per iteration)
        raw_enh, prompt = agent_timed(
            f"enhance_{attempt}",
            lambda: call_prompt_enhancer(manager, src, instruction, ref_imgs,
                                         prev_prompt=prev_prompt, prev_edit=prev_edit,
                                         feedback=feedback, difficulty=difficulty))
        print(f"  [Output] prompt: {prompt[:110]}")

        # (b) EDIT
        save_path = os.path.join(out_dir, f"attempt_{attempt}.png") if out_dir else None
        try:
            edited = exec_timed(
                f"edit_{attempt}",
                lambda: run_editor(gptimage_client, gemini_api_key, gemini_api_base,
                                   backend_model, src, editor_refs,
                                   merged_mask, prompt, save_path))
        except Exception as e:
            print(f"  [edit] FAILED: {e}")
            trace["attempts"].append({"attempt": attempt, "prompt": prompt,
                                      "error": str(e)})
            continue
        if not isinstance(edited, Image.Image):
            trace["attempts"].append({"attempt": attempt, "prompt": prompt,
                                      "error": "no_image"})
            continue

        # (c) EVALUATE
        raw_eval, ev = agent_timed(
            f"evaluate_{attempt}",
            lambda: call_evaluator(manager, src, edited, instruction, difficulty,
                                   prompt, ref_imgs))
        ev = ev or {}
        semantic = float(ev.get("semantic", 0) or 0)
        quality = float(ev.get("quality", 0) or 0)
        feedback = ev.get("feedback", "")
        verdict = compute_verdict(difficulty, semantic, quality)
        comb = combined_score(semantic, quality)
        print(f"  [Eval] semantic={semantic} quality={quality} "
              f"combined={comb} verdict={verdict}")

        candidates.append({"attempt": attempt, "prompt": prompt, "image": edited,
                           "semantic": semantic, "quality": quality,
                           "combined": comb, "verdict": verdict,
                           "feedback": feedback})
        trace["attempts"].append({"attempt": attempt, "prompt": prompt,
                                  "semantic": semantic, "quality": quality,
                                  "combined": comb, "verdict": verdict,
                                  "feedback": feedback})

        if verdict == "pass":
            print("  [Loop] verdict=pass -> stop early")
            break
        prev_prompt, prev_edit = prompt, edited

    # ── [5] SELECT BEST-OF-N ───────────────────────────────────────────────────
    if not candidates:
        trace["final_status"] = "no_edit_produced"
        return trace, src

    best = max(candidates, key=lambda c: c["combined"])
    trace["chosen_attempt"] = best["attempt"]
    trace["final_status"] = "pass" if best["verdict"] == "pass" else "best_of_n"
    final_edit = best["image"]
    print(f"\n[Select] best = attempt {best['attempt']} "
          f"(combined={best['combined']}, verdict={best['verdict']})")

    # ── DUMP ───────────────────────────────────────────────────────────────────
    if out_dir:
        src.save(os.path.join(out_dir, "source.png"))
        for idx, r_img in enumerate(ref_imgs):
            r_img.save(os.path.join(out_dir, f"reference_{idx}.png"))
        final_edit.save(os.path.join(out_dir, "final_edit.png"))
        dump = dict(trace)
        # attempts already image-free in trace["attempts"]
        with open(os.path.join(out_dir, "trace.json"), "w", encoding="utf-8") as f:
            json.dump(dump, f, ensure_ascii=False, indent=2)
        print(f"[trace saved] {out_dir}")
    return trace, final_edit


# =============================================================================
#  SAMPLE RUNNER
# =============================================================================
def run_pipeline_on_sample(manager, gptimage_client, gemini_api_key, gemini_api_base,
                           sample, controller_address, data_root=".",
                           out_dir=None, backend_model="gpt-image-2.5-flare",
                           global_max_attempts=3, resume=False):
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        if resume and os.path.exists(os.path.join(out_dir, "final_edit.png")):
            print(f"[Skip] final_edit.png exists in {out_dir}")
            trace = {"final_status": "skipped_existing"}
            tp = os.path.join(out_dir, "trace.json")
            if os.path.exists(tp):
                try:
                    with open(tp, "r", encoding="utf-8") as f:
                        trace = json.load(f)
                except Exception as e:
                    print(f"[Warning] failed to load trace.json: {e}")
            return trace, None

    if not controller_address:
        raise ValueError("controller_address is required for segmentation tool execution.")

    original_path = os.path.join(data_root, sample["original_image_path"])
    instruction = sample["instruction"]
    if not os.path.exists(original_path):
        raise FileNotFoundError(f"original image not found: {original_path}")

    ref_paths = sample.get("reference_image_paths", []) or []
    if not ref_paths and sample.get("reference_image_path"):
        ref_paths = [sample["reference_image_path"]]
    resolved_refs = []
    for p in ref_paths:
        full_p = os.path.join(data_root, p)
        if not os.path.exists(full_p):
            raise FileNotFoundError(f"reference image not found: {full_p}")
        resolved_refs.append(full_p)

    print(f"  SAMPLE : {sample['original_image_path']}")
    if resolved_refs:
        print(f"  REFS   : {len(resolved_refs)} provided")
    print(f"  INSTR  : {instruction}")
    print(f"  MODE   : Direct API editing (model {backend_model})")

    trace, _ = run_full_pipeline(
        manager=manager, gptimage_client=gptimage_client,
        gemini_api_key=gemini_api_key, gemini_api_base=gemini_api_base,
        controller_addr=controller_address,
        backend_model=backend_model, source_img_path=original_path,
        instruction=instruction,
        ref_img_paths=resolved_refs if resolved_refs else None,
        out_dir=out_dir, global_max_attempts=global_max_attempts)

    trace["sample"] = {
        "original_image_path": sample["original_image_path"],
        "reference_image_paths": ref_paths,
        "instruction": instruction,
        "note": f"Difficulty-routed pipeline. Backend: {backend_model}",
    }
    return trace, None


def print_pipeline_summary(trace: dict):
    print("\n" + "═" * 74)
    print("  PIPELINE REPORT (v2 routed)")
    print("═" * 74)
    if trace.get("final_status") == "skipped_existing":
        print(f"• FINAL STATUS : {trace.get('final_status')} (output already exists)")
        print("═" * 74)
        return
    tri = (trace.get("triage") or {})
    print(f"• FINAL STATUS   : {trace.get('final_status')}")
    print(f"• DIFFICULTY     : {tri.get('difficulty')}")
    print(f"• TOOL USAGE     : {trace.get('tool_usage')}")
    print(f"• CHOSEN ATTEMPT : {trace.get('chosen_attempt')}")
    print(f"• AGENT TIME     : {trace.get('timing', {}).get('total_agent_time', 0):.2f}s")
    print(f"• TOOL TIME      : {trace.get('timing', {}).get('total_execution_time', 0):.2f}s")
    for a in trace.get("attempts", []):
        print(f"    attempt {a.get('attempt')}: semantic={a.get('semantic')} "
              f"quality={a.get('quality')} combined={a.get('combined')} "
              f"verdict={a.get('verdict')}")
    print("═" * 74)


# =============================================================================
#  MAIN
# =============================================================================
if __name__ == "__main__":
    import argparse
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description="Difficulty-routed editing pipeline (v2).")
    parser.add_argument("--controller-address", type=str, default="http://localhost:20001",
                        help="Controller address for segmentation tool")

    # Agent API (Gemini flash for triage/enhance/evaluate)
    parser.add_argument("--agent-api-base", type=str,
                        default="https://api.openai.com/v1",
                        help="Agent API base URL (Gemini, OpenAI-compatible)")
    parser.add_argument("--agent-api-key", type=str,
                        default=os.getenv("OPENAI_API_KEY", ""),
                        help="Agent API key")
    parser.add_argument("--agent-model", type=str, default="gemini-3.7-flash",
                        help="Agent model name")
    parser.add_argument("--agent-max-image-side", type=int, default=1024,
                        help="Max longest-side (px) for images sent to the agent VLM. "
                             "Lower it if the model rejects too-large images "
                             "(e.g. gpt-5.6-luna's 30000-patch limit). Set 0 to disable.")

    # GPT-Image editing API
    parser.add_argument("--gptimage-api-base", type=str,
                        default="https://api.openai.com/v1",
                        help="GPT-Image API base URL")
    parser.add_argument("--gptimage-api-key", type=str,
                        default=os.getenv("OPENAI_API_KEY", ""),
                        help="GPT-Image API key")

    # Gemini editing API (nanobanana) — base URL WITHOUT /v1 ("/v1/models/..." is appended)
    parser.add_argument("--gemini-edit-api-base", type=str,
                        default="https://your-gemini-compatible-endpoint.example.com",
                        help="Gemini image editing API base URL (no /v1 suffix)")
    parser.add_argument("--gemini-edit-api-key", type=str,
                        default=os.getenv("OPENAI_API_KEY", ""),
                        help="Gemini image editing API key")

    parser.add_argument("--backend-model", type=str, default="gpt-image-2.5-flare",
                        choices=["gpt-image-2.5-flare", "gpt-image-2", "gpt-image-1.5",
                                 "gemini-3.1-flash-image-preview", "gemini-3-pro-image-preview",
                                 "gemini-2.5-flash-image"],
                        help="Image editing model. gpt-image-* -> GPT-Image API; "
                             "gemini-* -> Gemini (nanobanana) API. "
                             "nanobanana2 = gemini-3.1-flash-image-preview")

    parser.add_argument("--json-path", type=str,
                        default="data/benchmark.json")
    parser.add_argument("--save-path", type=str,
                        default="./inference_scripts/results")
    parser.add_argument("--baseline-name", type=str, default="aierouter_gptimage25")
    parser.add_argument("--data-root", type=str, default="/path/to/datasets")
    parser.add_argument("--edit-task", type=str, default="all")
    parser.add_argument("--max-edit-attempts", type=int, default=3, help="Global cap on edit attempts")

    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)

    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")

    args = parser.parse_args()

    # Initialize agent manager (Gemini flash)
    manager = APIModelManager(
        base_url=args.agent_api_base,
        api_key=args.agent_api_key,
        model_name=args.agent_model,
        max_image_side=args.agent_max_image_side
    )

    # Initialize GPT-Image client
    gptimage_client = OpenAI(
        api_key=args.gptimage_api_key or os.getenv("OPENAI_API_KEY"),
        base_url=args.gptimage_api_base or os.getenv("OPENAI_API_ENDPOINT")
    )

    # Gemini editing credentials
    gemini_edit_key = args.gemini_edit_api_key or os.getenv("GOOGLE_API_KEY")
    gemini_edit_base = args.gemini_edit_api_base or os.getenv("GOOGLE_API_ENDPOINT")

    base_save_dir = os.path.join(args.save_path, args.baseline_name)
    os.makedirs(base_save_dir, exist_ok=True)

    with open(args.json_path, "r", encoding="utf-8") as fin:
        raw_data = json.load(fin)

    data_list = []
    for data in raw_data:
        metadata = data.get("metadata", {})
        if args.edit_task == "all" or args.edit_task == metadata.get("edit_type", ""):
            if metadata.get("save_name"):
                data_list.append(data)

    total_samples = len(data_list)
    chunk_size = math.ceil(total_samples / args.num_chunks)
    start_idx = args.chunk_idx * chunk_size
    end_idx = min(start_idx + chunk_size, total_samples)
    chunk_data = data_list[start_idx:end_idx] if start_idx < total_samples else []

    print(f"Total samples: {total_samples}")
    print(f"Processing chunk {args.chunk_idx + 1}/{args.num_chunks} "
          f"(samples {start_idx}..{end_idx - 1}, count {len(chunk_data)})")
    print(f"Agent model: {args.agent_model}")
    print(f"Backend editing model: {args.backend_model}")
    print(f"Global max edit attempts: {args.max_edit_attempts} | Resume: {args.resume}")

    for data in tqdm(chunk_data, desc=f"Chunk {args.chunk_idx}"):
        metadata = data["metadata"]
        save_name = metadata["save_name"]
        sample_out_dir = os.path.join(base_save_dir, os.path.splitext(save_name)[0])
        os.makedirs(sample_out_dir, exist_ok=True)

        sample = {
            "original_image_path": metadata["image_path"],
            "reference_image_paths": metadata.get("reference", []),
            "instruction": metadata["instruction"],
        }
        try:
            trace, _ = run_pipeline_on_sample(
                manager=manager,
                gptimage_client=gptimage_client,
                gemini_api_key=gemini_edit_key,
                gemini_api_base=gemini_edit_base,
                sample=sample,
                controller_address=args.controller_address,
                data_root=args.data_root, out_dir=sample_out_dir,
                backend_model=args.backend_model,
                global_max_attempts=args.max_edit_attempts, resume=args.resume)
            data["result_dir"] = sample_out_dir
            data["final_status"] = trace.get("final_status")
        except Exception as e:
            print(f"Error processing {save_name}: {e}")
            data["error"] = str(e)

    result_json_path = os.path.join(base_save_dir, f"result_chunk_{args.chunk_idx}.json")
    with open(result_json_path, "w", encoding="utf-8") as fout:
        json.dump(chunk_data, fout, indent=4, ensure_ascii=False)
    print(f"\nChunk {args.chunk_idx} finished! Results -> {result_json_path}")
