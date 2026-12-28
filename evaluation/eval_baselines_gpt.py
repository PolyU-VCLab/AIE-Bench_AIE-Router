# run_eval.py
# =============================================================================
#  Non-Agentic Image Editing Evaluation Pipeline (OpenAI API / GPT-5.5 Version)
# =============================================================================
import os
import io
import re
import glob
import json
import time
import math
import base64
import logging
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageFilter, ImageDraw
from openai import OpenAI

# ── 仅复用 grounded_sam tool ──────────────────────────────────────────────────
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))
from utils import call_real_grounded_sam_tool

try:
    from skimage.metrics import structural_similarity as _ssim_fn
    _HAS_SKIMAGE = True
except Exception:
    _HAS_SKIMAGE = False

# =============================================================================
#  PROGRESS LOGGER (直接打印到 stdout,集群下由 shell 重定向落盘)
# =============================================================================
LOG_LEVEL = getattr(logging, os.environ.get("EVAL_LOG_LEVEL", "INFO").upper(), logging.INFO)

log = logging.getLogger("eval_baselines")
log.setLevel(LOG_LEVEL)
if not log.handlers:
    _ch = logging.StreamHandler()
    _ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    log.addHandler(_ch)


def _fmt_hms(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"

# =============================================================================
#  GLOBAL CONFIGURATION
# =============================================================================
API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_API_ENDPOINT", "https://api.openai.com/v1")

# =============================================================================
#  UTILITIES: Base64 & JSON
# =============================================================================
def pil_to_base64(img: Image.Image, max_side: int = 1024) -> str:
    # 上传前缩放并转 JPEG：detail="low" 下模型只看 ~512px，原分辨率纯属浪费带宽，
    # 大图（如 3000px/12MB）原样 base64 会让请求体膨胀到十几 MB 并拖垮/卡死代理。
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

def extract_json(raw_text: str) -> Optional[dict]:
    text = raw_text.strip()
    # Remove markdown code blocks if present
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # fallback regex
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except:
                pass
    return None


# =============================================================================
#  API MODEL MANAGER (OpenAI API / GPT-5.5)
# =============================================================================
@dataclass
class APIModelManager:
    base_url: str = BASE_URL
    api_key: str = API_KEY
    model_name: str = "gpt-5.5"
    
    client: Any = field(default=None, init=False)

    def __post_init__(self):
        print(f"[Manager] Initializing OpenAI API client: {self.base_url} for model {self.model_name}")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url,
                             timeout=600.0, max_retries=0)

    def _generate(self, system_prompt: str, images: List[Image.Image], user_text: str,
                  max_new_tokens: int = 1024, temperature: float = 0.2) -> str:
        
        content = []
        for img in images:
            b64 = pil_to_base64(img)
            content.append({
                "type": "image_url", 
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "low"}
            })
        
        content.append({"type": "text", "text": user_text})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ]

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=max(temperature, 1e-5),
                    top_p=0.9,
                    max_tokens=max_new_tokens,
                    response_format={"type": "json_object"},
                    stream=False
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                print(f"[API Error] Attempt {attempt+1}/{max_retries} failed: {e}")
                if attempt == max_retries - 1: raise e
                time.sleep(1)


# =============================================================================
#  CONFIG
# =============================================================================
@dataclass
class EvalConfig:
    psnr_cap_db: float = 40.0
    cp_w_psnr: float = 0.4
    cp_w_ssim: float = 0.6
    boundary_band_px: int = 4          # keep 区向内收缩,避开过渡带
    overall_weights: Dict[str, float] = field(default_factory=lambda: {
        "instruction_following": 0.40,
        "image_quality": 0.30,
        "content_preservation": 0.30,
    })


CFG = EvalConfig()


# =============================================================================
#  EVAL SYSTEM PROMPTS (强制 JSON,与 pipeline 的 JSON mode 兼容)
# =============================================================================
UPSTREAM_SYSTEM_PROMPT = r"""
You are an upstream analyst for an image-editing EVALUATION pipeline.
Image 1 = SOURCE, Image 2 = RESULT. You are also given the ORIGINAL instruction.
Produce a shared structured spec for downstream evaluators.

Return ONLY this JSON (no prose, no fences):
{
  "edit_type": "local_foreground | local_background | global | mixed",
  "target_elements": [{"label":"...", "location": [x1, y1, x2, y2], "features": "brief description"}],
  "atomic_requirements": [
    {"req_id":"r1","text":"verifiable atomic check","type":"explicit|implicit","weight":1.0}
  ],
  "preservation_spec": {
    "applicable": true,
    "segment_targets": [{"label":"object to segment"}],
    "mode": "cut_targets | cut_foreground"
  }
}
Rules:
- local_background  -> mode="cut_foreground"; segment_targets = FOREGROUND objects to keep.
- local_foreground  -> mode="cut_targets";    segment_targets = the EDITED target objects.
- global            -> preservation_spec.applicable=false; segment_targets=[].
- target_elements: For EACH target object/region, provide:
  * label: short concrete noun phrase
  * location: [x1,y1,x2,y2] normalized bbox in [0,1] (e.g. [0.2,0.3,0.6,0.8])
  * features: brief visual description (color, pose, style, key attributes)
- atomic_requirements: decompose the instruction into 5-10 checkable atomic facts.
  Aim for completeness without redundancy. Target 5-10 requirements total.
- Weight scale is STRICT and discrete, importance = effort it takes to get right:
  - weight 1.0 = CORE requirement: the most critical editing requirements and essential
    content to preserve (e.g. "the man is replaced by a robot", "background becomes the
    Colosseum", "the dog must remain unchanged"). These are the primary goals.
  - weight 0.5 = AUXILIARY requirement: image quality, harmony, consistency aspects
    (e.g. "shadows match lighting", "no visible seams", "color harmony maintained").
    These requirements should NOT exceed the count of weight-1.0 requirements.
  - Use ONLY 1.0 / 0.5. At least one requirement MUST be weight 1.0.
  - Aim for 5-10 total requirements: balance core edits/preservation (weight 1.0) with
    quality/harmony checks (weight 0.5).
- Put the most important requirements first (r1 = the core edit).
- segment_targets.label MUST be a short concrete noun phrase usable by an open-vocab detector.
""".strip()


IF_SYSTEM_PROMPT = r"""
You are the Instruction Following (IF) evaluator in an image-editing evaluation
pipeline. Image 1 = SOURCE, Image 2 = RESULT. You verify whether the edited
image satisfies each atomic requirement derived from the ORIGINAL instruction.

You are given a structured spec with four fields:
- edit_type: local_foreground | local_background | global | mixed
- target_elements: edited target objects/regions, each with its normalized
  bounding box ("location") and a brief visual description ("features")
- atomic_requirements: checkable facts with weights
  (1.0 = core edits/preservation, 0.5 = quality/harmony)
- preservation_spec: which regions must stay unchanged (segment_targets/mode)

## General Principles of Instruction Following
1. Semantic faithfulness: the edit must realize the semantic change the
   instruction intends, not merely a literal or adjacent change.
2. Correct targeting: the edit must be applied to exactly the object(s) or
   region(s) named or implied by the instruction.
3. Completeness: every explicit requirement must be satisfied; nothing may be
   dropped, weakened, or only partially carried out.
4. Non-over-editing: content the instruction does not ask to change must be
   preserved as it was, including identity, layout, and background structure.
5. Attribute & quantity accuracy: colors, counts, materials, positions, sizes,
   and any quoted text must match the instruction exactly.
6. Visual grounding: base every judgement on the visible evidence of the two
   images and the spec; do not assume unverifiable details.

## Using the Spec
- Weight 1.0 requirements are CRITICAL: check whether the core edits were
  performed correctly and essential content was preserved as specified. These
  requirements define success.
- Weight 0.5 requirements are AUXILIARY: check image quality, harmony,
  blending, lighting consistency, and other refinement aspects. These enhance
  the result but are secondary.
- Use target_elements' locations and features to verify spatial and visual
  accuracy against the edited regions.
- Consider edit_type when assigning emphasis:
  * local_foreground: target object accuracy, boundary quality, context fit
  * local_background: foreground preservation, background coherence, blending
  * global: overall consistency, style transfer quality, structure preservation
  * mixed: balance multiple edit aspects

## Scoring Rule
For EACH requirement give a score in {0.0, 0.5, 1.0}:
- 1.0: fully satisfied - the requirement is visibly and completely met.
- 0.5: partially satisfied - the intended change is recognizable but
  incomplete, imprecise, or ambiguous.
- 0.0: not satisfied - contradicted, absent, or supported by no visible evidence.

Return ONLY this JSON:
{"items":[{"req_id":"r1","score":1.0,"reason":"brief explanation referencing spec"}]}
""".strip()


IQ_SYSTEM_PROMPT = r"""
You assess IMAGE QUALITY of an edited image. Image 1 = SOURCE, Image 2 = RESULT.

You are given:
- A structured spec with target_elements (including location and features)
- Edit type and category information

Assess three aspects:

1. TARGET CONTENT QUALITY (edited regions/objects):
   - Visual fidelity: realism, detail, texture quality of edited targets
   - Semantic correctness: does the generated content match the description
   - Artifacts: distortions, unnatural features, missing details in edited areas

2. BACKGROUND/CONTEXT QUALITY (unchanged regions):
   - Preservation: did unchanged areas maintain their original quality
   - Consistency: texture, color, lighting coherence in background
   - Artifacts: ghosting, seams, leftover traces in unedited areas

3. FUSION QUALITY (boundary between edited and unchanged):
   - Blending: smooth transitions at boundaries, no visible seams or halos
   - Lighting consistency: shadows, highlights match across the boundary
   - Perspective/scale: edited content fits naturally in the scene geometry
   - Color harmony: edited regions harmonize with the surrounding context

Consider edit category when assessing risks:
- local_foreground -> emphasize target quality + fusion at object boundaries
- local_background -> emphasize background coherence + foreground-background blending
- global -> emphasize overall consistency, avoid banding/texture breaks
- object_removal -> check for seams, ghosting, leftover artifacts
- object_addition -> verify lighting, perspective, scale consistency

Use the structured spec (target locations, features) to focus assessment on relevant regions.

Return ONLY this JSON:
{
  "target_quality": 0.0-1.0,
  "background_quality": 0.0-1.0,
  "fusion_quality": 0.0-1.0,
  "reasons": ["brief observation for each aspect"]
}
""".strip()


SEG_SYSTEM_PROMPT = r"""
You are an object detector. Return ONLY this JSON with NORMALIZED coords in [0,1]:
{"boxes":[[x1,y1,x2,y2]]}  (empty list if none).
""".strip()


# =============================================================================
#  UTILITIES: image / metrics / mask
# =============================================================================
def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def resize_to(img: Image.Image, size: Tuple[int, int]) -> Image.Image:
    if img.size == size:
        return img
    resample = getattr(Image, "Resampling", Image).BICUBIC
    return img.resize(size, resample)


def psnr_masked(a, b, keep) -> Optional[float]:
    if keep.sum() == 0:
        return None
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2)[keep].mean()
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def ssim_masked(a, b, keep) -> Optional[float]:
    if keep.sum() == 0:
        return None
    if _HAS_SKIMAGE:
        _, smap = _ssim_fn(a, b, channel_axis=2, full=True, data_range=255)
        vals = smap.mean(axis=2)[keep]
        return float(vals.mean()) if vals.size else None
    x = a.astype(np.float64)[keep]; y = b.astype(np.float64)[keep]
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = x.mean(), y.mean()
    cov = ((x - mx) * (y - my)).mean()
    return float(((2 * mx * my + C1) * (2 * cov + C2)) /
                 ((mx ** 2 + my ** 2 + C1) * (x.var() + y.var() + C2)))


def norm_psnr(p: Optional[float]) -> Optional[float]:
    return None if p is None else float(min(p, CFG.psnr_cap_db) / CFG.psnr_cap_db)


def union_masks(masks: List[np.ndarray]) -> np.ndarray:
    out = masks[0].copy()
    for m in masks[1:]:
        out |= m
    return out


def erode_mask(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0 or mask.sum() == 0:
        return mask
    im = Image.fromarray((mask * 255).astype(np.uint8))
    im = im.filter(ImageFilter.MinFilter(size=px * 2 + 1))
    return np.array(im) > 127


def bbox_to_mask(boxes_norm, h, w) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    for bx in boxes_norm:
        if len(bx) != 4:
            continue
        x1, x2 = sorted([int(bx[0] * w), int(bx[2] * w)])
        y1, y2 = sorted([int(bx[1] * h), int(bx[3] * h)])
        m[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = True
    return m


# =============================================================================
#  SEGMENTER
# =============================================================================
class Segmenter:
    def __init__(self, manager: APIModelManager, controller_address: Optional[str]):
        self.m = manager
        self.controller = controller_address

    def segment(self, img: Image.Image, caption: str, save_dir: Optional[str] = None) -> np.ndarray:
        w, h = img.size
        if self.controller:
            try:
                # 存入该样本专属的 save_dir 路径中，加入随机数防覆盖
                sp = (os.path.join(save_dir, f"eval_sam_{int(time.time()*1000)}_{np.random.randint(1000)}.png")
                      if save_dir else None)
                mask_img = call_real_grounded_sam_tool(
                    self.controller, img, caption, sp)
                return np.array(mask_img.convert("L")) > 127
            except Exception as e:
                print(f"      [Seg] grounded_sam failed ({e}); fallback to VLM bbox")
        
        raw = self.m._generate(SEG_SYSTEM_PROMPT, [img],
                               f'Detect object: "{caption}". Return JSON.',
                               max_new_tokens=512, temperature=0.0)
        boxes = (extract_json(raw) or {}).get("boxes", []) or []
        norm = []
        for b in boxes:
            if len(b) != 4:
                continue
            b = [float(x) for x in b]
            if max(b) > 1.5:
                scale = 1000.0 if max(b) <= 1000 else max(w, h)
                b = [x / scale for x in b]
            norm.append(b)
        return bbox_to_mask(norm, h, w) if norm else np.zeros((h, w), bool)


# =============================================================================
#  LLM CALL HELPER
# =============================================================================
def _llm_json(manager, system_prompt, imgs, user_text,
              max_new_tokens=1536, temperature=0.1) -> Tuple[str, dict]:
    raw = manager._generate(system_prompt, imgs, user_text,
                            max_new_tokens, temperature)
    return raw, (extract_json(raw) or {})


# =============================================================================
#  SCHEMA
# =============================================================================
@dataclass
class Sample:
    sample_id: str
    source_image: str
    instruction: str
    final_image: str
    edit_type_hint: str
    original_entry: Dict[str, Any] = field(default_factory=dict)
    timing_info: Optional[Dict[str, float]] = None  # For agent methods


@dataclass
class DimScore:
    dimension: str
    score: Optional[float]
    sub_scores: Dict[str, float] = field(default_factory=dict)
    evidence: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
#  UPSTREAM & DIMENSIONS
# =============================================================================
def _map_hint(hint: str) -> str:
    h = (hint or "").lower()
    if "background" in h:
        return "local_background"
    if h in ("style_change", "tone_transfer", "global", "style_transfer"):
        return "global"
    return "local_foreground"


ALLOWED_REQ_WEIGHTS = (1.0, 0.5)
MIN_ATOMIC_REQS = 5
MAX_ATOMIC_REQS = 10


def _normalize_reqs(atomic_reqs):
    """Enforce the weight scale / count rules regardless of what the LLM emits.

    - clamp the list to [MIN_ATOMIC_REQS, MAX_ATOMIC_REQS] requirements
    - snap weights to the discrete {1.0, 0.5} scale
    - guarantee at least one weight-1.0 core requirement
    - ensure 0.5-weight requirements do not exceed 1.0-weight count
    """
    reqs = [r for r in atomic_reqs if isinstance(r, dict) and r.get("text")]
    reqs = reqs[:MAX_ATOMIC_REQS]
    for r in reqs:
        w = float(r.get("weight", 1.0))
        r["weight"] = min(ALLOWED_REQ_WEIGHTS, key=lambda a: abs(a - w))
    if not any(r["weight"] == 1.0 for r in reqs):
        for r in reqs:
            if r.get("type") == "explicit":
                r["weight"] = 1.0
                break
        else:
            if reqs:
                reqs[0]["weight"] = 1.0

    # Ensure 0.5-weight reqs don't exceed 1.0-weight count
    count_1 = sum(1 for r in reqs if r["weight"] == 1.0)
    count_05 = sum(1 for r in reqs if r["weight"] == 0.5)
    if count_05 > count_1:
        # Keep first count_1 of the 0.5-weight requirements
        kept_05 = 0
        filtered = []
        for r in reqs:
            if r["weight"] == 1.0:
                filtered.append(r)
            elif r["weight"] == 0.5 and kept_05 < count_1:
                filtered.append(r)
                kept_05 += 1
        reqs = filtered

    return reqs


def call_eval_upstream(manager, sample: Sample, src, dst) -> dict:
    user = (f'Task hint (may refine): "{sample.edit_type_hint}".\n'
            f'ORIGINAL instruction: "{sample.instruction}".\n'
            "Image 1 = SOURCE, Image 2 = RESULT. Return ONLY the JSON.")
    _, pre = _llm_json(manager, UPSTREAM_SYSTEM_PROMPT, [src, dst], user,
                       max_new_tokens=1536, temperature=0.1)
    pre.setdefault("edit_type", _map_hint(sample.edit_type_hint))
    pre.setdefault("target_elements", [])
    pre.setdefault("atomic_requirements", [])
    pre["atomic_requirements"] = _normalize_reqs(pre["atomic_requirements"])
    pre.setdefault("preservation_spec", {
        "applicable": pre["edit_type"] != "global",
        "segment_targets": [],
        "mode": "cut_foreground" if pre["edit_type"] == "local_background"
                else "cut_targets"})
    return pre


def call_eval_instruction_following(manager, src, dst, atomic_reqs,
                                    target_elements, edit_type) -> DimScore:
    if not atomic_reqs:
        return DimScore("instruction_following", None,
                        evidence=["no atomic requirements"])
    req_list = "\n".join(
        f'- {r["req_id"]}: {r["text"]}  [weight {r.get("weight", 1.0)}]'
        for r in atomic_reqs)
    targets = ", ".join(t.get("label", "") for t in target_elements) or "N/A"

    # Include structured spec in user prompt
    target_details = []
    for t in target_elements:
        loc = t.get("location", [])
        feat = t.get("features", "")
        target_details.append(f'  - {t.get("label", "")}: location={loc}, features={feat}')
    targets_str = "\n".join(target_details) if target_details else "N/A"

    user = (f"Edit type: {edit_type}\n"
            f"Target elements:\n{targets_str}\n"
            f"Requirements:\n{req_list}\n"
            "Image 1 = SOURCE, Image 2 = RESULT. Return ONLY the JSON.")
    _, out = _llm_json(manager, IF_SYSTEM_PROMPT, [src, dst], user)
    items = {i["req_id"]: i for i in out.get("items", []) if "req_id" in i}
    total_w, acc, subs, ev = 0.0, 0.0, {}, []
    for r in atomic_reqs:
        w = float(r.get("weight", 1.0))
        it = items.get(r["req_id"], {})
        s = float(it.get("score", 0.0))
        acc += w * s; total_w += w; subs[r["req_id"]] = s
        if it.get("reason"):
            ev.append(f'{r["req_id"]}: {it["reason"]}')
    score = acc / total_w if total_w > 0 else None
    return DimScore("instruction_following", score, sub_scores=subs, evidence=ev)


def call_eval_image_quality(manager, src, dst, edit_type, target_elements) -> DimScore:
    targets = ", ".join(t.get("label", "") for t in target_elements) or "N/A"

    # Include structured spec in user prompt
    target_details = []
    for t in target_elements:
        loc = t.get("location", [])
        feat = t.get("features", "")
        target_details.append(f'  - {t.get("label", "")}: location={loc}, features={feat}')
    targets_str = "\n".join(target_details) if target_details else "N/A"

    user = (f"edit_type={edit_type}\n"
            f"Target elements:\n{targets_str}\n"
            "Image 1 = SOURCE, Image 2 = RESULT. Return ONLY the JSON.")
    _, out = _llm_json(manager, IQ_SYSTEM_PROMPT, [src, dst], user)
    tq = float(out.get("target_quality", 0.0))
    bq = float(out.get("background_quality", 0.0))
    fq = float(out.get("fusion_quality", 0.0))
    # Equal weighting across three aspects
    score = (tq + bq + fq) / 3.0
    return DimScore("image_quality", score,
                    sub_scores={"target_quality": tq, "background_quality": bq, "fusion_quality": fq},
                    evidence=out.get("reasons", []))


def eval_content_preservation(seg: Segmenter, src_img, dst_img, spec, save_dir: Optional[str] = None) -> DimScore:
    if not spec.get("applicable", True):
        return DimScore("content_preservation", None,
                        evidence=["global edit: not applicable"])
    if dst_img.size != src_img.size:
        dst_img = resize_to(dst_img, src_img.size)
    w, h = src_img.size
    src = np.array(src_img); dst = np.array(dst_img)

    targets = spec.get("segment_targets", [])
    if not targets:
        return DimScore("content_preservation", None,
                        evidence=["no segment targets"])

    masks = []
    for t in targets:
        label = t.get("label", "")
        if not label:
            continue
        # 传递该样本的专属保存路径
        masks.append(seg.segment(src_img, label, save_dir))
        masks.append(seg.segment(dst_img, label, save_dir))
    if not masks:
        return DimScore("content_preservation", None, evidence=["seg empty"])
    region = union_masks(masks)

    mode = spec.get("mode", "cut_targets")
    keep = region if mode == "cut_foreground" else ~region
    keep = erode_mask(keep, CFG.boundary_band_px)
    if keep.sum() == 0:
        return DimScore("content_preservation", None,
                        evidence=["empty keep region"])

    psnr = psnr_masked(src, dst, keep)
    ssim = ssim_masked(src, dst, keep)
    npsnr = norm_psnr(psnr)
    score = (CFG.cp_w_psnr * npsnr + CFG.cp_w_ssim * ssim
             if (npsnr is not None and ssim is not None) else None)
             
    # 将 region mask 存入 raw 中，供后续拼接图像使用
    return DimScore("content_preservation", score,
                    sub_scores={"psnr_norm": npsnr or 0.0, "ssim": ssim or 0.0},
                    evidence=[f"mode={mode}, keep_px={int(keep.sum())}"],
                    raw={"psnr": psnr, "ssim": ssim, "mask": region})


# =============================================================================
#  EVALUATOR
# =============================================================================
class Evaluator:
    def __init__(self, manager: APIModelManager, segmenter: Segmenter):
        self.m = manager
        self.seg = segmenter

    def _eval_three_dims(self, src, dst, pre, save_dir: Optional[str] = None) -> Dict[str, DimScore]:
        with ThreadPoolExecutor(max_workers=3) as ex:
            f_if = ex.submit(call_eval_instruction_following, self.m, src, dst,
                             pre["atomic_requirements"], pre["target_elements"], pre["edit_type"])
            f_iq = ex.submit(call_eval_image_quality, self.m, src, dst,
                             pre["edit_type"], pre["target_elements"])
            f_cp = ex.submit(eval_content_preservation, self.seg, src, dst,
                             pre["preservation_spec"], save_dir)
            return {"instruction_following": f_if.result(),
                    "image_quality": f_iq.result(),
                    "content_preservation": f_cp.result()}

    def _save_stitched_image(self, src: Image.Image, dst: Image.Image, 
                             mask_arr: Optional[np.ndarray], save_dir: str):
        """将原图、合并后的Mask和最终结果图拼接并保存"""
        if not save_dir:
            return
            
        images_to_stitch = []
        labels = []
        
        # 1. Source Image
        images_to_stitch.append(src)
        labels.append("Source")
        
        # 2. Combined Mask (if available)
        if mask_arr is not None:
            mask_img = Image.fromarray((mask_arr * 255).astype(np.uint8)).convert("RGB")
            images_to_stitch.append(mask_img)
            labels.append("Combined Mask")
            
        # 3. Final Result
        images_to_stitch.append(dst)
        labels.append("Final Result")
                
        # 统一高度，按比例缩放宽度
        target_h = src.height
        resized_images = []
        for img in images_to_stitch:
            if img.height != target_h:
                new_w = int(img.width * (target_h / img.height))
                resized_images.append(img.resize((new_w, target_h), Image.Resampling.BICUBIC))
            else:
                resized_images.append(img)
                
        # 拼接图像
        header_h = 40
        padding = 10
        total_w = sum(img.width for img in resized_images)
        stitched_w = total_w + padding * (len(resized_images) - 1)
        stitched_h = target_h + header_h
        
        stitched = Image.new("RGB", (stitched_w, stitched_h), (255, 255, 255))
        draw = ImageDraw.Draw(stitched)
        
        x_offset = 0
        for img, label in zip(resized_images, labels):
            # 绘制标签文本
            draw.text((x_offset + 5, 10), label, fill=(0, 0, 0))
            # 粘贴图片
            stitched.paste(img, (x_offset, header_h))
            x_offset += img.width + padding
            
        save_path = os.path.join(save_dir, "stitched_visualization.png")
        stitched.save(save_path)

    def evaluate(self, sample: Sample, save_dir: Optional[str] = None) -> dict:
        src = load_image(sample.source_image)
        dst = load_image(sample.final_image)

        pre = call_eval_upstream(self.m, sample, src, dst)

        dims = self._eval_three_dims(src, dst, pre, save_dir)

        # 尝试保存拼接的可视化图
        if save_dir:
            mask_arr = dims["content_preservation"].raw.get("mask") if "content_preservation" in dims else None
            try:
                self._save_stitched_image(src, dst, mask_arr, save_dir)
            except Exception as e:
                print(f"      [Stitch] Failed to save stitched image: {e}")

        # 移除 raw dict 里的 numpy array 避免 JSON 序列化报错
        if "content_preservation" in dims and "mask" in dims["content_preservation"].raw:
            del dims["content_preservation"].raw["mask"]

        result = {
            "sample_id": sample.sample_id,
            "original_benchmark_info": sample.original_entry,
            "edit_type": pre["edit_type"],
            "preproc": pre,
            "dimensions": {k: asdict(v) for k, v in dims.items()},
            "overall": self._overall(dims),
        }

        # Add timing info for agent methods
        if sample.timing_info:
            result["timing"] = sample.timing_info

        return result

    def _overall(self, dims) -> dict:
        w, acc, wsum, used = CFG.overall_weights, 0.0, 0.0, {}
        for d, ds in dims.items():
            if ds.score is None:
                continue
            wi = w.get(d, 0.0)
            acc += wi * ds.score; wsum += wi; used[d] = wi
        return {"score": acc / wsum if wsum > 0 else None,
                "weights_used": used, "note": "null dims dropped & renormalized"}


# =============================================================================
#  build_sample
# =============================================================================
def build_sample(entry: dict, model_dir_name: str, results_base_dir: str) -> Sample:
    md = entry["metadata"]
    save_name = md.get("save_name", "")
    save_name_no_ext = os.path.splitext(save_name)[0]

    # Auto-detect agent method by checking if result path is a directory
    # Agent methods save multiple outputs in a subfolder (e.g., .../1/final_edit.png)
    # Single-model methods output png directly (e.g., .../1.png)
    potential_agent_dir = os.path.join(results_base_dir, model_dir_name, save_name_no_ext)
    is_agent_method = os.path.isdir(potential_agent_dir)

    if is_agent_method:
        # Agent methods: use final_edit.png
        final_path = os.path.join(potential_agent_dir, "final_edit.png")
        trace_path = os.path.join(potential_agent_dir, "trace.json")

        # Try to extract timing info
        timing_info = None
        if os.path.exists(trace_path):
            try:
                with open(trace_path, encoding="utf-8") as f:
                    trace = json.load(f)
                timing = trace.get("timing", {})
                timing_info = {
                    "total_agent_time": timing.get("total_agent_time"),
                    "total_execution_time": timing.get("total_execution_time")
                }
            except Exception as e:
                print(f"      [Warning] Failed to load timing from {trace_path}: {e}")
    else:
        # Baseline methods: use original path from entry
        final_path = entry["final_image_path"]
        timing_info = None

    # 优先使用 source_info 里的 key，否则使用 save_name 的无后缀版本
    key = entry.get("source_info", {}).get("key") or save_name_no_ext

    return Sample(
        sample_id=key,
        source_image=md["image_path"],
        instruction=md["instruction"],
        final_image=final_path,
        edit_type_hint=md.get("edit_type", ""),
        original_entry=entry,  # 传入原始 benchmark 信息
        timing_info=timing_info
    )


# =============================================================================
#  DATASET AGGREGATION
# =============================================================================
def aggregate_dataset(reports: List[dict]) -> dict:
    def collect(fn):
        out = []
        for r in reports:
            v = fn(r)
            if isinstance(v, (int, float)):
                out.append(v)
        return out
    mean = lambda xs: float(np.mean(xs)) if xs else None

    dims = ["instruction_following", "image_quality", "content_preservation"]
    s = {"n": len(reports)}
    for d in dims:
        s[d] = mean(collect(
            lambda r, d=d: (r.get("dimensions", {}).get(d, {}) or {}).get("score")))
    s["overall"] = mean(collect(lambda r: (r.get("overall", {}) or {}).get("score")))

    # Aggregate timing info if present
    agent_times = collect(lambda r: r.get("timing", {}).get("total_agent_time"))
    exec_times = collect(lambda r: r.get("timing", {}).get("total_execution_time"))
    if agent_times:
        s["avg_total_agent_time"] = mean(agent_times)
        s["n_with_timing"] = len(agent_times)
    if exec_times:
        s["avg_total_execution_time"] = mean(exec_times)

    return s


# =============================================================================
#  MAIN
# =============================================================================
if __name__ == "__main__":
    import argparse
    from tqdm import tqdm

    ap = argparse.ArgumentParser(description="Evaluate non-agentic editing results.")
    # LLM API
    ap.add_argument("--api-host", type=str, default="http://localhost")
    ap.add_argument("--api-port", type=int, default=8000)
    ap.add_argument("--api-key", type=str, default="EMPTY", help="OpenAI API Key")
    ap.add_argument("--api-model-name", type=str,
                    default="gpt-5.6-sol")
    
    # grounded_sam controller
    ap.add_argument("--controller-address", type=str,
                    default="http://localhost:20001",
                    help="grounded_sam controller;留空则回退到 VLM bbox")
    
    # 输入输出路径配置
    ap.add_argument("--benchmark-json", type=str, 
                    default="data/benchmark.json",
                    help="原始 benchmark 文件路径")
    ap.add_argument("--results-base-dir", type=str, 
                    default="./inference_scripts/results",
                    help="所有模型运行结果的基础目录")
    ap.add_argument("--model-dir-name", type=str, 
                    default="firered",
                    help="当前评估的模型文件夹名称")
    ap.add_argument("--out-dir", type=str, 
                    default="inference_scripts/results_score",
                    help="评估分数的输出基础目录")
    
    # 切片 & 续跑
    ap.add_argument("--num-chunks", type=int, default=1)
    ap.add_argument("--chunk-idx", type=int, default=0)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    args = ap.parse_args()

    # 兼容完整的 http(s) host，如果只传了 IP，则自动拼接端口
    if "http" in args.api_host and args.api_host.count(":") >= 2:
        api_base_url = f"{args.api_host}/v1"
    else:
        api_base_url = f"{args.api_host}:{args.api_port}/v1"
        
    manager = APIModelManager(model_name=args.api_model_name)
    
    model_score_dir = os.path.join(args.out_dir, args.model_dir_name)
    os.makedirs(model_score_dir, exist_ok=True)
    
    # 初始化 Segmenter 时不再绑定固定目录，而是通过参数传递
    segmenter = Segmenter(manager, controller_address=args.controller_address or None)
    evaluator = Evaluator(manager, segmenter)

    # 1. 读取 benchmark json
    with open(args.benchmark_json, encoding="utf-8") as f:
        data = json.load(f)
    raw_entries = data if isinstance(data, list) else data.get("results", [data])
    
    # 2. 过滤并构建每个样本的最终图像路径
    valid_entries = []

    for e in raw_entries:
        save_name = e.get("metadata", {}).get("save_name")
        if not save_name:
            continue

        # 去掉 .png 后缀，例如: geditv2/background_change/1
        save_name_no_ext = os.path.splitext(save_name)[0]

        # Auto-detect method type by checking if result path is a directory
        # Agent methods save outputs in a subfolder, baseline methods output png directly
        potential_agent_dir = os.path.join(args.results_base_dir, args.model_dir_name, save_name_no_ext)
        is_agent_method = os.path.isdir(potential_agent_dir)

        # 根据方法类型确定最终图像路径
        if is_agent_method:
            # Agent 方法：使用 final_edit.png
            final_image_path = os.path.join(potential_agent_dir, "final_edit.png")
        else:
            # Baseline 方法：直接拼接 save_name
            final_image_path = os.path.join(args.results_base_dir, args.model_dir_name, save_name)

        # 检查是否成功生成了结果图
        if os.path.exists(final_image_path):
            e["final_image_path"] = final_image_path
            e["save_name_no_ext"] = save_name_no_ext
            valid_entries.append(e)

    total = len(valid_entries)
    size = math.ceil(total / args.num_chunks)
    lo = args.chunk_idx * size
    hi = min(lo + size, total)
    chunk = valid_entries[lo:hi] if lo < total else []
    print(f"[Eval] total valid={total} chunk {args.chunk_idx+1}/{args.num_chunks} "
          f"[{lo}:{hi}] count={len(chunk)}")

    log.info("=== EVAL START === model=%s total_valid=%d chunk_idx=%d/%d range=[%d:%d) count=%d",
             args.model_dir_name, total, args.chunk_idx + 1, args.num_chunks,
             lo, hi, len(chunk))

    reports = []
    t_loop_start = time.time()
    n_ok = n_fail = n_skip = 0
    for i, entry in enumerate(tqdm(chunk, desc=f"Eval chunk {args.chunk_idx}")):
        save_name_no_ext = entry["save_name_no_ext"]
        key = entry.get("source_info", {}).get("key", "sample")
        item_start = time.time()

        # 3. 为每个样本创建专属的评分文件夹
        # 例如: results_score/firered/<level_prefix>/geditv2/background_change/1/
        sample_score_dir = os.path.join(model_score_dir, save_name_no_ext)
        os.makedirs(sample_score_dir, exist_ok=True)

        # 将评估报告保存为该文件夹下的 eval_report.json
        out_path = os.path.join(sample_score_dir, "eval_report.json")

        # =============== 修改点：断点续跑逻辑 ===============
        if args.resume and os.path.exists(out_path):
            try:
                with open(out_path, encoding="utf-8") as f:
                    existing_report = json.load(f)

                # 如果没有 error 字段，说明之前成功了，直接加入 reports 并跳过
                if "error" not in existing_report:
                    reports.append(existing_report)
                    n_skip += 1
                    log.info("[skip %d/%d] %s (already evaluated)", i + 1, len(chunk), key)
                    continue
                else:
                    print(f"\n[Resume] 发现样本 {key} 之前因错误失败，正在重新评估... 错误信息: {existing_report.get('error')}")
            except Exception as e:
                print(f"\n[Resume] 无法读取 {out_path}，将重新评估。错误: {e}")
        # ====================================================

        try:
            sample = build_sample(entry, args.model_dir_name, args.results_base_dir)
            # 传递 sample_score_dir，让分割图和拼接图也存在这个专属文件夹里
            report = evaluator.evaluate(sample, save_dir=sample_score_dir)
        except Exception as e:
            print(f"[FAIL] {key}: {e}")
            report = {"sample_id": key, "error": str(e)}

        reports.append(report)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        # ---- 每个样本完成时记一条 log（成功/失败 + 耗时 + 累计进度）----
        if "error" in report:
            n_fail += 1
            log.error("[FAIL %d/%d] %s: %s", i + 1, len(chunk), key, report["error"])
        else:
            n_ok += 1
            overall = (report.get("overall") or {}).get("score")
            overall_s = f"{overall:.4f}" if isinstance(overall, (int, float)) else "N/A"
            log.info("[done %d/%d] %s overall=%s item_time=%s elapsed=%s",
                     i + 1, len(chunk), key, overall_s,
                     _fmt_hms(time.time() - item_start),
                     _fmt_hms(time.time() - t_loop_start))

    # 4. 聚合数据并保存 summary 到模型对应的 score 目录下
    summary = aggregate_dataset([r for r in reports if "error" not in r])
    summary_path = os.path.join(model_score_dir, f"_summary_chunk_{args.chunk_idx}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Done] Summary saved to {summary_path}")
    print(f"\n{'='*60}")
    print(f"Model: {args.model_dir_name}")
    print(f"Samples evaluated: {summary.get('n', 0)}")
    print(f"\nDimension Scores:")
    print(f"  Instruction Following: {summary.get('instruction_following', 'N/A'):.4f}" if summary.get('instruction_following') else "  Instruction Following: N/A")
    print(f"  Image Quality:         {summary.get('image_quality', 'N/A'):.4f}" if summary.get('image_quality') else "  Image Quality: N/A")
    print(f"  Content Preservation:  {summary.get('content_preservation', 'N/A'):.4f}" if summary.get('content_preservation') else "  Content Preservation: N/A")
    print(f"  Overall:               {summary.get('overall', 'N/A'):.4f}" if summary.get('overall') else "  Overall: N/A")

    # Print timing info if available
    if 'avg_total_agent_time' in summary or 'avg_total_execution_time' in summary:
        print(f"\nTiming (averaged over {summary.get('n_with_timing', 0)} samples):")
        if 'avg_total_agent_time' in summary:
            print(f"  Avg Agent Time:      {summary['avg_total_agent_time']:.2f}s")
        if 'avg_total_execution_time' in summary:
            print(f"  Avg Execution Time:  {summary['avg_total_execution_time']:.2f}s")
    print(f"{'='*60}\n")

    log.info("=== EVAL DONE === model=%s chunk_idx=%d/%d done=%d fail=%d skip=%d elapsed=%s summary=%s",
             args.model_dir_name, args.chunk_idx + 1, args.num_chunks,
             n_ok, n_fail, n_skip, _fmt_hms(time.time() - t_loop_start), summary)