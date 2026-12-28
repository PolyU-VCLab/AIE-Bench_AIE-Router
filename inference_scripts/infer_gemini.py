"""Inference script for Gemini Image editing on Custom Benchmark (Requests Version)."""

import base64
import io
import json
import os
import time
import requests

from accelerate import Accelerator
from PIL import Image
from tqdm import tqdm


# Gemini 支持的离散 aspectRatio 档位
SUPPORTED_ASPECT_RATIOS = {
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


def pick_closest_aspect_ratio(width: int, height: int) -> str:
    """根据原图宽高选出最接近的受支持 aspectRatio，减少生成时的形变。"""
    if height == 0:
        return "1:1"
    target = width / height
    return min(
        SUPPORTED_ASPECT_RATIOS,
        key=lambda k: abs(SUPPORTED_ASPECT_RATIOS[k] - target),
    )


def ensure_parent_dir(path: str):
    """Create parent directory for a file path."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


# 发送给 API 的图像最大像素数 (2048 * 2048)，超过则等比例缩小
MAX_INPUT_PIXELS = 2048 * 2048


def load_image_base64(image_path: str):
    """读取图片并转换为 base64 及对应的 mime_type。

    若图像总像素数超过 MAX_INPUT_PIXELS，则保持宽高比等比例缩小后再编码，
    以减小请求体积、加快 API 处理速度。
    """
    # 检测图片格式
    lower_path = image_path.lower()
    if lower_path.endswith('.png'):
        mime_type = "image/png"
        pil_format = "PNG"
    elif lower_path.endswith(('.jpg', '.jpeg')):
        mime_type = "image/jpeg"
        pil_format = "JPEG"
    elif lower_path.endswith('.webp'):
        mime_type = "image/webp"
        pil_format = "WEBP"
    else:
        mime_type = "image/png"
        pil_format = "PNG"

    with Image.open(image_path) as img:
        width, height = img.size
        if width * height > MAX_INPUT_PIXELS:
            scale = (MAX_INPUT_PIXELS / (width * height)) ** 0.5
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            img = img.resize(new_size, Image.LANCZOS)
            if pil_format == "JPEG" and img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            buffer = io.BytesIO()
            img.save(buffer, format=pil_format)
            image_bytes = buffer.getvalue()
        else:
            # 未超限则直接读原始字节，避免重新编码带来的额外损失
            with open(image_path, "rb") as f:
                image_bytes = f.read()

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    return image_base64, mime_type


def call_gemini_image_edit(
    api_key: str,
    api_base_url: str,
    image_paths: list,
    prompt: str,
    save_path: str,
    model: str = "gemini-3-pro-image-preview",
    aspect_ratio: str = "auto",
    image_size: str = "1K",
    retries: int = 3,
    retry_sleep: float = 5.0,
):
    """
    Call Gemini Image editing API using requests.

    image_paths:
        A list containing the main image path and optional reference image paths.

    生成结果会被 resize 回主图 (image_paths[0]) 的原始尺寸后再保存。
    aspect_ratio 为 "auto" 时，根据主图宽高自动选择最接近的受支持档位。
    """
    # 0. 记录主图原始尺寸，并按需自动选择 aspectRatio
    with Image.open(image_paths[0]) as _main_img:
        orig_width, orig_height = _main_img.size

    if aspect_ratio == "auto":
        aspect_ratio = pick_closest_aspect_ratio(orig_width, orig_height)

    # 1. 构建 parts (包含所有图片和文本指令)
    parts = []
    for path in image_paths:
        b64_data, mime_type = load_image_base64(path)
        parts.append({
            "inline_data": {
                "mime_type": mime_type,
                "data": b64_data
            }
        })

    parts.append({"text": prompt})

    # 2. 构建 Payload
    payload = {
        "contents": [
            {
                "parts": parts
            }
        ],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {
                "aspectRatio": aspect_ratio,
                "image_size": image_size
            }
        }
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    # 3. 拼接 API URL
    base_url = api_base_url.rstrip("/")
    api_url = f"{base_url}/v1/models/{model}:generateContent"

    # 根据分辨率设置超时时间
    timeout_map = {"1K": 180, "2K": 300, "4K": 360}
    # timeout = timeout_map.get(image_size, 300)
    timeout = 600

    last_error = None

    # 4. 发送请求并重试
    for attempt in range(retries):
        try:
            response = requests.post(api_url, json=payload, headers=headers, timeout=timeout)
            print(response)
            if response.status_code != 200:
                raise ValueError(f"API Error ({response.status_code}): {response.text[:300]}")

            data = response.json()
            res_parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            
            saved = False
            for part in res_parts:
                # 兼容不同的 key 命名 (inlineData 或 inline_data)
                image_b64 = part.get("inlineData", {}).get("data") or part.get("inline_data", {}).get("data")
                
                if image_b64:
                    image_bytes = base64.b64decode(image_b64)
                    ensure_parent_dir(save_path)

                    # 将生成结果 resize 回主图原始尺寸后再保存
                    gen_img = Image.open(io.BytesIO(image_bytes))
                    if gen_img.size != (orig_width, orig_height):
                        gen_img = gen_img.resize(
                            (orig_width, orig_height), Image.LANCZOS
                        )
                    if gen_img.mode not in ("RGB", "RGBA"):
                        gen_img = gen_img.convert("RGB")
                    gen_img.save(save_path)

                    saved = True
                    return True
                elif "text" in part:
                    # 模型拒绝生成图片，返回了文本解释
                    raise ValueError(f"Model returned text instead of image: {part['text']}")
            
            if not saved:
                raise ValueError("No valid image data found in response parts.")

        except Exception as e:
            last_error = e
            if attempt < retries - 1:
                time.sleep(retry_sleep * (attempt + 1))
            else:
                raise last_error


def main(args):
    """Main inference function."""
    accelerator = Accelerator()

    # 获取 API 配置
    api_key = args.api_key or os.environ.get("GOOGLE_API_KEY")
    api_base_url = args.api_base_url or os.environ.get("GOOGLE_API_ENDPOINT")

    if not api_key:
        raise ValueError("API Key is missing. Please provide --api-key or set GOOGLE_API_KEY environment variable.")

    # 1. 初始化基础保存路径: results/{baseline_name}
    base_save_dir = os.path.join(args.save_path, args.baseline_name)

    if accelerator.is_main_process:
        print(
            f"[rank {accelerator.process_index}] will distribute the inference "
            f"process to {accelerator.num_processes} processes"
        )
        os.makedirs(base_save_dir, exist_ok=True)

    accelerator.wait_for_everyone()

    # 2. 读取并分配 JSON 数据
    data_list = []

    with open(args.json_path, "r", encoding="utf-8") as fin:
        raw_data = json.load(fin)

        for data in raw_data:
            metadata = data.get("metadata", {})
            edit_type = metadata.get("edit_type", "")

            # 如果指定了 edit_task 且不为 all，则进行过滤
            if args.edit_task == "all" or args.edit_task == edit_type:
                save_name = metadata.get("save_name")
                if not save_name:
                    continue

                # 构建该样本的最终保存路径: results/{baseline_name}/{save_name}
                img_save_path = os.path.join(base_save_dir, save_name)

                # 确保该样本所在的子文件夹存在
                if accelerator.is_main_process:
                    ensure_parent_dir(img_save_path)

                # 将保存路径记录到数据中，方便后续保存和生成 result.json
                data[args.save_key] = img_save_path
                data_list.append(data)

    accelerator.wait_for_everyone()

    # 根据进程数切分数据，实现多进程并行 API 调用
    data_list_process = [
        x
        for i, x in enumerate(data_list)
        if i % accelerator.num_processes == accelerator.process_index
    ]

    # 3. 开始推理
    for data_line in tqdm(
        data_list_process,
        desc=f"Generating rank {accelerator.process_index}",
        disable=not accelerator.is_main_process,
    ):
        metadata = data_line["metadata"]
        # 如果想跳过已生成的文件，可以取消下面两行的注释（断点续传）
        if os.path.exists(data_line[args.save_key]):
        # if os.path.exists(data_line[args.save_key]) and (metadata["edit_level"] != 'Q4'):
            print(f"Edited image---[{data_line[args.save_key]}]---exists, continue...")
            continue

        instruction = metadata.get("instruction", "")
        enhanced_prompt = metadata.get("enhanced_prompt", None)

        # 优先使用 enhanced_prompt；如果你想只用 instruction，可设置 --prompt-key instruction
        if args.prompt_key == "enhanced_prompt":
            prompt = enhanced_prompt or instruction
        else:
            prompt = metadata.get(args.prompt_key, instruction)

        main_image_path = metadata["image_path"]
        reference_paths = metadata.get("reference", [])

        if isinstance(reference_paths, str):
            reference_paths = [reference_paths]

        image_paths = [main_image_path] + reference_paths

        try:
            call_gemini_image_edit(
                api_key=api_key,
                api_base_url=api_base_url,
                image_paths=image_paths,
                prompt=prompt,
                save_path=data_line[args.save_key],
                model=args.model,
                aspect_ratio=args.aspect_ratio,
                image_size=args.image_size,
                retries=args.retries,
                retry_sleep=args.retry_sleep,
            )

        except Exception as e:
            print(
                f"[rank {accelerator.process_index}] "
                f"Error editing {metadata.get('save_name')}: {e}"
            )
            continue

    print(
        f"[rank {accelerator.process_index}] "
        f"{len(data_list_process)} inferences finished"
    )

    accelerator.wait_for_everyone()

    # 4. 汇总并保存结果 JSON
    if accelerator.is_main_process:
        print(
            f"[rank {accelerator.process_index}] "
            f"inference results saved at {base_save_dir}"
        )
        result_json_path = os.path.join(base_save_dir, "result.json")
        with open(result_json_path, "w", encoding="utf-8") as fout:
            json.dump(data_list, fout, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    from argparse import ArgumentParser

    arg_parser = ArgumentParser()

    # Gemini API 参数
    arg_parser.add_argument(
        "--model",
        type=str,
        default="gemini-3-pro-image-preview",
        help="Gemini image editing model name",
    )
    arg_parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("OPENAI_API_KEY", ""),
        help="Google API key. If not set, use env GOOGLE_API_KEY.",
    )
    arg_parser.add_argument(
        "--api-base-url",
        type=str,
        default="https://your-gemini-compatible-endpoint.example.com",
        help="Optional API base URL. If not set, use env GOOGLE_API_ENDPOINT.",
    )
    
    # 图像生成配置
    arg_parser.add_argument(
        "--aspect-ratio",
        type=str,
        default="auto",
        help="Aspect ratio for generated image. 'auto' 会根据原图自动选最接近的档位 "
             "(可选: 1:1, 2:3, 3:2, 3:4, 4:3, 4:5, 5:4, 9:16, 16:9, 21:9)",
    )
    arg_parser.add_argument(
        "--image-size",
        type=str,
        default="1K",
        choices=["1K", "2K", "4K"],
        help="Resolution for generated image (1K, 2K, 4K)",
    )

    # 基础保存目录
    arg_parser.add_argument(
        "--save-path",
        type=str,
        default="./results",
        help="Base directory for saving results",
    )

    # Baseline 名称，用于创建子文件夹
    arg_parser.add_argument(
        "--baseline-name",
        type=str,
        default="gemini-3-pro",
        help="Name of the baseline, used as a subfolder in save-path",
    )

    arg_parser.add_argument("--json-path", type=str, required=True)
    arg_parser.add_argument("--edit-task", type=str, default="all")
    arg_parser.add_argument("--save-key", type=str, default="result_path")

    # 使用哪个 prompt 字段
    arg_parser.add_argument(
        "--prompt-key",
        type=str,
        default="instruction",
        help="Prompt key in metadata. Common choices: instruction, enhanced_prompt.",
    )

    # API 重试参数
    arg_parser.add_argument("--retries", type=int, default=3)
    arg_parser.add_argument("--retry-sleep", type=float, default=5.0)

    args = arg_parser.parse_args()

    main(args)