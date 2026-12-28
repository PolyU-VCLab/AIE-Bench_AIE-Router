"""Inference script for GPT-Image-2 editing on Custom Benchmark."""

import base64
import json
import os
import time
from io import BytesIO

import requests
from accelerate import Accelerator
from openai import OpenAI
from PIL import Image
from tqdm import tqdm


# 发送给 API 的图像最大像素数 (2048 * 2048)，超过则等比例缩小
MAX_INPUT_PIXELS = 2048 * 2048


# GPT-Image-2 支持的离散输出尺寸档位
SUPPORTED_SIZES = {
    "1024x1024": 1024 / 1024,
    "1024x1536": 1024 / 1536,
    "1536x1024": 1536 / 1024,
}


def pick_closest_size(width: int, height: int) -> str:
    """根据原图宽高选出最接近的受支持 size 档位，减少生成时的形变。"""
    if height == 0:
        return "1024x1024"
    target = width / height
    return min(
        SUPPORTED_SIZES,
        key=lambda k: abs(SUPPORTED_SIZES[k] - target),
    )


def ensure_parent_dir(path: str):
    """Create parent directory for a file path."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def load_image_as_png_file(image_path: str, filename: str = "image.png"):
    """
    Load an image from disk and convert it into an in-memory PNG file.

    OpenAI image edit API accepts file-like objects.

    若图像总像素数超过 MAX_INPUT_PIXELS，则保持宽高比等比例缩小后再编码，
    以减小请求体积、加快 API 处理速度。
    """
    image = Image.open(image_path).convert("RGBA")
    width, height = image.size
    if width * height > MAX_INPUT_PIXELS:
        scale = (MAX_INPUT_PIXELS / (width * height)) ** 0.5
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        image = image.resize(new_size, Image.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    buffer.name = filename
    return buffer


def save_openai_image(image_data, save_path: str, target_size=None):
    """Save an image returned by OpenAI, handling both b64_json and url responses.

    image_data: result.data[0]，可能带 b64_json 或 url 字段。
    target_size: (width, height)，若提供则把生成结果 resize 回该尺寸后再保存。
    """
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

    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    if target_size is not None and image.size != tuple(target_size):
        image = image.resize(tuple(target_size), Image.LANCZOS)
    ensure_parent_dir(save_path)
    image.save(save_path)


def call_gpt_image_edit(
    client: OpenAI,
    image_paths,
    prompt: str,
    save_path: str,
    model: str = "gpt-image-2",
    size: str = "auto",
    retries: int = 3,
    retry_sleep: float = 5.0,
):
    """
    Call OpenAI GPT-Image editing API.

    image_paths:
        A list containing the main image path and optional reference image paths.

    生成结果会被 resize 回主图 (image_paths[0]) 的原始尺寸后再保存。
    size 为 "auto" 时，根据主图宽高自动选择最接近的受支持档位。
    """
    # 记录主图原始尺寸，并按需自动选择 size 档位
    with Image.open(image_paths[0]) as _main_img:
        orig_width, orig_height = _main_img.size

    if size == "auto":
        size = pick_closest_size(orig_width, orig_height)

    image_files = []

    try:
        for idx, path in enumerate(image_paths):
            image_files.append(
                load_image_as_png_file(path, filename=f"input_{idx}.png")
            )

        last_error = None

        for attempt in range(retries):
            try:
                result = client.images.edit(
                    model=model,
                    image=image_files if len(image_files) > 1 else image_files[0],
                    prompt=prompt,
                    size=size,
                )

                save_openai_image(
                    result.data[0], save_path, target_size=(orig_width, orig_height)
                )
                return True

            except Exception as e:
                last_error = e
                if attempt < retries - 1:
                    time.sleep(retry_sleep * (attempt + 1))
                else:
                    raise last_error

    finally:
        for f in image_files:
            try:
                f.close()
            except Exception:
                pass


def main(args):
    """Main inference function."""
    accelerator = Accelerator()

    client = OpenAI(
        api_key=args.openai_api_key or os.environ.get("OPENAI_API_KEY"),
        base_url=args.openai_base_url or os.environ.get("OPENAI_BASE_URL"),
    )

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
            call_gpt_image_edit(
                client=client,
                image_paths=image_paths,
                prompt=prompt,
                save_path=data_line[args.save_key],
                model=args.model,
                size=args.size,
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

    # OpenAI API 参数
    arg_parser.add_argument(
        "--model",
        type=str,
        default="gpt-image-2",
        help="OpenAI image editing model name",
    )
    arg_parser.add_argument(
        "--openai-api-key",
        type=str,
        default=os.getenv("OPENAI_API_KEY", ""),
        help="OpenAI API key. If not set, use env OPENAI_API_KEY.",
    )
    arg_parser.add_argument(
        "--openai-base-url",
        type=str,
        default="https://api.openai.com/v1",
        help="Optional OpenAI-compatible base URL. If not set, use env OPENAI_BASE_URL.",
    )

    # 图像输出尺寸
    arg_parser.add_argument(
        "--size",
        type=str,
        default="auto",
        choices=["1024x1024", "1024x1536", "1536x1024", "auto"],
        help="生成档位。'auto' 会根据原图长宽比自动选最接近的档位，"
             "最终都会 resize 回原图尺寸后保存。",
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
        default="gptimage2",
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