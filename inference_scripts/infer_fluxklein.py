"""Inference script for Flux.2-klein Image Edit on Custom Benchmark (Single Process)."""

import json
import os

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image
from tqdm import tqdm


def main(args):
    """Main inference function."""
    
    # 1. 初始化基础保存路径: results/{baseline_name}
    base_save_dir = os.path.join(args.save_path, args.baseline_name)
    print(f"Results will be saved to {base_save_dir}")
    os.makedirs(base_save_dir, exist_ok=True)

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
                
                # 确保该样本所在的子文件夹存在 (例如 krisbench/count_change/)
                os.makedirs(os.path.dirname(img_save_path), exist_ok=True)
                
                # 将保存路径记录到数据中，方便后续保存和生成 result.json
                data[args.save_key] = img_save_path
                data_list.append(data)

    # 3. 加载 Flux2 Klein Pipeline
    print(f"Loading model from {args.model_path}...")
    pipe = Flux2KleinPipeline.from_pretrained(
        args.model_path, 
        torch_dtype=torch.bfloat16
    )
    # 使用 CPU offload 节省显存
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)

    # 4. 加载 LoRA (如果提供)
    if args.lora_name is not None:
        pipe.load_lora_weights(args.lora_name, adapter_name="demo")

    # 5. 开始推理
    for data_line in tqdm(data_list, desc="Generating"):

        metadata = data_line["metadata"]
        instruction = metadata["instruction"]
        main_image_path = metadata["image_path"]
        # 如果想跳过已生成的文件，可以取消下面两行的注释（断点续传）
        if os.path.exists(data_line[args.save_key]) and (metadata["edit_level"] != 'Q4'):
            print(f"Edited image---[{data_line[args.save_key]}]---exists, continue...")
            continue

        try:
            # 加载原图
            input_image = Image.open(main_image_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image for {metadata.get('save_name')}: {e}")
            continue

        # --- 分辨率对齐逻辑开始 ---
        orig_width, orig_height = input_image.size
        
        # 统一强制改成 1024 * 1024 输入
        model_width, model_height = 1024, 1024

        # 缩放输入图的尺寸以适应模型
        if (orig_width, orig_height) != (model_width, model_height):
            input_image = input_image.resize((model_width, model_height), Image.LANCZOS)
        # --- 分辨率对齐逻辑结束 ---

        # 推理与保存
        with torch.inference_mode():
            output = pipe(
                image=input_image,
                prompt=instruction,
                height=model_height,
                width=model_width,
                num_inference_steps=4,    # 按照 Klein 推荐步数
                guidance_scale=1.0,       # 按照 Klein 推荐 CFG
                generator=torch.Generator(device="cuda").manual_seed(args.seed),
            )

        image = output.images[0]

        # --- 分辨率还原逻辑开始 ---
        # 生成完毕后，将其精准还原为绝对的原图分辨率
        if (orig_width, orig_height) != (model_width, model_height):
            image = image.resize((orig_width, orig_height), Image.LANCZOS)
        # --- 分辨率还原逻辑结束 ---

        # 保存生成的图像到指定路径
        image.save(data_line[args.save_key])

    print(f"{len(data_list)} inferences finished")

    # 6. 汇总并保存结果 JSON
    print(f"Inference results saved at {base_save_dir}")
    result_json_path = os.path.join(base_save_dir, "result.json")
    with open(result_json_path, "w", encoding="utf-8") as fout:
        json.dump(data_list, fout, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    from argparse import ArgumentParser

    arg_parser = ArgumentParser()

    # 模型路径
    arg_parser.add_argument(
        "--model-path",
        type=str,
        default="black-forest-labs/FLUX.2-klein-4B",
    )
    arg_parser.add_argument("--lora-name", type=str, default=None)
    
    # 基础保存目录
    arg_parser.add_argument(
        "--save-path", 
        type=str, 
        default="./results",
        help="Base directory for saving results"
    )
    # Baseline 名称
    arg_parser.add_argument(
        "--baseline-name", 
        type=str, 
        default="flux2klein",
        help="Name of the baseline, used as a subfolder in save-path"
    )
    
    arg_parser.add_argument("--json-path", type=str, default="./merged_benchmarks_1k_sorted.json")
    arg_parser.add_argument("--edit-task", type=str, default="all")
    arg_parser.add_argument("--save-key", type=str, default="result_path")
    arg_parser.add_argument("--seed", type=int, default=42)

    args = arg_parser.parse_args()

    main(args)