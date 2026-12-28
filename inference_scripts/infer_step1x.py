"""Inference script for Step1X Image Edit on Custom Benchmark."""

import json
import os

import torch
from accelerate import Accelerator
from diffusers import Step1XEditPipelineV1P2
from PIL import Image
from tqdm import tqdm


def main(args):
    """Main inference function."""
    accelerator = Accelerator()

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
                    os.makedirs(os.path.dirname(img_save_path), exist_ok=True)
                
                # 将保存路径记录到数据中，方便后续保存和生成 result.json
                data[args.save_key] = img_save_path
                data_list.append(data)

    # 根据进程数切分数据，实现多卡并行
    data_list_process = [
        x
        for i, x in enumerate(data_list)
        if i % accelerator.num_processes == accelerator.process_index
    ]

    # 3. 加载 Pipeline
    pipe = Step1XEditPipelineV1P2.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16
    ).to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    accelerator.wait_for_everyone()

    # 4. 开始推理
    for data_line in tqdm(
        data_list_process,
        desc=f"Generating rank {accelerator.process_index}",
        disable=not accelerator.is_main_process,
    ):

        metadata = data_line["metadata"]
        instruction = metadata["instruction"]
        main_image_path = metadata["image_path"]
        # 如果想跳过已生成的文件，可以取消下面两行的注释（断点续传）
        if os.path.exists(data_line[args.save_key]) and (metadata["edit_level"] != 'Q4'):
            print(f"Edited image---[{data_line[args.save_key]}]---exists, continue...")
            continue

        try:
            # 加载原图
            main_image = Image.open(main_image_path).convert("RGB")
                    
        except Exception as e:
            print(f"Error loading image for {metadata.get('save_name')}: {e}")
            continue

        # 推理与保存
        with torch.inference_mode():
            output = pipe(
                image=main_image,
                prompt=instruction,
                num_inference_steps=28,
                true_cfg_scale=4,
                generator=torch.Generator(device=accelerator.device).manual_seed(args.seed),
                enable_thinking_mode=False,
                enable_reflection_mode=False,
            )

        # 保存生成的图像到指定路径
        output_image = output.images[0]
        output_image.save(data_line[args.save_key])

    print(
        f"[rank {accelerator.process_index}] "
        f"{len(data_list_process)} inferences finished"
    )
    accelerator.wait_for_everyone()

    # 5. 汇总并保存结果 JSON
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

    arg_parser.add_argument(
        "--model-path",
        type=str,
        default="/path/to/ckpt/Step1X-Edit-v1p2-preview",
        help="Path to the Step1X model",
    )
    
    # 基础保存目录
    arg_parser.add_argument(
        "--save-path", 
        type=str, 
        default="./results",
        help="Base directory for saving results"
    )
    # Baseline 名称，用于创建子文件夹
    arg_parser.add_argument(
        "--baseline-name", 
        type=str, 
        default="step1xv1p2",
        help="Name of the baseline, used as a subfolder in save-path"
    )
    
    arg_parser.add_argument("--json-path", type=str, required=True)
    arg_parser.add_argument("--edit-task", type=str, default="all")
    arg_parser.add_argument("--save-key", type=str, default="result_path")
    arg_parser.add_argument("--seed", type=int, default=42)

    args = arg_parser.parse_args()

    main(args)