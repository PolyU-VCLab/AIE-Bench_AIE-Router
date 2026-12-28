"""GEditBench-v2 inference script for QwenImageEdit2511."""

import json
import os
import argparse

import torch
from accelerate import Accelerator
from diffusers import QwenImageEditPlusPipeline
from PIL import Image
from tqdm import tqdm
from safetensors.torch import load_file, save_file


def parse_args():
    parser = argparse.ArgumentParser(description="Run Qwen Image Edit 2511 on GEditBench-v2.")
    
    parser.add_argument(
        "--model-path",
        type=str,
        default="/path/to/ckpt/Qwen-Image-Edit-2511",
        help="Path to the base model."
    )
    parser.add_argument(
        "--lora-path", 
        type=str, 
        default=None,
        help="Path to the LoRA directory. Set to None to disable LoRA."
    )
    # 基础保存目录
    parser.add_argument(
        "--save-path", 
        type=str, 
        default="./results",
        help="Base directory for saving results"
    )
    # Baseline 名称，用于创建子文件夹
    parser.add_argument(
        "--baseline-name", 
        type=str, 
        default="qwen",
        help="Name of the baseline, used as a subfolder in save-path"
    )
    parser.add_argument("--json-path", type=str, required=True, help="Path to the dataset_info.json file.")
    parser.add_argument("--edit-task", type=str, default="all", help="Specific task to edit, or 'all'.")
    parser.add_argument("--save-key", type=str, default="result_path", help="Key to save the output image path in json.")
    parser.add_argument("--seed", type=int, default=43, help="Random seed for generation.")
    
    return parser.parse_args()


def main():
    args = parse_args()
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
            
            if args.edit_task == "all" or args.edit_task == edit_type:
                save_name = metadata.get("save_name")
                if not save_name:
                    continue
                
                # 构建该样本的最终保存路径
                img_save_path = os.path.join(base_save_dir, save_name)
                
                # 确保该样本所在的子文件夹存在
                if accelerator.is_main_process:
                    os.makedirs(os.path.dirname(img_save_path), exist_ok=True)

                data[args.save_key] = img_save_path
                data_list.append(data)

    # 根据进程数切分数据，实现多卡并行
    data_list_process = [
        x
        for i, x in enumerate(data_list)
        if i % accelerator.num_processes == accelerator.process_index
    ]

    # 3. 加载 Pipeline
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16
    ).to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    # 4. 加载并转换 LoRA (如果提供)
    if args.lora_path is not None:
        if accelerator.is_main_process:
            print(f"Lora path provided: {args.lora_path}")
        converted_safetensor_path = os.path.join(args.lora_path, 'adapter_model_converted.safetensors')
        
        # 为了防止多进程同时转换文件冲突，只让主进程进行转换
        if accelerator.is_main_process and not os.path.exists(converted_safetensor_path):
            print('No converted lora found, converting...')
            original_safetensor_path = os.path.join(args.lora_path, "adapter_model.safetensors")
            if os.path.exists(original_safetensor_path):
                state_dict = load_file(original_safetensor_path)
                new_state_dict = {}
                for key, value in state_dict.items():
                    new_key = key.replace("base_model.model", "transformer")
                    new_state_dict[new_key] = value
                save_file(new_state_dict, converted_safetensor_path)
            else:
                print(f"Warning: {original_safetensor_path} does not exist!")

        accelerator.wait_for_everyone() # 等待主进程转换完成

        if os.path.exists(converted_safetensor_path):
            pipe.load_lora_weights(
                args.lora_path,
                weight_name="adapter_model_converted.safetensors",
                adapter_name="lora",
            )
            pipe.set_adapters(["lora"], adapter_weights=[1])
            if accelerator.is_main_process:
                print("Lora loaded successfully.")

    accelerator.wait_for_everyone()

    # 5. 开始推理
    for data_line in tqdm(
        data_list_process,
        desc=f"Generating on Rank {accelerator.process_index}",
        disable=not accelerator.is_main_process,
    ):

        metadata = data_line["metadata"]
        instruction = metadata["instruction"]
        main_image_path = metadata["image_path"]
        reference_paths = metadata.get("reference", [])
        # 如果想跳过已生成的文件，可以取消下面两行的注释（断点续传）
        if os.path.exists(data_line[args.save_key]) and (metadata["edit_level"] != 'Q4'):
            print(f"Edited image---[{data_line[args.save_key]}]---exists, continue...")
            continue

        try:
            # 加载原图
            input_images = [Image.open(main_image_path).convert("RGB")]
            
            # 如果有 reference 图像，依次加载并追加到列表中
            if reference_paths:
                for ref_path in reference_paths:
                    input_images.append(Image.open(ref_path).convert("RGB"))
        except Exception as e:
            print(f"Error loading images for {metadata.get('save_name')}: {e}")
            continue

        # 推理与保存
        with torch.inference_mode():
            output = pipe(
                image=input_images, # 传入图像列表
                prompt=instruction,
                negative_prompt=" ",
                num_inference_steps=40,
                generator=torch.Generator(device=accelerator.device).manual_seed(args.seed),
                true_cfg_scale=4.0,
                guidance_scale=1.0,
                num_images_per_prompt=1,
            )

        image = output.images[0]
        image.save(data_line[args.save_key])

    print(
        f"[rank {accelerator.process_index}] "
        f"{len(data_list_process)} inferences finished"
    )
    accelerator.wait_for_everyone()

    # 6. 汇总并保存结果 JSON
    if accelerator.is_main_process:
        print(
            f"[rank {accelerator.process_index}] "
            f"inference results saved at {base_save_dir}"
        )
        result_json_path = os.path.join(base_save_dir, "result.json")
        with open(result_json_path, "w", encoding="utf-8") as fout:
            json.dump(data_list, fout, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    main()