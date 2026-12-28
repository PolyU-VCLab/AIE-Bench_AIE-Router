"""GEditBench-v2 inference script for LongCat-Image-Edit."""

import json
import os
import argparse

import torch
from accelerate import Accelerator
from diffusers import LongCatImageEditPipeline
from PIL import Image
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Run LongCat-Image-Edit on GEditBench-v2.")
    
    parser.add_argument(
        "--model-path",
        type=str,
        default="/path/to/ckpt/LongCat-Image-Edit",
        help="Path to the LongCat-Image-Edit model."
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
        default="longcat",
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

    # 3. 加载 LongCat Pipeline
    pipe = LongCatImageEditPipeline.from_pretrained(
        args.model_path, 
        torch_dtype=torch.bfloat16
    ).to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    accelerator.wait_for_everyone()

    # 4. 开始推理
    for data_line in tqdm(
        data_list_process,
        desc=f"Generating on Rank {accelerator.process_index}",
        disable=not accelerator.is_main_process,
    ):

        metadata = data_line["metadata"]
        instruction = metadata["instruction"]
        # 如果想跳过已生成的文件，可以取消下面两行的注释（断点续传）
        if os.path.exists(data_line[args.save_key]) and (metadata["edit_level"] != 'Q4'):
            print(f"Edited image---[{data_line[args.save_key]}]---exists, continue...")
            continue

        # ================= 保留原来的 Prompt 截断逻辑 =================
        # try:
        #     max_len = getattr(pipe, 'tokenizer_max_length', 256)
        #     safe_text_len = max(10, max_len - 64)
        #     input_ids = pipe.tokenizer(instruction, add_special_tokens=False).input_ids
        #     if len(input_ids) > safe_text_len:
        #         truncated_ids = input_ids[:safe_text_len]
        #         instruction = pipe.tokenizer.decode(truncated_ids)
        # except Exception as e:
        #     words = instruction.split()
        #     if len(words) > 50:
        #         instruction = " ".join(words[:50])
        # =========================================================

        main_image_path = metadata["image_path"]
        reference_paths = metadata.get("reference", [])
        
        try:
            # 加载原图
            input_images = Image.open(main_image_path).convert("RGB")
            
            # 如果有 reference 图像，依次加载并追加到列表中
            # if reference_paths:
            #     for ref_path in reference_paths:
            #         input_images.append(Image.open(ref_path).convert("RGB"))
        except Exception as e:
            print(f"Error loading images for {metadata.get('save_name')}: {e}")
            continue
        
        # 推理与保存
        with torch.inference_mode():
            output = pipe(
                image=input_images,              # 传入图像列表
                prompt=instruction,              # LongCat 直接传入字符串 prompt
                negative_prompt='',              # LongCat 默认空负向 prompt
                guidance_scale=4.5,              # LongCat 默认 cfg=4.5
                num_inference_steps=50,          # LongCat 默认 50 步
                num_images_per_prompt=1,
                generator=torch.Generator(device=accelerator.device).manual_seed(args.seed)
            )

        image = output.images[0]
        image.save(data_line[args.save_key])

    print(
        f"[rank {accelerator.process_index}] "
        f"Inferences finished"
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
    main()