"""
A model worker executes the FireRed-Image-Edit model.
"""

import uuid
import os
import re
import io
import argparse
import torch
import numpy as np
import base64
from PIL import Image
from base_utils import *
from server_utils import *
import matplotlib.pyplot as plt

from diffusers import QwenImageEditPlusPipeline

from base_tool_worker import BaseToolWorker

GB = 1 << 30

worker_id = str(uuid.uuid4())[:6]
logger = build_logger(__file__, f"{__file__}_{worker_id}.log")
model_semaphore = None

np.random.seed(3)

class FireRedImageEditWorker(BaseToolWorker):
    def __init__(self, 
                 controller_addr, 
                 worker_addr = "auto",
                 worker_id = worker_id, 
                 no_register = False,
                 model_name = "firerededit",
                 model_path = "/path/to/ckpt/FireRed-Image-Edit-1.1", # 修改为 FireRed 的默认模型路径
                 model_base = "", 
                 load_8bit = False, 
                 load_4bit = False, 
                 device = "",
                 limit_model_concurrency = 1,
                 host = "0.0.0.0",
                 port = None,
                 model_semaphore = None,
                 ):
        super().__init__(
            controller_addr,
            worker_addr,
            worker_id,
            no_register,
            model_path,
            model_base,
            model_name,
            load_8bit,
            load_4bit,
            device,
            limit_model_concurrency,
            host,
            port,
            model_semaphore
            )
        self.model_path = model_path

    def init_model(self):
        logger.info(f"Initializing model {self.model_name} from {self.model_path}...")
        # 按照 FireRed 官方代码，在 from_pretrained 中直接指定 torch_dtype=torch.bfloat16
        self.pipeline = QwenImageEditPlusPipeline.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
        )
        self.pipeline.to("cuda")
        self.pipeline.set_progress_bar_config(disable=None)
        
    def generate(self, params):
        # ================= 核心修改部分 =================
        # 接收图像列表字段 "images" 而不是单一的 "image"
        images_b64_list = params.get("images")
        prompt = params.get("instruction")
        
        if not images_b64_list or not isinstance(images_b64_list, list):
            logger.error("Missing or invalid 'images' list for the fireredimageedit input parameters.")
            return {"text": "Missing or invalid 'images' list for the fireredimageedit input parameters.", "error_code": 1}
        if prompt is None:
            logger.error("Missing 'prompt' for the fireredimageedit input parameters.")
            return {"text": "Missing 'prompt' for the fireredimageedit input parameters.", "error_code": 1}

        try:
            # 遍历解码所有的 base64 图像并转为 PIL Image
            imgs = []
            for img_b64 in images_b64_list:
                img = base64_to_pil(img_b64).convert("RGB")
                imgs.append(img)
            
            # 按照 FireRed 的推理逻辑构造 inputs
            inputs = {
                "image": imgs, # 直接传入解析好的 PIL Image 列表 (包含 img, mask, ref_imgs 等)
                "prompt": prompt,
                "generator": torch.Generator(device="cuda").manual_seed(49), # 修复了 generator 的设备绑定
                "true_cfg_scale": 4.0,
                "guidance_scale": 1.0,
                "negative_prompt": " ",
                "num_inference_steps": 40,
                "num_images_per_prompt": 1,
            }
            # ===============================================

            with torch.inference_mode():
                output = self.pipeline(**inputs)
                output_image = output.images[0]
                
                # 保存到本地用于调试
                        # os.makedirs(save_dir, exist_ok=True)
                # output_image.save(os.path.join(save_dir, "fireredimageedit.png"))
                # logger.info("Image successfully generated and saved.")
                
                # 将生成的 PIL Image 转换为 Base64 字符串
                buffered = io.BytesIO()
                output_image.save(buffered, format="PNG")
                img_base64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                
                # 返回标准的 JSON 可序列化字典
                return {
                    "image": img_base64_str,
                    "text": "Success",
                    "error_code": 0
                }
            
        except Exception as e:
            logger.error(f"Error when fireredimageedit: {e}")
            # 统一错误返回格式，确保包含 text 和 error_code
            return {
                "text": f"Error during generation: {str(e)}", 
                "error_code": 1
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20010) # 如果和之前的 worker 同时运行，建议修改端口，例如 20010
    parser.add_argument("--worker-address", type=str,
        default="auto")
    parser.add_argument("--controller-address", type=str,
        default="http://localhost:20001")
    parser.add_argument("--limit-model-concurrency", type=int, default=5)
    parser.add_argument("--stream-interval", type=int, default=1)
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--model-path", type=str, default="/path/to/ckpt/FireRed-Image-Edit-1.1")
    parser.add_argument("--model-name", type=str, default="firerededit")
    args = parser.parse_args()
    logger.info(f"args: {args}")

    worker = FireRedImageEditWorker(
        controller_addr=args.controller_address,
        worker_addr=args.worker_address,
        worker_id=worker_id,
        limit_model_concurrency=args.limit_model_concurrency,
        host = args.host,
        port = args.port,
        no_register = args.no_register,
        model_name = args.model_name,
        model_path = args.model_path
    )
    worker.run()