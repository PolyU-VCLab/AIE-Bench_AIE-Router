"""
A model worker executes the JoyAI-Image-Edit model.
"""

import uuid
import os
import io
import argparse
import torch
import numpy as np
import base64
from PIL import Image
from base_utils import *
from server_utils import *

from diffusers import JoyImageEditPipeline

from base_tool_worker import BaseToolWorker

worker_id = str(uuid.uuid4())[:6]
logger = build_logger(__file__, f"{__file__}_{worker_id}.log")

np.random.seed(3)

class JoyAIImageEditWorker(BaseToolWorker):
    def __init__(self, 
                 controller_addr, 
                 worker_addr = "auto",
                 worker_id = worker_id, 
                 no_register = False,
                 model_name = "joyaiedit",
                 model_path = "/path/to/ckpt/JoyAI-Image-Edit-Diffusers", # JoyAI 模型路径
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
        self.pipeline = JoyImageEditPipeline.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
        )
        self.pipeline.to("cuda")
        self.pipeline.set_progress_bar_config(disable=None)
        
    def generate(self, params):
        images_b64_list = params.get("images")
        prompt = params.get("instruction")
        
        if not images_b64_list or not isinstance(images_b64_list, list):
            logger.error("Missing or invalid 'images' list for the qwenimageedit input parameters.")
            return {"text": "Missing or invalid 'images' list for the qwenimageedit input parameters.", "error_code": 1}
        if prompt is None:
            logger.error("Missing 'instruction' for the qwenimageedit input parameters.")
            return {"text": "Missing 'instruction' for the qwenimageedit input parameters.", "error_code": 1}

        try:
            # 将传入的 base64 列表全部转换为 PIL Image 列表
            pil_images = []
            for b64_str in images_b64_list:
                img = base64_to_pil(b64_str).convert("RGB")
                pil_images.append(img)
            
            # 构造 JoyAI 专属的 prompt 格式
            formatted_prompts = [f"<|im_start|>user\n<image>\n{prompt}<|im_end|>\n"]
            
            with torch.inference_mode():
                output = self.pipeline(
                    image=pil_images[0],
                    prompt=formatted_prompts,
                    generator=torch.Generator(device="cuda").manual_seed(43),
                    num_inference_steps=30,   # JoyAI 默认 30 步
                    guidance_scale=4.0,       # JoyAI 默认 cfg=4.0
                )
                output_image = output.images[0]
                
                # 将生成的 PIL Image 转换为 Base64 字符串
                buffered = io.BytesIO()
                output_image.save(buffered, format="PNG")
                img_base64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                
                return {
                    "image": img_base64_str,
                    "text": "Success",
                    "error_code": 0
                }
            
        except Exception as e:
            logger.error(f"Error when joyaiedit: {e}")
            return {
                "text": f"Error during generation: {str(e)}", 
                "error_code": 1
            }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20011) # JoyAI 使用 20011 端口
    parser.add_argument("--worker-address", type=str, default="auto")
    parser.add_argument("--controller-address", type=str, default="http://localhost:20001")
    parser.add_argument("--limit-model-concurrency", type=int, default=5)
    parser.add_argument("--stream-interval", type=int, default=1)
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--model-path", type=str, default="/path/to/ckpt/JoyAI-Image-Edit-Diffusers")
    parser.add_argument("--model-name", type=str, default="joyaiedit")
    args = parser.parse_args()
    logger.info(f"args: {args}")

    worker = JoyAIImageEditWorker(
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