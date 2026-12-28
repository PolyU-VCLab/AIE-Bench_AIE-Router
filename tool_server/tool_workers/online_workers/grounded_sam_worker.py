"""
A model worker executes the Grounded-SAM 2 model locally.
"""
import sys
import os
import argparse
import uuid
import base64
from io import BytesIO
from typing import Tuple

import torch
import numpy as np
from PIL import Image

# --- GroundingDINO & SAM 2 Imports ---
from groundingdino.util import box_ops
from groundingdino.util.inference import load_model, predict
import groundingdino.datasets.transforms as T
import pycocotools.mask as mask_util

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# --- Base Worker Imports ---
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from base_tool_worker import BaseToolWorker
from tool_server.tool_workers.online_workers.utils import build_logger

worker_id = str(uuid.uuid4())[:6]
logger = build_logger(__file__, f"logs/workers/{os.path.basename(__file__)}_{worker_id}.log")


class GroundedSAMWorker(BaseToolWorker):
    def __init__(
        self,
        controller_addr,
        worker_addr,
        worker_id,
        no_register,
        model_path,
        model_config,
        sam2_checkpoint,
        sam2_config,
        device,
        limit_model_concurrency,
        host,
        port,
    ):
        # 【修改点】：先保存 Grounded-SAM 特有的配置
        self.model_config = model_config
        self.sam2_checkpoint = sam2_checkpoint
        self.sam2_config = sam2_config

        # 然后再调用父类的 __init__，这样父类内部调用 init_model() 时就能找到这些属性了
        super().__init__(
            controller_addr=controller_addr,
            worker_addr=worker_addr,
            worker_id=worker_id,
            no_register=no_register,
            model_path=model_path,
            model_name="grounded_sam",  # 固定模型名称
            device=device,
            limit_model_concurrency=limit_model_concurrency,
            host=host,
            port=port
        )

    def init_model(self):
        """
        在 BaseToolWorker 的 __init__ 中会被自动调用。
        用于在本地初始化模型和图像预处理。
        """
        self.transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        # 1. 本地初始化 Grounding DINO
        logger.info(f"Loading GroundingDINO locally on worker {self.worker_id} ..., model_path:{self.model_path}, \
            model_config:{self.model_config}")
        self.model = load_model(
            model_config_path=self.model_config,
            model_checkpoint_path=self.model_path,
            device=self.device,
        )
        self.model.to(self.device)
        self.model.eval()

        # 2. 本地初始化 SAM 2
        logger.info(f"Loading SAM 2 locally on worker {self.worker_id} ...")
        self.sam = build_sam2(self.sam2_config, self.sam2_checkpoint, device=self.device)
        self.sam_predictor = SAM2ImagePredictor(self.sam)

    def load_image(self, image_path: str) -> Tuple[np.ndarray, torch.Tensor]:
        if os.path.exists(image_path):
            image_source = Image.open(image_path).convert("RGB")
        else:
            # base64 decoding
            image_source = Image.open(BytesIO(base64.b64decode(image_path))).convert("RGB")

        image = np.asarray(image_source)
        image_transformed, _ = self.transform(image_source, None)
        return image, image_transformed

    @torch.inference_mode()
    def generate(self, params):
        """
        核心推理逻辑。BaseToolWorker 会通过 generate_gate 调用此方法，并自动处理 OOM 等异常。
        """
        text_prompt = params["caption"]
        image_path = params["image"]
        box_threshold = params.get("box_threshold", 0.3)
        text_threshold = params.get("text_threshold", 0.25)

        image_np, image = self.load_image(image_path)
        
        # --- 1. 运行 Grounding DINO 获取检测框 ---
        boxes, logits, phrases = predict(
            model=self.model, 
            image=image, 
            caption=text_prompt, 
            box_threshold=box_threshold, 
            text_threshold=text_threshold,
            device=self.device
        )
        boxes = boxes.tolist()
        # 保留两位小数
        boxes = [[round(x, 2) for x in box] for box in boxes]
        logits = [round(x, 2) for x in logits.tolist()]

        h, w, _ = image_np.shape
        pred_dict = {
            "boxes": boxes,
            "logits": logits,
            "phrases": phrases,
            "size": [h, w],  # H,W
        }

        # --- 2. 运行 SAM 2 获取分割掩码 ---
        if len(boxes) > 0:
            boxes_tensor = torch.Tensor(boxes).to(self.device)
            # GroundingDINO 输出归一化的 cxcywh，转为绝对坐标 xyxy
            boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes_tensor) * torch.Tensor([w, h, w, h]).to(self.device)
            input_boxes = boxes_xyxy.cpu().numpy()

            device_type = "cuda" if "cuda" in str(self.device) else "cpu"
            with torch.autocast(device_type, dtype=torch.bfloat16):
                self.sam_predictor.set_image(image_np)
                masks, _, _ = self.sam_predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_boxes,
                    multimask_output=False,
                )
            
            # SAM2 masks 形状处理
            if masks.ndim == 4:
                masks = masks[:, 0]
            
            # RLE 编码
            maskrls_list = []
            for mask in masks:
                mask_uint8 = mask.astype(np.uint8)
                mask_rle = mask_util.encode(np.array(mask_uint8[:, :, None], order="F"))[0]
                mask_rle["counts"] = mask_rle["counts"].decode("utf-8")
                maskrls_list.append(mask_rle)
        else:
            maskrls_list = []
        
        pred_dict['masks_rle'] = maskrls_list
        
        # 添加 BaseToolWorker 期望的通用返回字段
        pred_dict['text'] = "Success"
        pred_dict['error_code'] = 0
        
        return pred_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=20005)
    parser.add_argument("--worker-address", type=str, default="auto")
    parser.add_argument("--controller-address", type=str, default="http://localhost:21001")

    parser.add_argument(
        "--model-path", type=str, default="/path/to/ckpt/Grounded-SAM/GroundingDINO/groundingdino_swint_ogc.pth"
    )
    parser.add_argument(
        "--model-config", type=str, default="/path/to/ckpt/Grounded-SAM/GroundingDINO_SwinT_OGC.py"
    )
    
    parser.add_argument(
        "--sam2-checkpoint", type=str, default="/path/to/sam2/checkpoints/sam2.1_hiera_large.pt"
    )
    parser.add_argument(
        "--sam2-config", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml"
    )
    
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--limit-model-concurrency", type=int, default=5)
    parser.add_argument("--stream-interval", type=int, default=2)
    parser.add_argument("--no-register", action="store_true")
    
    args = parser.parse_args()
    logger.info(f"args: {args}")

    worker = GroundedSAMWorker(
        controller_addr=args.controller_address,
        worker_addr=args.worker_address,
        worker_id=worker_id,
        no_register=args.no_register,
        model_path=args.model_path,
        model_config=args.model_config,
        sam2_checkpoint=args.sam2_checkpoint,
        sam2_config=args.sam2_config,
        device=args.device,
        limit_model_concurrency=args.limit_model_concurrency,
        host=args.host,
        port=args.port,
    )
    
    # BaseToolWorker 内部封装了 uvicorn.run
    worker.run()