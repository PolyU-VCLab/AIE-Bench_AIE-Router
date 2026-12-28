import os
import json
import requests
from io import BytesIO
from PIL import Image
import serpapi

class GoogleImageSearcher:
    def __init__(self, api_key: str = os.getenv("SERPAPI_API_KEY", "")):
        """初始化 SerpApi 客户端"""
        self.api_key = api_key
        self.client = serpapi.Client(api_key=self.api_key)

    def search(self, query: str, top_k: int = 3, save_dir: str = None) -> list:
        """
        搜索并下载图片，返回 PIL.Image 对象列表
        """
        params = {
            "engine": "google_images",
            "q": query,
            "location": "Austin, Texas, United States",
            "google_domain": "google.com",
            "hl": "en",
            "gl": "us"
        }

        # 如果提供了保存目录，则在内部创建一个以 query 命名的子文件夹
        query_save_dir = None
        if save_dir:
            query_save_dir = os.path.join(save_dir, "search_images", query.replace(" ", "_"))
            os.makedirs(query_save_dir, exist_ok=True)

        print(f"      [Search API] 正在通过 SerpApi 搜索: '{query}' ...")
        downloaded_images = []

        try:
            results = self.client.search(params)
            images_results = results.get("images_results", [])
            
            if not images_results:
                print("      [Search API] 未找到图片结果。")
                return []

            # 保存搜索元数据
            if query_save_dir:
                json_path = os.path.join(query_save_dir, "search_results.json")
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(images_results[:top_k], f, ensure_ascii=False, indent=4)

            # 下载前 top_k 张图片
            for i, img_data in enumerate(images_results[:top_k], start=1):
                original_image_url = img_data.get("original")
                if not original_image_url:
                    continue
                    
                try:
                    response = requests.get(original_image_url, timeout=10)
                    response.raise_for_status()
                    
                    # 转换为 PIL Image 对象供 Pipeline 使用
                    img = Image.open(BytesIO(response.content)).convert("RGB")
                    downloaded_images.append(img)
                    
                    # 保存到本地
                    if query_save_dir:
                        ext = original_image_url.split(".")[-1][:4]
                        if ext.lower() not in ['jpg', 'jpeg', 'png', 'gif', 'webp']:
                            ext = "jpg"
                        img_path = os.path.join(query_save_dir, f"image_{i}.{ext}")
                        img.save(img_path)
                        print(f"      [Search API] 成功保存参考图: {img_path}")
                        
                except Exception as e:
                    print(f"      [Search API 警告] 图片下载失败 {original_image_url}: {e}")
                    
        except Exception as e:
            print(f"      [Search API 错误] 搜索请求失败: {e}")

        return downloaded_images