from ultralytics import SAM
import cv2
import numpy as np
import torch
from pathlib import Path
import os
import threading
import queue
import traceback
from delete_unlinked_fg import filter_disconnected_foregrounds
from logger import get_logger

logger = get_logger()

class FGCreator:
    """
    根据yolo标注框,借助sam提取图像前景,保存为rgba图片
    采用线程并发提高gpu利用率
    in:
    image_dir_path: pics dir
    sam_model_path: sam model dir 
    output_dir: default ./uav_fg
    nums: generates how many images, default np.inf
    out:
    图片文件夹
    """
    
    def __init__(self, image_dir_path: str, sam_model_path: str, output_dir: str = "./uav_fg", nums = np.inf):
        self.sam_model = SAM(sam_model_path)
        self.image_dir_path = image_dir_path
        self.output_dir = output_dir
        self.nums = nums
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        os.makedirs(output_dir, exist_ok=True)


    def batch(self):
        in_queue = queue.Queue(maxsize=16)  # 限制缓存堆积防内存溢出
        out_queue = queue.Queue(maxsize=16)
        success = 0
        fail = 0
        lock = threading.Lock()
        stop_event = threading.Event()

        def reader_worker():
            """Stage 1: CPU I/O - 异步读取图像、解析标签提取 boxes"""
            nonlocal fail, success
            for img_name in os.listdir(self.image_dir_path):
                if stop_event.is_set():
                    break
                img_path = os.path.join(self.image_dir_path, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    logger.warning(f"Failed to read image: {img_path}")
                    with lock: fail += 1
                    continue

                p = Path(img_path)
                label_path = Path(os.path.join("./labels", f"{p.stem}.txt"))
                if not label_path.exists():
                    logger.warning(f"Label file not found : {label_path}")
                    with lock: fail += 1
                    continue
                
                with open(label_path, "r") as f:
                    lines = f.readlines()
                
                boxes = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) != 5: continue
                    _, cx, cy, w, h = map(float, parts)
                    img_h, img_w = img.shape[:2]
                    x1 = cx * img_w - (w * img_w) / 2
                    y1 = cy * img_h - (h * img_h) / 2
                    x2 = cx * img_w + (w * img_w) / 2
                    y2 = cy * img_h + (h * img_h) / 2
                    
                    if abs(x2 - x1) > 150 and abs(y2 - y1) > 150:
                        boxes.append([x1, y1, x2, y2])

                if not boxes:
                    with lock: fail += 1
                    continue

                # 带超时阻塞等待，防止线程卡死
                while not stop_event.is_set():
                    try:
                        in_queue.put((img_name, img_path, img, boxes), timeout=1.0)
                        break
                    except queue.Full:
                        continue
            in_queue.put(None)

        def post_worker():
            """Stage 3: CPU密集型 - 并行图像形态学后处理与落地保存"""
            nonlocal success, fail
            while not stop_event.is_set():
                try:
                    item = out_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                
                if item is None:
                    out_queue.task_done()
                    break
                    
                img_name, img_path, img, mask = item

                try:
                    if mask.shape != img.shape[:2]:
                        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

                    # 第 1 次连通域：滤除面积小于 50 的孤立背景噪点色块
                    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
                    clean_mask = np.zeros_like(mask)
                    for i in range(1, num_labels):
                        if stats[i, cv2.CC_STAT_AREA] > 50:
                            clean_mask[labels == i] = 255
                    mask = clean_mask

                    # 填充小孔洞
                    # contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                    # if hierarchy is not None:
                    #     for i in range(len(contours)):
                    #         if hierarchy[0][i][3] != -1 and cv2.contourArea(contours[i]) < 5:
                    #             cv2.drawContours(mask, [contours[i]], 0, 255, -1)

                    # 第 2 次连通域：复用刚才洗净的 mask 判断碎片分离度，无需再次提取/阈值化！
                    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
                    valid_components = 0
                    for i in range(1, num_labels):
                        if stats[i, cv2.CC_STAT_AREA] > 2:
                            valid_components += 1

                    if valid_components > 1:
                        logger.info(f"删除非联通图片: {img_path} (发现 {valid_components} 个分离的部分)")
                        with lock: fail += 1
                    else:
                        # 融合 RGBA 并落地
                        rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
                        rgba[:, :, 3] = mask
                        img_stem = img_name.split(".")[0]
                        output_path = Path(self.output_dir) / f"{img_stem}_fg.png"
                        cv2.imwrite(str(output_path), rgba)
                        with lock: success += 1
                except Exception as e:
                    logger.error(f"Error post-processing {img_path}:\n{traceback.format_exc()}")
                    with lock: fail += 1
                finally:
                    out_queue.task_done()

        # ============ 启动流水线 ============
        reader_thread = threading.Thread(target=reader_worker)
        reader_thread.start()

        num_post_workers = 4  # 开启 4 个并发形态学处理线程
        post_threads = []
        for _ in range(num_post_workers):
            t = threading.Thread(target=post_worker)
            t.start()
            post_threads.append(t)

        # Stage 2: 主线程专门负责 GPU 推理模型运转，绝不执行耗时 I/O 阻塞
        try:
            while not stop_event.is_set():
                with lock:
                    if success >= self.nums:
                        stop_event.set()
                        break

                try:
                    item = in_queue.get(timeout=1.0)
                except queue.Empty:
                    if not reader_thread.is_alive(): break
                    continue

                if item is None:
                    in_queue.task_done()
                    break

                img_name, img_path, img, boxes = item
                try:
                    sam_results = self.sam_model.predict(img, verbose=False, save=False, bboxes=boxes, device=self.device)
                    if not sam_results or sam_results[0].masks is None:
                        logger.warning(f"SAM failed to generate masks for {img_path}")
                        with lock: fail += 1
                    else:
                        masks = sam_results[0].masks.data
                        # [关键 OOM 防御] 拿到 Mask 后立刻移出 GPU VRAM 并转成 Numpy，切断显存挂载
                        mask_np = torch.any(masks, dim=0).byte().cpu().numpy() * 255
                        
                        while not stop_event.is_set():
                            try:
                                out_queue.put((img_name, img_path, img, mask_np), timeout=1.0)
                                break
                            except queue.Full: continue
                except Exception as e:
                    logger.error(f"GPU processing error on {img_path}:\n{traceback.format_exc()}")
                    with lock: fail += 1
                finally:
                    in_queue.task_done()
        finally:
            # ============ 优雅退出 ============
            stop_event.set()
            
            # 清除输入队列解开 Reader 的 Full 阻塞死锁
            while not in_queue.empty():
                try:
                    in_queue.get_nowait()
                    in_queue.task_done()
                except queue.Empty: break

            for _ in range(num_post_workers):
                try: out_queue.put(None, timeout=1.0)
                except queue.Full: pass

            reader_thread.join()
            for t in post_threads: t.join()
            logger.info(f"Pipeline Batch finished! success:{success} fail:{fail}")
            
    
if __name__ == "__main__":
    img_dir = "./pic"
    sam_model_path = "/home/igs/CompactObjective/models/sam/sam2.1_b.pt" #需自行下载
    # https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_b.pt
    
    worker = FGCreator(img_dir, sam_model_path, output_dir="./uav_fg_5demo", nums=5)
    worker.batch()