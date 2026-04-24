import os
import argparse
import numpy as np
from tqdm import tqdm
import logging
from glob import glob
from pandas import DataFrame, Series
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import re

from utils import setup_seed, cos_sim
from model.adapter import AdaptedCLIP
from model.clip import create_model
from dataset import get_dataset, DOMAINS
from forward_utils import (
    get_adapted_text_embedding,
    calculate_similarity_map,
    metrics_eval,
    visualize,
)
import warnings
import gc


warnings.filterwarnings("ignore")

cpu_num = 4

os.environ["OMP_NUM_THREADS"] = str(cpu_num)
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
os.environ["MKL_NUM_THREADS"] = str(cpu_num)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
torch.set_num_threads(cpu_num)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def get_support_features(model, support_loader, device):  #raise NotImplementedError("get_support_features() is outdated and should not be used.")
    
    all_features = []
    for input_data in support_loader:  # bs always=1. training for an epoch first, Then use this updated model for memory bank construction.
        image = input_data[0].to(device)
        patch_tokens = model(image)
        patch_tokens = [t.reshape(-1, 768) for t in patch_tokens]
        all_features.append(patch_tokens)
    support_features = [
        torch.cat([all_features[j][i] for j in range(len(all_features))], dim=0)
        for i in range(len(all_features[0]))
    ]
    return support_features



# def get_predictions(
#     model,
#     class_text_embeddings,
#     test_loader,
#     device,
#     img_size,
#     dataset="MVTec",
# ):
#     """
#     最終版 get_predictions（修正版，支援 dataloader 回傳 dict）:
#     - pixel branch: 使用 multi-scale similarity map + ms_fusion 得到 fused pixel map
#     - image branch: 使用 CLIP-style cosine + softmax 的 anomaly 機率當 image score

#     假設 test_loader 每個 batch 回傳：
#         input_data["image"]     : (B, C, H, W)
#         input_data["mask"]      : (B, 1, H, W)  或 (B, H, W)
#         input_data["label"]     : (B,)
#         input_data["file_name"] : list[str]
#         input_data["class_name"]: list[str]（同一 batch 只會有一個 class）

#     假設 AdaptedCLIP 的 forward 介面為：
#         patch_features, det_feature = model(image)
#         其中 patch_features: List[Tensor(B, L, C)]
#              det_feature   : Tensor(B, C)
#     """
#     model.eval()

#     preds_pixel = []   # list of (B, H, W)
#     preds_image = []   # list of (B,)
#     labels_pixel = []  # list of (B, 1, H, W)
#     labels_image = []  # list of (B,)
#     file_names_all = []

#     domain = DOMAINS[dataset]

#     with torch.no_grad():
#         # ⭐ 關鍵：從 dict 拿資料，而不是 tuple unpack
#         for input_data in tqdm(test_loader):
#             # -------------------------------------------------
#             # 1. 搬到 device
#             # -------------------------------------------------
#             image = input_data["image"].to(device, non_blocking=True)   # (B,C,H,W)
#             mask  = input_data["mask"].to(device, non_blocking=True)    # (B,1,H,W) or (B,H,W)
#             label = input_data["label"].to(device, non_blocking=True)   # (B,)

#             file_name  = input_data["file_name"]                         # list[str]
#             class_name = input_data["class_name"]                        # list[str]
#             # 這裡假設一個 batch 只有單一 class
#             assert len(set(class_name)) == 1, "mixed class not supported in one batch"

#             # 確保 mask shape = (B,1,H,W)
#             if mask.dim() == 3:            # (B,H,W)
#                 mask = mask.unsqueeze(1)   # → (B,1,H,W)

#             B = image.size(0)

#             # -------------------------------------------------
#             # 2. text feature（這個 class 的 text embedding）
#             #    class_text_embeddings: (C, 2) (normal, abnormal)
#             # -------------------------------------------------
#             epoch_text_feature = class_text_embeddings.to(device)  # (C,2)

#             # -------------------------------------------------
#             # 3. forward image → multi-scale patch features + det_feature
#             #    這裡直接呼叫 model(image)，不再使用 return_features 參數
#             # -------------------------------------------------
#             patch_features, det_feature = model(image)   # ✅ 修正點

#             # -------------------------------------------------
#             # 4. pixel branch: multi-scale similarity → ms_fusion
#             # -------------------------------------------------
#             scale_maps = []  # 每個元素: (B, 1, H, W) (只取 abnormal channel)
#             for pf in patch_features:
#                 # pf: (B, L, C)
#                 pixel_map_2ch = calculate_similarity_map(
#                     patch_features=pf,
#                     epoch_text_feature=epoch_text_feature,
#                     img_size=img_size,
#                     test=True,
#                     domain=domain,
#                 )  # (B, 2, H, W)

#                 # 只取 abnormal 通道（index = 1）
#                 scale_maps.append(pixel_map_2ch[:, 1:2, :, :])  # (B,1,H,W)

#             # (B, S, H, W)
#             patch_stack = torch.cat(scale_maps, dim=1)

#             # multi-scale fusion → (B,1,H,W)
#             fused_pixel = model.ms_fusion(patch_stack)   # (B,1,H,W)
#             fused_pixel = fused_pixel.squeeze(1)         # (B,H,W)

#             preds_pixel.append(fused_pixel.cpu().numpy())
#             labels_pixel.append(mask.cpu().numpy())
#             labels_image.append(label.cpu().numpy())
#             file_names_all.extend(file_name)

#             # -------------------------------------------------
#             # 5. image branch: CLIP-style cosine + softmax
#             # -------------------------------------------------
#             epoch_text_feature_norm = F.normalize(epoch_text_feature, dim=0)  # (C,2)
#             det_feature_norm = F.normalize(det_feature, dim=-1)              # (B,C)

#             # (B,2) = [score_normal, score_abnormal]
#             logits_2d = torch.matmul(det_feature_norm, epoch_text_feature_norm)

#             # 使用 P(abnormal) 當 image-level score，對 AUROC 較穩定
#             probs_2d = torch.softmax(logits_2d, dim=1)  # (B,2)
#             image_score = probs_2d[:, 1]                # P(abnormal)

#             preds_image.append(image_score.cpu().numpy())

#     # ---------------------------------------------------------
#     # 6. 整理輸出（與 metrics_eval 介面對齊）
#     # ---------------------------------------------------------
#     pixel_label = np.concatenate(labels_pixel, axis=0)   # (N,1,H,W)
#     image_label = np.concatenate(labels_image, axis=0)   # (N,)
#     pixel_preds = np.concatenate(preds_pixel, axis=0)    # (N,H,W)
#     image_preds = np.concatenate(preds_image, axis=0)    # (N,)

#     return pixel_label, image_label, pixel_preds, image_preds, file_names_all

def get_predictions(
    model,
    class_text_embeddings,
    test_loader,
    device,
    img_size,
    dataset="MVTec",
):
    """
    穩定版 get_predictions：

    - pixel branch:
        對每個 multi-scale patch_features 呼叫 calculate_similarity_map(..., test=True)，
        其回傳 (B,1,H,W) 單通道 anomaly map，最後對多尺度做 channel-wise mean fusion。

    - image branch:
        使用 CLIP-style cosine + softmax P(abnormal) 當 image score，
        後續再交給 metrics_eval 做 top-k reweight 來提升 image AUROC。
    """
    model.eval()

    preds_pixel = []   # list of (B, H, W)
    preds_image = []   # list of (B,)
    labels_pixel = []  # list of (B, 1, H, W)
    labels_image = []  # list of (B,)
    file_names_all = []

    domain = DOMAINS[dataset]

    with torch.no_grad():
        for input_data in tqdm(test_loader):
            # -------------------------------------------------
            # 1. 搬到 device
            # -------------------------------------------------
            image = input_data["image"].to(device, non_blocking=True)   # (B,C,H,W)
            mask  = input_data["mask"].to(device, non_blocking=True)    # (B,1,H,W) or (B,H,W)
            label = input_data["label"].to(device, non_blocking=True)   # (B,)

            file_name  = input_data["file_name"]   # list[str]
            class_name = input_data["class_name"]  # list[str]
            assert len(set(class_name)) == 1, "mixed class not supported in one batch"

            # 確保 mask shape = (B,1,H,W)
            if mask.dim() == 3:            # (B,H,W)
                mask = mask.unsqueeze(1)   # → (B,1,H,W)

            B = image.size(0)

            # -------------------------------------------------
            # 2. text feature（這個 class 的 text embedding）
            #    class_text_embeddings: (C, 2) (normal, abnormal)
            # -------------------------------------------------
            epoch_text_feature = class_text_embeddings.to(device)  # (C,2)

            # -------------------------------------------------
            # 3. forward image → multi-scale patch features + det_feature
            # -------------------------------------------------
            patch_features, det_feature = model(image)  # 不再用 return_features=True

            # 有些實作可能回傳 Tensor 而不是 list，統一包成 list
            if isinstance(patch_features, torch.Tensor):
                patch_features_list = [patch_features]
            else:
                patch_features_list = list(patch_features)

            # -------------------------------------------------
            # 4. pixel branch: multi-scale similarity → simple mean fusion
            #    calculate_similarity_map(test=True) 回傳 (B,1,H,W) 單通道 anomaly map
            # -------------------------------------------------
            scale_maps = []  # 每個元素: (B,1,H,W)

            for pf in patch_features_list:
                pixel_map = calculate_similarity_map(
                    patch_features=pf,                  # (B, N, C_feat)
                    epoch_text_feature=epoch_text_feature,  # (C,2)
                    img_size=img_size,
                    test=True,
                    domain=domain,
                )  # ★ 這裡的 pixel_map 形狀 = (B,1,H,W)

                # 正常情況下一定是 (B,1,H,W)，這裡不再做 shape[1] < 2 的判斷
                scale_maps.append(pixel_map)

            if len(scale_maps) == 0:
                # 理論上不會發生，保險起見給 0 map
                fused_pixel = torch.zeros(
                    (B, img_size, img_size), device=device, dtype=torch.float32
                )
            # elif len(scale_maps) == 1:
            #     fused_pixel = scale_maps[0].squeeze(1)  # (B,H,W)
            # else:
            #     # (S,B,1,H,W) → 對 S 維平均 → (B,1,H,W) → squeeze → (B,H,W)
            #     scale_stack = torch.stack(scale_maps, dim=0)      # (S,B,1,H,W)
            #     fused_pixel = scale_stack.mean(dim=0).squeeze(1)  # (B,H,W)

            elif len(scale_maps) == 1:
                fused_pixel = scale_maps[0].squeeze(1)
            else:
                # scale_maps: list of (B,1,H,W)
                patch_stack = torch.cat(scale_maps, dim=1)   # (B,S,H,W)
                fused_pixel = model.ms_fusion(patch_stack).squeeze(1)  # (B,H,W)

            preds_pixel.append(fused_pixel.cpu().numpy())
            labels_pixel.append(mask.cpu().numpy())
            labels_image.append(label.cpu().numpy())
            file_names_all.extend(file_name)

            # -------------------------------------------------
            # 5. image branch: CLIP-style cosine + softmax P(abnormal)
            # -------------------------------------------------
            epoch_text_feature_norm = F.normalize(epoch_text_feature, dim=0)  # (C,2)
            det_feature_norm = F.normalize(det_feature, dim=-1)              # (B,C_feat)

            logits_2d = torch.matmul(det_feature_norm, epoch_text_feature_norm)  # (B,2)
            probs_2d = torch.softmax(logits_2d, dim=1)  # (B,2)
            image_score = probs_2d[:, 1]                # P(abnormal)

            preds_image.append(image_score.cpu().numpy())

    # ---------------------------------------------------------
    # 6. 整理輸出（與 metrics_eval 介面對齊）
    # ---------------------------------------------------------
    pixel_label = np.concatenate(labels_pixel, axis=0)   # (N,1,H,W)
    image_label = np.concatenate(labels_image, axis=0)   # (N,)
    pixel_preds = np.concatenate(preds_pixel, axis=0)    # (N,H,W)
    image_preds = np.concatenate(preds_image, axis=0)    # (N,)

    return pixel_label, image_label, pixel_preds, image_preds, file_names_all


def main():
    parser = argparse.ArgumentParser(description="Training")
    # model
    parser.add_argument(
        "--model_name",
        type=str,
        default="ViT-L-14-336",
        help="ViT-B-16-plus-240, ViT-L-14-336",
    )
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--relu", action="store_true")
    # testing
    parser.add_argument("--dataset", type=str, default="MVTec")
    parser.add_argument("--shot", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=6)
    # exp
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--save_path", type=str, default="ckpt/baseline")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--text_norm_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_until", type=int, default=3)
    parser.add_argument("--image_adapt_until", type=int, default=6)
    parser.add_argument("--disable_text_adapter", action="store_true", help="run ablation without text adapter")
    parser.add_argument("--disable_image_adapter", action="store_true", help="run ablation without image adapter")

    args = parser.parse_args()
    # ========================================================
    setup_seed(args.seed)
    # check save_path and setting logger
    os.makedirs(args.save_path, exist_ok=True)
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        filename=os.path.join(args.save_path, "test.log"),
        encoding="utf-8",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s:%(name)s:%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    logger.info("args: %s", vars(args))
    # set device
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    # ========================================================
    # load model
    clip_model = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=device,
        pretrained="openai",
        require_pretrained=True,
    )
    clip_model.eval()
    model = AdaptedCLIP(
        clip_model=clip_model,
        text_adapt_weight=args.text_adapt_weight,
        image_adapt_weight=args.image_adapt_weight,
        text_adapt_until=args.text_adapt_until,
        image_adapt_until=args.image_adapt_until,
        relu=args.relu,
        enable_text_adapter=not args.disable_text_adapter,
        enable_image_adapter=not args.disable_image_adapter,
    ).to(device)
    model.eval()

    # ---------- 1) 只載入一次 text adapter ----------
    text_file = glob(args.save_path + "/text_adapter.pth")
    if (not args.disable_text_adapter) and len(text_file) > 0:
        checkpoint = torch.load(text_file[0], map_location=device)
        # model.text_adapter.load_state_dict(checkpoint["text_adapter"])
        
        model.text_adapter.load_state_dict(checkpoint["text_adapter"])

        if "text_layer_gates" in checkpoint:
            model.text_layer_gates.data.copy_(checkpoint["text_layer_gates"].to(device))
            
        
        adapt_text = True
    else:
        adapt_text = False

    # ---------- 2) 只建一次 dataset + dataloader ----------
    kwargs = {"num_workers": 2, "pin_memory": True} if use_cuda else {}
    image_datasets = get_dataset(
        args.dataset,
        args.img_size,
        None,
        args.shot,
        "test",
        logger=logger,
    )
    dataloaders = {
        class_name: torch.utils.data.DataLoader(
            image_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            **kwargs,
        )
        for class_name, image_dataset in image_datasets.items()
    }

    # ---------- 3) 只算一次「所有 class 的 text embeddings」 ----------
    # with torch.no_grad():
    with torch.inference_mode():
        if adapt_text:
            text_embeddings = get_adapted_text_embedding(
                model, args.dataset, device
            )
        else:
            text_embeddings = get_adapted_text_embedding(
                clip_model, args.dataset, device
            )

    # ---------- 4) 對每個 image_adapter checkpoint 重複跑 inference ----------
    # files = sorted(glob(args.save_path + "/image_adapter_*.pth"))
    # files = files[-5:]  # 例如只測最後 5 個
    # assert len(files) > 0, "image adapter checkpoint not found"

    # for file in files:
    #     checkpoint = torch.load(file, map_location=device)
    #     model.image_adapter.load_state_dict(checkpoint["image_adapter"])
    #     test_epoch = checkpoint["epoch"]
    #     logger.info("-----------------------------------------------")
    #     logger.info("load model from epoch %d", test_epoch)
    #     logger.info("-----------------------------------------------")

    ckpt_paths = glob(os.path.join(args.save_path, "image_adapter_*.pth"))
    if args.disable_image_adapter:
        ckpt_paths = []

    def extract_epoch(path: str) -> int:
        """
        將 '.../image_adapter_17.pth' → 17
        """
        m = re.search(r"image_adapter_(\d+)\.pth", os.path.basename(path))
        return int(m.group(1)) if m else -1

    # ✅ 用「epoch 數字」排序（關鍵修正）
    ckpt_paths = sorted(ckpt_paths, key=extract_epoch)

    if args.disable_image_adapter:
        files = [None]
        print("Will evaluate image-only disabled baseline (no image adapter checkpoint).")
    else:
        assert len(ckpt_paths) > 0, "image adapter checkpoint not found"
        # ✅ 只取最後 20 個（可自行調整）
        files = ckpt_paths[-10:]
        print("Will evaluate image_adapter epochs:", [extract_epoch(f) for f in files])

    for file in files:
        if file is not None:
            checkpoint = torch.load(file, map_location=device)
            model.image_adapter.load_state_dict(checkpoint["image_adapter"])

            if "ms_fusion" in checkpoint:
                model.ms_fusion.load_state_dict(checkpoint["ms_fusion"])

            if "image_layer_gates" in checkpoint:
                model.image_layer_gates.data.copy_(checkpoint["image_layer_gates"].to(device))
            test_epoch = checkpoint.get("epoch", extract_epoch(file))
        else:
            test_epoch = 0

        logger.info("-----------------------------------------------")
        logger.info("load model from epoch %d", test_epoch)
        logger.info("-----------------------------------------------")

        # df = DataFrame(
        #     columns=[
        #         "class name",
        #         "pixel AUC",
        #         "pixel AP",
        #         "image AUC",
        #         "image AP",
        #     ]
        # )

        df = DataFrame(
            columns=[
                "class name",
                "pixel AUC",
                "pixel AP",
                "F1",
                "IoU",
                "image AUC",
                "image AP",
            ]
        )
                

        # 對每個 class 用「已經準備好的 dataloader + text embedding」直接測
        for class_name, image_dataloader in dataloaders.items():
            # with torch.no_grad():
            with torch.inference_mode():
                class_text_embeddings = text_embeddings[class_name]
                masks, labels, preds, preds_image, file_names = get_predictions(
                    model=model,
                    class_text_embeddings=class_text_embeddings,
                    test_loader=image_dataloader,
                    device=device,
                    img_size=args.img_size,
                    dataset=args.dataset,
                )

            if args.visualize:
                visualize(
                    masks,
                    preds,
                    file_names,
                    args.save_path,
                    args.dataset,
                    class_name=class_name,
                )
            class_result_dict = metrics_eval(
                masks,
                labels,
                preds,
                preds_image,
                class_name,
                domain=DOMAINS[args.dataset],
            )
            df.loc[len(df)] = Series(class_result_dict)

            # 釋放巨大 arrays，避免跑到下一個 epoch RAM 碎片化/累積
            del masks, labels, preds, preds_image, file_names
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        # df.loc[len(df)] = df.mean()
        df.loc[len(df)] = df.mean(numeric_only=True)
        df.loc[len(df) - 1]["class name"] = "Average"
        logger.info("final results:\n%s", df.to_string(index=False, justify="center"))





if __name__ == "__main__":
    main()
