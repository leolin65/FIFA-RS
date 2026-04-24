import os
import argparse
import numpy as np
from tqdm import tqdm
import logging
from glob import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import ipdb
from utils import setup_seed
from model.adapter import AdaptedCLIP
from model.clip import create_model
from dataset import get_dataset
from forward_utils import (
    get_adapted_text_embedding,
    get_adapted_single_class_text_embedding,
    calculate_similarity_map,
    calculate_seg_loss,
)
import warnings

# ✅ added/kept for memory control + AMP
import gc
from torch.cuda.amp import autocast, GradScaler

warnings.filterwarnings("ignore")

cpu_num = 4

os.environ["OMP_NUM_THREADS"] = str(cpu_num)
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
os.environ["MKL_NUM_THREADS"] = str(cpu_num)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
torch.set_num_threads(cpu_num)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def train_text_adapter(
    adapted_model: nn.Module,
    clip_surgery: nn.Module,
    text_norm_weight: float,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    start_epoch: int,
    save_path: str,
    text_epoch: int,
    dataset_name: str,
    img_size: int,
    logger: logging.Logger,
):
    
    adapted_model.train()
    adapted_model.clipmodel.eval()

    for epoch in range(start_epoch, text_epoch):
        logger.info(f"training text epoch {epoch}:")

        loss_list = []
        for input_data in tqdm(train_loader):
            image = input_data["image"].to(device)
            mask = input_data["mask"].to(device)
            class_names = input_data["class_name"]

            # forward text
            epoch_text_feature_dict = {}
            for class_name in list(set(class_names)):
                text_embedding = get_adapted_single_class_text_embedding(
                    adapted_model, dataset_name, class_name, device
                )
                epoch_text_feature_dict[class_name] = text_embedding
            epoch_text_feature = torch.stack(
                [epoch_text_feature_dict[class_name] for class_name in class_names],
                dim=0,
            )  # bs,768,2

            # forward image
            with torch.no_grad():
                _, patch_features = clip_surgery.encode_image(image, [6, 12, 18, 24])
                cls_token, _ = adapted_model.clipmodel.encode_image(image, [])
                cls_token = cls_token / cls_token.norm(dim=-1, keepdim=True)
                patch_features = [
                    clip_surgery.visual.ln_post(t[:, 1:, :]) for t in patch_features
                ]
                patch_features = [t @ clip_surgery.visual.proj for t in patch_features]
                patch_features = [
                    t / t.norm(dim=-1, keepdim=True) for t in patch_features
                ]
                patch_features = [t + cls_token.unsqueeze(1) for t in patch_features]

            # calculate similarity and get prediction
            for f in patch_features:
                patch_preds = calculate_similarity_map(f, epoch_text_feature, img_size)
                loss = calculate_seg_loss(patch_preds, mask)
                orthogonal_loss = (
                    (epoch_text_feature[:, :, 0] * epoch_text_feature[:, :, 1])
                    .sum(1)
                    .mean()
                ) ** 2
                loss += orthogonal_loss * text_norm_weight

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_list.append(loss.item())

        logger.info(f"loss: {np.mean(loss_list)}")
        ckp_path = os.path.join(save_path, "text_adapter.pth")
        # torch.save(
        #     {
        #         "epoch": epoch + 1,
        #         "text_adapter": adapted_model.text_adapter.state_dict(),
        #         "text_optimizer": optimizer.state_dict(),
        #     },
        #     ckp_path,
        # )

        torch.save(
            {
                "epoch": epoch + 1,
                "text_adapter": adapted_model.text_adapter.state_dict(),
                "text_layer_gates": adapted_model.text_layer_gates.detach().cpu(),
                "text_optimizer": optimizer.state_dict(),
            },
            ckp_path,
        )
                
    return adapted_model


def train_image_adapter(
    model: nn.Module,
    text_embeddings: torch.Tensor,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler,
    device: str,
    start_epoch: int,
    save_path: str,
    image_epoch: int,
    img_size: int,
    logger: logging.Logger,
    scaler: GradScaler,
    grad_accum: int = 1,
):
    """
    ✅ Stage-2 memory-friendly training:
      - AMP autocast + GradScaler
      - Gradient accumulation
      - Explicit tensor cleanup to reduce fragmentation
    """
    model.train()
    model.clipmodel.eval()

    grad_accum = max(1, int(grad_accum))


    for epoch in range(start_epoch, image_epoch):
        logger.info(f"training image epoch {epoch}:")
        loss_list = []

        # ✅ important: zero_grad once per epoch (like your test.py style, reduce overhead)
        optimizer.zero_grad(set_to_none=True)
        step_idx = 0

        for input_data in tqdm(train_loader):
            image = input_data["image"].to(device, non_blocking=True)
            mask = input_data["mask"].to(device, non_blocking=True)
            label = input_data["label"].to(device, non_blocking=True)

            B, C_img, H_img, W_img = image.shape

            # forward text
            class_names = input_data["class_name"]
            epoch_text_feature = torch.stack(
                [text_embeddings[class_name] for class_name in class_names], dim=0
            )

            # ------------------------------------------------------------
            # ✅ AMP forward + loss (this is the biggest memory saver)
            # ------------------------------------------------------------
            with autocast(enabled=scaler.is_enabled()):
                # forward image
                patch_features, det_feature = model(image)

                # ---------- Stage-2 image adapter with learnable multi-scale fusion ----------
                loss = 0.0

                # 1) image-level classification
                det_feature = det_feature.unsqueeze(1)                          # (B, 1, 768)
                cls_preds = torch.matmul(det_feature, epoch_text_feature)[:, 0] # (B, 2)
                loss = loss + F.cross_entropy(cls_preds, label)

                # 2) patch-level multi-scale seg branch
                all_patch_preds = []
                for f in patch_features:
                    patch_pred = calculate_similarity_map(
                        f,
                        epoch_text_feature,
                        img_size,
                        test=False,
                    )  # (B, 2, H, W)
                    all_patch_preds.append(patch_pred)

                # stack → (B, S, 2, H, W)
                patch_stack = torch.stack(all_patch_preds, dim=1)  # (B, S, 2, H, W)
                B2, S, C2, H_s, W_s = patch_stack.shape

                # (B, S, 2, H, W) → (B, 2, S, H, W) → (B*2, S, H, W)
                patch_stack = patch_stack.permute(0, 2, 1, 3, 4).reshape(B2 * C2, S, H_s, W_s)

                fused = model.ms_fusion(patch_stack)      # (B*2, 1, H, W)
                fused = fused.view(B2, C2, H_s, W_s)      # (B, 2, H, W)

                loss = loss + calculate_seg_loss(fused, mask)

            # track original loss (before grad_accum normalization)
            loss_value = float(loss.detach().float().cpu().item())

            # ------------------------------------------------------------
            # ✅ grad accumulation
            # ------------------------------------------------------------
            loss = loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_idx += 1

            # step every grad_accum steps
            if step_idx % grad_accum == 0:
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            loss_list.append(loss_value)

            # ------------------------------------------------------------
            # ✅ free big tensors ASAP to reduce fragmentation
            # ------------------------------------------------------------
            del image, mask, label, epoch_text_feature
            del patch_features, det_feature, cls_preds
            del all_patch_preds, patch_stack, fused
            gc.collect()

            # optional: occasionally empty cache (avoid too frequent)
            if (step_idx % 20) == 0:
                torch.cuda.empty_cache()

        # if the last steps didn't hit grad_accum boundary, still do a step
        if step_idx % grad_accum != 0:
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        logger.info(f"loss: {np.mean(loss_list)}")

        # save checkpoint
        # model_dict = {
        #     "epoch": epoch + 1,
        #     "image_adapter": model.image_adapter.state_dict(),
        #     "image_optimizer": optimizer.state_dict(),
        # }
        model_dict = {
            "epoch": epoch + 1,
            "image_adapter": model.image_adapter.state_dict(),
            "ms_fusion": model.ms_fusion.state_dict(),
            "image_layer_gates": model.image_layer_gates.detach().cpu(),
            "image_optimizer": optimizer.state_dict(),
        }
                
        torch.save(model_dict, os.path.join(save_path, "image_adapter.pth"))
        if (epoch + 1) % 1 == 0:
            ckp_path = os.path.join(save_path, f"image_adapter_{epoch + 1}.pth")
            torch.save(model_dict, ckp_path)

    return model


def main():
    parser = argparse.ArgumentParser(description="Training")

    # model
    parser.add_argument(
        "--model_name",
        type=str,
        default="ViT-L-14-336",
        help="clip model to use (default: ViT-L-14-336)",
    )
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--surgery_until_layer", type=int, default=20)
    parser.add_argument("--relu", action="store_true", help="use relu after projection")

    # training
    parser.add_argument("--dataset", type=str, default="VisA")
    parser.add_argument(
        "--training_mode",
        type=str,
        default="few_shot",
        choices=["few_shot", "full_shot"],
    )
    parser.add_argument("--shot", type=int, default=32, help="number of shots (0 means full shot)")
    parser.add_argument("--text_batch_size", type=int, default=16)
    parser.add_argument("--image_batch_size", type=int, default=2)
    parser.add_argument("--text_epoch", type=int, default=5, help="epochs for stage1")
    parser.add_argument("--image_epoch", type=int, default=20, help="epochs for stage2")
    parser.add_argument("--text_lr", type=float, default=0.00001, help="learning rate for stage1")
    parser.add_argument("--image_lr", type=float, default=0.0005, help="learning rate for stage2")
    parser.add_argument("--criterion", type=str, default=["dice_loss", "focal_loss"], nargs="+")

    # exp
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--save_path", type=str, default="ckpt/baseline")

    # hyper-parameters
    parser.add_argument("--text_norm_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--text_adapt_until", type=int, default=3)
    parser.add_argument("--image_adapt_until", type=int, default=6)

    # ✅ NEW: minimal args for memory saving
    parser.add_argument("--amp", action="store_true", help="use mixed precision training")
    parser.add_argument("--grad_accum", type=int, default=1, help="gradient accumulation steps")
    parser.add_argument("--disable_text_adapter", action="store_true", help="run ablation without text adapter")
    parser.add_argument("--disable_image_adapter", action="store_true", help="run ablation without image adapter")

    args = parser.parse_args()

    setup_seed(args.seed)

    os.makedirs(args.save_path, exist_ok=True)
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        filename=os.path.join(args.save_path, "train.log"),
        encoding="utf-8",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s:%(name)s:%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.info("args: %s", vars(args))

    # set device
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")

    # ✅ TF32 (optional)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ✅ AMP scaler
    scaler = GradScaler(enabled=(use_cuda and args.amp))

    # ========================================================
    # load model
    clip_surgery = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=device,
        pretrained="openai",
        require_pretrained=True,
    )
    clip_surgery.eval()
    clip_surgery.visual.DAPM_replace(DPAM_layer=args.surgery_until_layer)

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

    # set optimizer
    # text_optimizer = torch.optim.Adam(
    #     model.text_adapter.parameters(),
    #     lr=args.text_lr,
    #     betas=(0.5, 0.999),
    # )

    text_optimizer = None
    if not args.disable_text_adapter:
        text_optimizer = torch.optim.Adam(
            list(model.text_adapter.parameters()) + [model.text_layer_gates],
            lr=args.text_lr,
            betas=(0.5, 0.999),
        )

    # image_optimizer = torch.optim.Adam(
    #     list(model.image_adapter.parameters()) + list(model.ms_fusion.parameters()),
    #     lr=args.image_lr,
    #     betas=(0.5, 0.999),
    # )

    image_optimizer = None
    image_scheduler = None
    if not args.disable_image_adapter:
        image_optimizer = torch.optim.Adam(
            list(model.image_adapter.parameters())
            + list(model.ms_fusion.parameters())
            + [model.image_layer_gates],
            lr=args.image_lr,
            betas=(0.5, 0.999),
        )
        image_scheduler = MultiStepLR(image_optimizer, milestones=[16000, 32000], gamma=0.5)

    # ========================================================
    # load checkpoints if exists
    text_file = glob(args.save_path + "/text_adapter.pth")
    if args.disable_text_adapter:
        text_start_epoch = 0
        adapt_text = False
    elif len(text_file) > 0:
        checkpoint = torch.load(text_file[0])
        model.text_adapter.load_state_dict(checkpoint["text_adapter"])
        if "text_layer_gates" in checkpoint:
            model.text_layer_gates.data.copy_(checkpoint["text_layer_gates"].to(device))
        if text_optimizer is not None and "text_optimizer" in checkpoint:
            text_optimizer.load_state_dict(checkpoint["text_optimizer"])
        text_start_epoch = checkpoint["epoch"]
        adapt_text = not (text_start_epoch == (args.text_epoch - 1))
    elif args.text_epoch == 0:
        text_start_epoch = 0
        adapt_text = False
    else:
        text_start_epoch = 0
        adapt_text = True

    file = glob(args.save_path + "/image_adapter.pth")
    if args.disable_image_adapter:
        image_start_epoch = 0
    elif len(file) > 0:
        checkpoint = torch.load(file[0])
        image_start_epoch = checkpoint["epoch"]
        model.image_adapter.load_state_dict(checkpoint["image_adapter"])

        if "ms_fusion" in checkpoint:
            model.ms_fusion.load_state_dict(checkpoint["ms_fusion"])

        if "image_layer_gates" in checkpoint:
            model.image_layer_gates.data.copy_(checkpoint["image_layer_gates"].to(device))

        if image_optimizer is not None and "image_optimizer" in checkpoint:
            image_optimizer.load_state_dict(checkpoint["image_optimizer"])

    else:
        image_start_epoch = 0

    # ========================================================
    # load dataset
    if args.training_mode == "full_shot":
        args.shot = -1
    kwargs = {"num_workers": 4, "pin_memory": True} if use_cuda else {}
    logger.info("loading dataset ...")

    text_dataset, image_dataset = get_dataset(
        args.dataset,
        args.img_size,
        args.training_mode,
        args.shot,
        "train",
        logger,
    )

    text_dataloader = torch.utils.data.DataLoader(
        text_dataset, batch_size=args.text_batch_size, shuffle=True, **kwargs
    )

    logger.info("loading image adaptation dataset ...")
    image_dataloader = torch.utils.data.DataLoader(
        image_dataset, batch_size=args.image_batch_size, shuffle=True, **kwargs
    )

    # ========================================================
    # training
    if adapt_text and (not args.disable_text_adapter):
        model = train_text_adapter(
            adapted_model=model,
            clip_surgery=clip_surgery,
            text_norm_weight=args.text_norm_weight,
            train_loader=text_dataloader,
            optimizer=text_optimizer,
            device=device,
            start_epoch=text_start_epoch,
            dataset_name=args.dataset,
            save_path=args.save_path,
            text_epoch=args.text_epoch,
            img_size=args.img_size,
            logger=logger,
        )

    del text_dataloader, text_dataset, clip_surgery, text_optimizer
    torch.cuda.empty_cache()

    with torch.no_grad():
        if args.disable_text_adapter or args.text_epoch == 0:
            text_embeddings = get_adapted_text_embedding(clip_model, args.dataset, device)
        else:
            text_embeddings = get_adapted_text_embedding(model, args.dataset, device)

    if not args.disable_image_adapter:
        model = train_image_adapter(
            model=model,
            text_embeddings=text_embeddings,
            image_epoch=args.image_epoch,
            train_loader=image_dataloader,
            optimizer=image_optimizer,
            scheduler=image_scheduler,
            device=device,
            start_epoch=image_start_epoch,
            save_path=args.save_path,
            img_size=args.img_size,
            logger=logger,
            scaler=scaler,
            grad_accum=args.grad_accum,
        )
    else:
        logger.info("Skipping Stage-2 image adapter training (--disable_image_adapter).")


if __name__ == "__main__":
    main()