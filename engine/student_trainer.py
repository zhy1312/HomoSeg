import os
import logging
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import swanlab
import shutil
from tqdm import tqdm
from segmentation_models_pytorch.losses import (
    DiceLoss,
    FocalLoss,
    SoftBCEWithLogitsLoss,
)
from utils.metrics import mIoUMask
import argparse


class StudentTrainer:
    """Trainer for pseudo-label supervised segmentation."""

    def __init__(
        self,
        model: nn.Module,
        args: argparse.Namespace,
    ):
        self.device = args.device
        self.model = model
        self.args = args
        self.ignore_index = 4
        self.cls_layer = args.cls_layer
        self.cam_layer = args.cam_layer
        self.configure_loss(args)
        self.configure_optimizers(args)
        self.mode = args.mode

        self.checkpoint_dir = (
            Path(args.checkpoint_dir)
            if args.checkpoint_dir
            else Path("checkpoints/model/")
        )
        self.log_dir = Path(args.log_dir) if args.log_dir else Path("logs/")

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        if self.args.mode == "train":
            self.setup_logger()
            self.logger.info(f"Device: {self.device}")
            self.logger.info(f"config: {args}")

        self.best_metric = 0.0
        self.best_model_path = None

    def _save_best_model(self, current_metric, epoch, miou, fwiou):
        """Save the best model checkpoint, removing the previous one."""
        if self.best_model_path and os.path.exists(self.best_model_path):
            os.remove(self.best_model_path)

        model_name = f"best_model_epoch={epoch+1}_miou={miou:.4f}_fwiou={fwiou:.4f}.pth"
        model_path = self.checkpoint_dir / model_name

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        torch.save(self.model.state_dict(), model_path)
        self.best_model_path = str(model_path)
        self.logger.info(f"Saved best model: {model_name}")

    def configure_loss(self, args):
        """Configure loss functions."""
        cls_loss, seg_loss, cam_loss = args.loss_function

        if cls_loss == "bce":
            self.cls_loss_function = nn.BCEWithLogitsLoss()
        elif cls_loss == "mls":
            self.cls_loss_function = nn.MultiLabelSoftMarginLoss()

        if seg_loss == "dice":
            self.seg_loss_function = DiceLoss(
                mode="multiclass", ignore_index=self.ignore_index
            )
        elif seg_loss == "fl":
            self.seg_loss_function = FocalLoss(
                mode="multiclass", ignore_index=self.ignore_index
            )
        elif seg_loss == "bce":
            self.seg_loss_function = SoftBCEWithLogitsLoss()

        if cam_loss == "l1":
            self.cam_loss_function = nn.L1Loss()
        elif cam_loss == "mse":
            self.cam_loss_function = nn.MSELoss()

    def configure_optimizers(self, args):
        """Configure optimizer."""
        optimizer, lr, weight_decay = args.optimizer, args.lr, args.weight_decay
        if optimizer == "adam":
            self.optimizer = optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer == "sgd":
            self.optimizer = optim.SGD(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer == "adamw":
            self.optimizer = optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )

    def setup_logger(self):
        """Set up logger with console and file handlers."""
        self.logger = logging.getLogger("trainer")
        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_format = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            console_handler.setFormatter(console_format)
            self.logger.addHandler(console_handler)

            log_file = self.log_dir / f'training_{time.strftime("%Y%m%d_%H%M%S")}.log'
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(logging.INFO)
            file_format = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            file_handler.setFormatter(file_format)
            self.logger.addHandler(file_handler)

        swanlab_logger = logging.getLogger("swanlab")
        swanlab_logger.setLevel(logging.WARNING)
        self.swanlab = swanlab.init(project="wsss_pse", experiment_name=self.args.task_name, config=self.args, logdir=self.log_dir)

        try:
            source_trainer_py = Path(__file__).resolve()

            target_config_save_dir = self.log_dir / "config"
            target_config_save_dir.mkdir(parents=True, exist_ok=True)

            if source_trainer_py.exists() and source_trainer_py.is_file():
                shutil.copy2(
                    source_trainer_py, target_config_save_dir / source_trainer_py.name
                )
                self.logger.info(f"Saved {source_trainer_py.name} to {target_config_save_dir}")
            else:
                self.logger.warning(f"Trainer file not found at: {source_trainer_py}")

            source_config = Path(self.args.config)
            if source_config.exists() and source_config.is_file():
                shutil.copy2(source_config, target_config_save_dir / source_config.name)
                self.logger.info(f"Saved {source_config.name} to {target_config_save_dir}")
            else:
                self.logger.warning(f"Config file not found: {source_config}")
        except Exception as e:
            self.logger.error(f"Error saving config files: {e}")

    def train(self, train_loader, val_loader, test_loader):
        self.logger.info("Start training")

        for epoch in range(self.args.max_epochs):
            self.logger.info(f"Epoch {epoch+1}/{self.args.max_epochs}")
            self.train_epoch(train_loader, epoch)
            val_metrics, _ = self.validate(self.model, val_loader)

            miou = val_metrics["Val/mIoU"]
            fwiou = val_metrics["Val/fwIoU"]
            self.logger.info(f"miou: {miou:.4f}, fwiou: {fwiou:.4f}")
            current_metric = miou

            if current_metric > self.best_metric:
                self.best_metric = current_metric
                self._save_best_model(current_metric, epoch, miou, fwiou)
                self.logger.info(f"New best metric: {current_metric:.4f}")

        # Test best model
        self.logger.info("-" * 80)
        if self.best_model_path and os.path.exists(self.best_model_path):
            self.model.load_state_dict(torch.load(self.best_model_path))
            _, test_metrics = self.validate(self.model, test_loader, test=True)
            self.logger.info(f"Best model: {Path(self.best_model_path).name}")
            self.logger.info(
                f"  {test_metrics.Tissue_Intersection_over_Union()}"
            )
            self.logger.info(
                f"  mIoU: {test_metrics.Mean_Intersection_over_Union():.4f}, fwIoU: {test_metrics.Frequency_Weighted_Intersection_over_Union():.4f}"
            )

        self.logger.info("Training finished")
        self.swanlab.finish()

    def train_epoch(self, train_loader, epoch):
        self.model.train()

        pbar = tqdm(
            total=len(train_loader),
            desc=f"Epoch {epoch+1} [Train]",
            dynamic_ncols=True,
        )

        for batch in train_loader:
            filename, img, mask, label = batch

            img = img.to(self.device)
            mask = mask.to(self.device)

            seg_output, _, cls_outputs, cam_outputs = self.model(img)
            seg_loss = self.seg_loss_function(seg_output, mask)

            loss = seg_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                }
            )
            pbar.update(1)
            results = {
                "Train/Loss": loss.item(),
            }
            self.swanlab.log(results)

    def validate(self, model, loader, test=False):
        model.eval()

        avg_loss = 0.0
        metrics = mIoUMask(num_classes=self.args.num_classes)
        type = "Test" if test else "Val"

        pbar = tqdm(loader, desc=f"[{type}]", dynamic_ncols=True)

        with torch.no_grad():
            for i, batch in enumerate(pbar):
                img_name, img, mask = batch
                img = img.to(self.device)
                mask = mask.to(self.device)

                seg_output, _, _, cam = model(img)
                seg_loss = self.seg_loss_function(seg_output, mask)
                avg_loss += seg_loss.item()
                metrics(seg_output, mask)
            results = {
                f"{type}/Loss": avg_loss / len(loader),
                f"{type}/mIoU": metrics.Mean_Intersection_over_Union(),
                f"{type}/fwIoU": metrics.Frequency_Weighted_Intersection_over_Union(),
            }
            if self.mode == "train":
                self.swanlab.log(results)
            return results, metrics

    def infer(self, model, loader):
        import numpy as np
        from PIL import Image

        model.eval()
        results_img_dir = Path(self.args.log_dir) / "pred"
        results_img_dir.mkdir(parents=True, exist_ok=True)

        pbar = tqdm(loader, desc="[Infer]", dynamic_ncols=True)
        with torch.no_grad():
            for i, batch in enumerate(pbar):
                img_name, img, mask = batch
                img = img.to(self.device)
                mask = mask.to(self.device)
                seg_output, _, _, cam = model(img)
                output_softmax = torch.softmax(seg_output, dim=1)
                pseudo_masks = torch.argmax(output_softmax, dim=1).byte().cpu().numpy()

                if self.args.name == "BCSS-WSSS":
                    palette = [0] * 15
                    palette[0:3] = [255, 0, 0]
                    palette[3:6] = [0, 255, 0]
                    palette[6:9] = [0, 0, 255]
                    palette[9:12] = [153, 0, 255]
                    palette[12:15] = [255, 255, 255]
                elif self.args.name == "LUAD-HistoSeg":
                    palette = [0] * 15
                    palette[0:3] = [205, 51, 51]
                    palette[3:6] = [0, 255, 0]
                    palette[6:9] = [65, 105, 225]
                    palette[9:12] = [255, 165, 0]
                    palette[12:15] = [255, 255, 255]

                for j, pseudo_mask in enumerate(pseudo_masks):
                    seg_pil = Image.fromarray(np.uint8(pseudo_mask), mode="P")
                    seg_pil.putpalette(palette)
                    seg_pil.save(results_img_dir / f"{img_name[j]}")

    def load_checkpoint(self, checkpoint_path):
        """Load a checkpoint.

        Args:
            checkpoint_path: Path to the checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            epoch = checkpoint.get("epoch", 0)
            self.best_metric = checkpoint.get("best_metric", 0.0)
            self.logger.info(
                f"Loaded checkpoint: {checkpoint_path}, Epoch: {epoch}, Best metric: {self.best_metric:.4f}"
            )
        else:
            self.model.load_state_dict(checkpoint)
            self.logger.info(f"Loaded model weights: {checkpoint_path}")
