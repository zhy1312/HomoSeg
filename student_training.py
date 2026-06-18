import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse
import yaml
import torch
from pathlib import Path
from torch.utils.data import DataLoader
import warnings

warnings.filterwarnings("ignore")
from models.backbone import Model
from dataset.labelset import PseudoDataset
from engine.student_trainer import StudentTrainer
from easydict import EasyDict
from utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, required=True, help="Path to config file"
    )
    parser.add_argument(
        "--pre_log_dir", type=str, required=True, help="Log directory of pre-training (pseudo masks loaded from <pre_log_dir>/pseudo_mask)"
    )
    return parser.parse_args()


def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.load(f, yaml.FullLoader)
    return EasyDict(config)


def main():
    cmd_args = parse_args()

    args = load_config(cmd_args.config)
    args.update(vars(cmd_args))
    args.log_dir = Path(args.log_dir) / args.task_name
    args.checkpoint_dir = args.log_dir / "checkpoints"
    args.mask_dir = Path(args.pre_log_dir) / "pseudo_mask"

    set_seed(args.seed)

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {args.device}")

    print("Creating datasets...")
    train_dataset = PseudoDataset(
        data_dir=args.data_dir,
        dataset_name=args.name,
        mask_dir=args.mask_dir,
        split="train",
        img_size=args.img_size,
    )

    val_dataset = PseudoDataset(
        data_dir=args.data_dir,
        dataset_name=args.name,
        mask_dir=args.mask_dir,
        split="val",
        img_size=args.img_size,
    )
    test_dataset = PseudoDataset(
        data_dir=args.data_dir,
        dataset_name=args.name,
        mask_dir=args.mask_dir,
        split="test",
        img_size=args.img_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print(f"Train size: {len(train_loader)}, Val size: {len(val_loader)}")

    print("Creating model...")
    model = Model(
        seg_model=args.seg_model,
        backbone=args.backbone,
        pretrained=args.pretrained,
        img_size=args.img_size,
        class_num=args.num_classes,
    ).to(args.device)

    print("Creating trainer...")
    trainer = StudentTrainer(model, args=args)

    if args.mode == "train":
        print("Start training...")
        trainer.train(
            train_loader, val_loader, test_loader
        )
        print("Training finished!")
    elif args.mode == "test":
        model_paths = list(trainer.checkpoint_dir.glob("best_model_*.pth"))
        if not model_paths:
            print("No best model found in checkpoint directory.")
        else:
            model_path = model_paths[0]
            state_dict = torch.load(model_path, map_location=args.device)
            model.load_state_dict(state_dict, strict=False)
            _, test_metrics = trainer.validate(model, test_loader, test=True)
            print(
                f"Model: {model_path}, {test_metrics.Tissue_Intersection_over_Union()}, mIoU:{test_metrics.Mean_Intersection_over_Union():.4f}, fwIoU:{test_metrics.Frequency_Weighted_Intersection_over_Union():.4f}"
            )
            print("Testing finished!")
    elif args.mode == "infer":
        model_paths = list(trainer.checkpoint_dir.glob("best_model_*.pth"))
        if not model_paths:
            print("No best model found in checkpoint directory.")
        else:
            model.load_state_dict(torch.load(model_paths[0]))
            trainer.infer(model, test_loader)
            print("Inference finished!")


if __name__ == "__main__":
    main()
