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
from dataset.labelset import LabelDataset
from dataset.unlabelset import UnlabelDataset
from engine.teacher_trainer import TeacherTrainer
from easydict import EasyDict
from utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, required=True, help="Path to config file"
    )
    return parser.parse_args()


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.load(f, yaml.FullLoader)
    return EasyDict(config)


class RepeatSampler(torch.utils.data.Sampler):
    """Sampler that repeats the dataset to match a target length."""

    def __init__(self, data_source, num_samples):
        self.data_source = data_source
        self.num_samples = num_samples

    def __iter__(self):
        n = len(self.data_source)
        if n == 0:
            return iter([])
        n_repeats = self.num_samples // n
        n_left = self.num_samples % n

        indices = []
        for _ in range(n_repeats):
            indices.append(torch.randperm(n))
        if n_left > 0:
            indices.append(torch.randperm(n)[:n_left])

        return iter(torch.cat(indices).tolist())

    def __len__(self):
        return self.num_samples


def main():
    cmd_args = parse_args()

    args = load_config(cmd_args.config)
    args.update(vars(cmd_args))
    args.log_dir = Path(args.log_dir) / args.task_name
    args.checkpoint_dir = args.log_dir / "checkpoints"

    set_seed(args.seed)

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {args.device}")

    print("Creating datasets...")

    aug_mode = getattr(args, "aug_mode", "all")
    if aug_mode == "all":
        use_weak_aug = True
        use_strong_aug = True
    elif aug_mode == "weak":
        use_weak_aug = True
        use_strong_aug = False
    elif aug_mode == "strong":
        use_weak_aug = False
        use_strong_aug = True
    elif aug_mode == "none":
        use_weak_aug = False
        use_strong_aug = False
    else:
        use_weak_aug = True
        use_strong_aug = True

    label_train_dataset = LabelDataset(
        data_dir=args.data_dir,
        dataset_name=args.name,
        split=args.split,
        img_size=args.img_size,
        use_weak_aug=use_weak_aug,
        use_strong_aug=use_strong_aug,
    )

    label_val_dataset = LabelDataset(
        data_dir=args.data_dir,
        dataset_name=args.name,
        split="val",
        img_size=args.img_size,
    )
    label_test_dataset = LabelDataset(
        data_dir=args.data_dir,
        dataset_name=args.name,
        split="test",
        img_size=args.img_size,
    )
    unlabel_train_dataset = UnlabelDataset(
        data_dir=args.data_dir,
        dataset_name=args.name,
        split="train",
        img_size=args.img_size,
        use_weak_aug=use_weak_aug,
        use_strong_aug=use_strong_aug,
    )

    sampler = None
    shuffle = True
    if len(label_train_dataset) < len(unlabel_train_dataset):
        print(f"Labeled dataset is smaller ({len(label_train_dataset)}) than unlabeled ({len(unlabel_train_dataset)}). Using RepeatSampler.")
        sampler = RepeatSampler(label_train_dataset, len(unlabel_train_dataset))
        shuffle = False

    label_train_loader = DataLoader(
        label_train_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    label_val_loader = DataLoader(
        label_val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    label_test_loader = DataLoader(
        label_test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    unlabel_train_loader = DataLoader(
        unlabel_train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    unlabel_infer_dataset = UnlabelDataset(
        data_dir=args.data_dir,
        dataset_name=args.name,
        split="infer",
        img_size=args.img_size,
    )
    unlabel_infer_loader = DataLoader(
        unlabel_infer_dataset,
        batch_size=1,
        num_workers=args.num_workers,
    )

    print(f"Train size: {len(label_train_loader)}, Val size: {len(label_val_loader)}")

    print("Creating model...")
    model = Model(
        seg_model=args.seg_model,
        backbone=args.backbone,
        pretrained=args.pretrained,
        img_size=args.img_size,
        class_num=args.num_classes,
    ).to(args.device)

    print("Creating trainer...")
    trainer = TeacherTrainer(model, args=args)

    if args.mode == "train":
        print("Start training...")
        trainer.train(
            label_train_loader, unlabel_train_loader, label_val_loader, label_test_loader,
            infer_loader=unlabel_infer_loader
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
            _, test_metrics = trainer.validate(model, label_test_loader, test=True)
            print(
                f"Model: {model_path}, {test_metrics.Tissue_Intersection_over_Union()}, mIoU:{test_metrics.Mean_Intersection_over_Union():.4f}, fwIoU:{test_metrics.Frequency_Weighted_Intersection_over_Union():.4f}"
            )
            print("Testing finished!")
    elif args.mode == "infer":
        model_paths = list(trainer.checkpoint_dir.glob("best_model_*.pth"))
        if not model_paths:
            print("No best model found in checkpoint directory.")
        else:
            state_dict = torch.load(model_paths[0], map_location=args.device)
            model.load_state_dict(state_dict, strict=False)
            trainer.infer(model, unlabel_infer_loader)
            print("Inference finished!")


if __name__ == "__main__":
    main()
