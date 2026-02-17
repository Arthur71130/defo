import os
import glob
import math
import random
import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import dino.vision_transformer as vits
from dino.utils import MultiCropWrapper, cosine_scheduler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_date_from_name(path: str):
    name = os.path.basename(path)
    prefix = name.split("_image_")[0]
    try:
        return datetime.strptime(prefix, "%d_%m_%Y")
    except ValueError:
        return datetime.min


def load_npy_as_hwc(path: str) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D tensor for {path}, got shape {arr.shape}")
    # Baseline data is stored as [C, H, W]
    if arr.shape[0] <= 32 and arr.shape[1] > 32 and arr.shape[2] > 32:
        arr = np.transpose(arr, (1, 2, 0))
    # Fallback for [H, W, C] is unchanged
    return arr


class AmazonROSSLDataset(Dataset):
    def __init__(self, data_path: str, patch_size: int, samples_per_epoch: int):
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch

        image_dir = os.path.join(data_path, "AMAZON", "IMAGES")
        ro_files = sorted(glob.glob(os.path.join(image_dir, "*_RO.npy")))
        if len(ro_files) < 2:
            raise FileNotFoundError(f"Need at least two *_RO.npy files in {image_dir}")

        grouped = {}
        for fp in ro_files:
            key = os.path.basename(fp).split("_image_")[-1]
            grouped.setdefault(key, []).append(fp)

        pairs = []
        for key, files in grouped.items():
            if len(files) < 2:
                continue
            ordered = sorted(files, key=parse_date_from_name)
            pairs.append((ordered[0], ordered[-1]))

        if not pairs:
            # Fallback: pair the first and last by date
            ordered = sorted(ro_files, key=parse_date_from_name)
            pairs = [(ordered[0], ordered[-1])]

        self.images = []
        for t1_path, t2_path in pairs:
            img_t1 = load_npy_as_hwc(t1_path)
            img_t2 = load_npy_as_hwc(t2_path)

            h = min(img_t1.shape[0], img_t2.shape[0])
            w = min(img_t1.shape[1], img_t2.shape[1])
            c = min(img_t1.shape[2], img_t2.shape[2])
            img_t1 = img_t1[:h, :w, :c]
            img_t2 = img_t2[:h, :w, :c]

            flat = np.concatenate(
                [img_t1.reshape(-1, c), img_t2.reshape(-1, c)],
                axis=0,
            )
            mean = flat.mean(axis=0, keepdims=True)
            std = flat.std(axis=0, keepdims=True) + 1e-6
            img_t1 = (img_t1 - mean) / std
            img_t2 = (img_t2 - mean) / std
            img_t1 = np.nan_to_num(img_t1, nan=0.0, posinf=0.0, neginf=0.0)
            img_t2 = np.nan_to_num(img_t2, nan=0.0, posinf=0.0, neginf=0.0)

            stacked = np.concatenate([img_t1, img_t2], axis=2).astype(np.float32)
            if stacked.shape[0] < patch_size or stacked.shape[1] < patch_size:
                continue
            self.images.append(stacked)

        if not self.images:
            raise RuntimeError("No valid RO image pair found after loading and shape checks.")

    def __len__(self):
        return self.samples_per_epoch

    def _sample_patch(self, image: np.ndarray) -> np.ndarray:
        h, w, _ = image.shape
        y = np.random.randint(0, h - self.patch_size + 1)
        x = np.random.randint(0, w - self.patch_size + 1)
        return image[y:y + self.patch_size, x:x + self.patch_size, :]

    def _augment_view(self, patch_chw: torch.Tensor) -> torch.Tensor:
        view = patch_chw.clone()

        if random.random() < 0.5:
            view = torch.flip(view, dims=[2])
        if random.random() < 0.5:
            view = torch.flip(view, dims=[1])

        # Random resized crop to create stronger view diversity.
        if random.random() < 0.8:
            size = view.shape[-1]
            crop_size = random.randint(int(0.7 * size), size)
            y = random.randint(0, size - crop_size)
            x = random.randint(0, size - crop_size)
            view = view[:, y:y + crop_size, x:x + crop_size]
            view = F.interpolate(
                view.unsqueeze(0),
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        # Spectral jitter and additive Gaussian noise.
        if random.random() < 0.8:
            jitter = 1.0 + 0.1 * torch.randn((view.shape[0], 1, 1), dtype=view.dtype)
            view = view * jitter
        if random.random() < 0.8:
            view = view + 0.02 * torch.randn_like(view)
        view = torch.nan_to_num(view, nan=0.0, posinf=0.0, neginf=0.0)
        view = torch.clamp(view, -5.0, 5.0)

        return view

    def __getitem__(self, _idx):
        image = self.images[np.random.randint(0, len(self.images))]
        patch = self._sample_patch(image)
        patch = torch.from_numpy(np.transpose(patch, (2, 0, 1))).float()
        return self._augment_view(patch), self._augment_view(patch)


class DINOLoss(nn.Module):
    def __init__(
        self,
        out_dim: int,
        ncrops: int,
        warmup_teacher_temp: float,
        teacher_temp: float,
        warmup_teacher_temp_epochs: int,
        nepochs: int,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.ncrops = ncrops
        self.register_buffer("center", torch.zeros(1, out_dim))

        self.teacher_temp_schedule = np.concatenate(
            (
                np.linspace(warmup_teacher_temp, teacher_temp, warmup_teacher_temp_epochs),
                np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp,
            )
        )

    def forward(self, student_output: torch.Tensor, teacher_output: torch.Tensor, epoch: int):
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.ncrops)

        temp = self.teacher_temp_schedule[epoch]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0.0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output: torch.Tensor):
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        batch_center = batch_center / teacher_output.shape[0]
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)


@torch.no_grad()
def ema_update(student: nn.Module, teacher: nn.Module, momentum: float):
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.data.mul_(momentum).add_((1.0 - momentum) * ps.detach().data)


def save_ssl_checkpoint(
    save_dir: str,
    epoch: int,
    student: nn.Module,
    teacher: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_value: float,
):
    os.makedirs(save_dir, exist_ok=True)
    last_ckpt = os.path.join(save_dir, "ssl_checkpoint_last.pth")
    teacher_weights = os.path.join(save_dir, "ssl_teacher_last.pth")
    student_weights = os.path.join(save_dir, "ssl_student_last.pth")

    torch.save(
        {
            "epoch": epoch,
            "student": student.state_dict(),
            "teacher": teacher.state_dict(),
            "optimizer": optimizer.state_dict(),
            "loss": loss_value,
        },
        last_ckpt,
    )
    torch.save({"teacher": teacher.backbone.state_dict()}, teacher_weights)
    torch.save({"student": student.backbone.state_dict()}, student_weights)


def main():
    parser = argparse.ArgumentParser(description="SSL pretraining for Amazon RO with DINO")
    parser.add_argument("--data_path", type=str, default="./DATA/")
    parser.add_argument("--experiment_mainpath", type=str, default="./EXPERIMENTS/")
    parser.add_argument("--overall_projectname", type=str, default="/PROVE")
    parser.add_argument("--experiment_name", type=str, default="/SSL_PRETRAIN/")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--samples_per_epoch", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--input_patch_size", type=int, default=128)
    parser.add_argument("--dino_patch_size", type=int, default=16)
    parser.add_argument("--dino_arch", type=str, default="vit_base")
    parser.add_argument("--out_dim", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--teacher_momentum", type=float, default=0.996)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    set_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    dataset = AmazonROSSLDataset(
        data_path=args.data_path,
        patch_size=args.input_patch_size,
        samples_per_epoch=args.samples_per_epoch,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    in_chans = dataset.images[0].shape[2]
    student_backbone = vits.__dict__[args.dino_arch](
        patch_size=args.dino_patch_size, in_chans=in_chans, num_classes=0
    )
    teacher_backbone = vits.__dict__[args.dino_arch](
        patch_size=args.dino_patch_size, in_chans=in_chans, num_classes=0
    )

    embed_dim = student_backbone.embed_dim
    student = MultiCropWrapper(
        student_backbone,
        vits.DINOHead(embed_dim, args.out_dim, norm_last_layer=True),
    )
    teacher = MultiCropWrapper(
        teacher_backbone,
        vits.DINOHead(embed_dim, args.out_dim, norm_last_layer=False),
    )

    student = student.to(device)
    teacher = teacher.to(device)
    teacher.load_state_dict(student.state_dict(), strict=True)
    for p in teacher.parameters():
        p.requires_grad = False

    dino_loss = DINOLoss(
        out_dim=args.out_dim,
        ncrops=2,
        warmup_teacher_temp=0.04,
        teacher_temp=0.07,
        warmup_teacher_temp_epochs=min(10, args.epochs),
        nepochs=args.epochs,
        student_temp=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_schedule = cosine_scheduler(
        base_value=args.lr,
        final_value=max(args.lr * 0.1, 1e-6),
        epochs=args.epochs,
        niter_per_ep=len(loader),
        warmup_epochs=min(5, args.epochs),
    )
    momentum_schedule = cosine_scheduler(
        base_value=args.teacher_momentum,
        final_value=1.0,
        epochs=args.epochs,
        niter_per_ep=len(loader),
    )

    save_dir = os.path.join(
        args.experiment_mainpath,
        args.overall_projectname.strip("/"),
        args.experiment_name.strip("/"),
        "checkpoints",
    )
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, "ssl_log.txt")

    print(f"SSL device: {device}")
    print(f"SSL dataset images: {len(dataset.images)}")
    print(f"Input channels for SSL encoder: {in_chans}")
    print(f"Saving SSL checkpoints to: {save_dir}")

    global_iter = 0
    for epoch in range(args.epochs):
        student.train()
        teacher.train()
        running_loss = 0.0

        for view_1, view_2 in loader:
            lr = lr_schedule[global_iter]
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            view_1 = view_1.to(device, non_blocking=True)
            view_2 = view_2.to(device, non_blocking=True)

            student_output = student([view_1, view_2])
            with torch.no_grad():
                teacher_output = teacher([view_1, view_2])
            student_output = torch.nan_to_num(student_output, nan=0.0, posinf=0.0, neginf=0.0)
            teacher_output = torch.nan_to_num(teacher_output, nan=0.0, posinf=0.0, neginf=0.0)

            loss = dino_loss(student_output, teacher_output, epoch)
            if not math.isfinite(loss.item()):
                print(f"Warning: non-finite SSL loss at epoch {epoch}, skipping this batch.")
                continue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                m = momentum_schedule[global_iter]
                ema_update(student, teacher, m)

            running_loss += loss.item()
            global_iter += 1

        epoch_loss = running_loss / max(1, len(loader))
        print(f"[SSL] Epoch {epoch + 1}/{args.epochs} - loss: {epoch_loss:.6f}")
        with open(log_path, "a") as f:
            f.write(f"epoch={epoch + 1} loss={epoch_loss:.6f}\n")

        save_ssl_checkpoint(
            save_dir=save_dir,
            epoch=epoch + 1,
            student=student,
            teacher=teacher,
            optimizer=optimizer,
            loss_value=epoch_loss,
        )

    print("SSL pretraining finished.")
    print(f"Teacher encoder checkpoint: {os.path.join(save_dir, 'ssl_teacher_last.pth')}")


if __name__ == "__main__":
    main()
