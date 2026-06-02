from torchvision import transforms
from perlin import perlin_mask
from enum import Enum

import numpy as np
import pandas as pd
import random, math

import PIL
import torch
import torch.nn.functional as F
import os
import glob

_CLASSNAMES = [
    "carpet","grid","leather","tile","wood",
    "bottle","cable","capsule","hazelnut","metal_nut",
    "pill","screw","toothbrush","transistor","zipper",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def _denorm(img: torch.Tensor) -> torch.Tensor:
    # img: (3,H,W) normalized by ImageNet stats → return [0,1] approx
    mean = torch.tensor(IMAGENET_MEAN, dtype=img.dtype, device=img.device).view(3,1,1)
    std  = torch.tensor(IMAGENET_STD,  dtype=img.dtype, device=img.device).view(3,1,1)
    x = img * std + mean
    return x.clamp(0., 1.)

def _renorm(img01: torch.Tensor) -> torch.Tensor:
    # img01: (3,H,W) in [0,1] → normalize by ImageNet
    mean = torch.tensor(IMAGENET_MEAN, dtype=img01.dtype, device=img01.device).view(3,1,1)
    std  = torch.tensor(IMAGENET_STD,  dtype=img01.dtype, device=img01.device).view(3,1,1)
    x = (img01 - mean).div(std + 1e-8)
    return x

def _rand_rect(h, w, min_frac=0.15, max_frac=0.6):
    rh = int(np.clip(np.random.uniform(min_frac, max_frac) * h, 1, h))
    rw = int(np.clip(np.random.uniform(min_frac, max_frac) * w, 1, w))
    y0 = np.random.randint(0, max(1, h - rh + 1))
    x0 = np.random.randint(0, max(1, w - rw + 1))
    return y0, x0, rh, rw

def _fftshift2(x):
    # x: (..., H, W)
    h, w = x.shape[-2:]
    return torch.roll(torch.roll(x, shifts=h//2, dims=-2), shifts=w//2, dims=-1)

def _ifftshift2(x):
    h, w = x.shape[-2:]
    return torch.roll(torch.roll(x, shifts=-(h//2), dims=-2), shifts=-(w//2), dims=-1)

class DatasetSplit(Enum):
    TRAIN = "train"
    TEST = "test"

class MVTecDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for MVTec with Texture-Free LAS operators.
    """

    def __init__(
            self,
            source,
            anomaly_source_path='/root/dataset/dtd/images',
            dataset_name='mvtec',
            classname='leather',
            resize=288,
            imagesize=288,
            split=DatasetSplit.TRAIN,
            rotate_degrees=0,
            translate=0,
            brightness_factor=0,
            contrast_factor=0,
            saturation_factor=0,
            gray_p=0,
            h_flip_p=0,
            v_flip_p=0,
            distribution=0,
            mean=0.5,
            std=0.1,
            fg=0,
            rand_aug=1,
            downsampling=8,
            scale=0,
            batch_size=8,
            # NEW: enable self-contained GLASS-TF (no external textures)
            texture_free=True,
            **kwargs,
    ):
        super().__init__()
        self.source = source
        self.split = split
        self.batch_size = batch_size
        self.distribution = distribution
        self.mean = mean
        self.std = std
        self.fg = fg
        self.rand_aug = rand_aug
        self.downsampling = downsampling
        self.resize = resize if self.distribution != 1 else [resize, resize]
        self.imgsize = imagesize
        self.imagesize = (3, self.imgsize, self.imgsize)
        self.classname = classname
        self.dataset_name = dataset_name
        self.texture_free = texture_free  # NEW

        ##############n
        # ========= NEW: class groups + operator probabilities =========
        self.texture_classes = {"carpet", "grid", "leather", "tile", "wood"}
        self.is_texture = self.classname in self.texture_classes

        if self.is_texture:
            # Texture categories → emphasize frequency edits
            self._ops   = ["freqlas", "styleshift", "patchmix"]
            self._probs = [0.50,      0.30,         0.20]
        else:
            # Object categories → emphasize patch-level pastes
            self._ops   = ["patchmix", "styleshift", "freqlas"]
            #self._probs = [0.50,       0.30,         0.20]
            #self._probs = [0.60,       0.30,         0.20]######################n toothbrush
            self._probs = [0.60,       0.25,         0.15]######################n toothbrush new added for tb only
        # ===============================================================
        ################n

        if self.distribution != 1 and (self.classname == 'toothbrush' or self.classname == 'wood'):
            self.resize = round(self.imgsize * 329 / 288)

        xlsx_path = './datasets/excel/' + self.dataset_name + '_distribution.xlsx'
        if self.fg == 2:  # choose by file
            try:
                df = pd.read_excel(xlsx_path)
                self.class_fg = df.loc[df['Class'] == self.dataset_name + '_' + classname, 'Foreground'].values[0]
            except Exception:
                self.class_fg = 1
        elif self.fg == 1:  # with foreground mask
            self.class_fg = 1
        else:               # without foreground mask
            self.class_fg = 0

        self.imgpaths_per_class, self.data_to_iterate = self.get_image_data()
        # Keep the original DTD list so --no-texture_free can still work
        self.anomaly_source_paths = sorted(
            1 * glob.glob(anomaly_source_path + "/*/*.jpg")
            + 0 * list(next(iter(self.imgpaths_per_class.values())).values())[0]
        )

        self.transform_img = transforms.Compose([
            transforms.Resize(self.resize),
            transforms.ColorJitter(brightness_factor, contrast_factor, saturation_factor),
            transforms.RandomHorizontalFlip(h_flip_p),
            transforms.RandomVerticalFlip(v_flip_p),
            transforms.RandomGrayscale(gray_p),
            transforms.RandomAffine(rotate_degrees,
                                    translate=(translate, translate),
                                    scale=(1.0 - scale, 1.0 + scale),
                                    interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(self.imgsize),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self.transform_mask = transforms.Compose([
            transforms.Resize(self.resize),
            transforms.CenterCrop(self.imgsize),
            transforms.ToTensor(),
        ])

    def rand_augmenter(self):
        list_aug = [
            transforms.ColorJitter(contrast=(0.8, 1.2)),
            transforms.ColorJitter(brightness=(0.8, 1.2)),
            transforms.ColorJitter(saturation=(0.8, 1.2), hue=(-0.2, 0.2)),
            transforms.RandomHorizontalFlip(p=1),
            transforms.RandomVerticalFlip(p=1),
            transforms.RandomGrayscale(p=1),
            transforms.RandomAutocontrast(p=1),
            transforms.RandomEqualize(p=1),
            transforms.RandomAffine(degrees=(-45, 45)),
        ]
        aug_idx = np.random.choice(np.arange(len(list_aug)), 3, replace=False)
        transform_aug = transforms.Compose([
            transforms.Resize(self.resize),
            list_aug[aug_idx[0]],
            list_aug[aug_idx[1]],
            list_aug[aug_idx[2]],
            transforms.CenterCrop(self.imgsize),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        return transform_aug

    # --------------- GLASS-TF operators ---------------

    def _sample_same_class_good(self, exclude_path=None):
        pool = self.imgpaths_per_class.get(self.classname, {}).get("good", [])
        if not pool:
            # fallback: any image in class
            pool = sum(self.imgpaths_per_class.get(self.classname, {}).values(), [])
        # avoid picking the same file if possible
        if exclude_path in pool and len(pool) > 1:
            pool = [p for p in pool if p != exclude_path]
        return np.random.choice(pool)

    def _op_patchmix(self, image: torch.Tensor, image_path: str) -> torch.Tensor:
        """
        Return a donor image from same class (already transformed & normalized).
        The outer mixer will restrict it to the Perlin mask region.
        """
        donor_path = self._sample_same_class_good(exclude_path=image_path)
        donor = PIL.Image.open(donor_path).convert("RGB")
        donor = (self.rand_augmenter() if self.rand_aug else self.transform_img)(donor)
        return donor  # (3,H,W), normalized

    # def _op_freq_las(self, image: torch.Tensor) -> torch.Tensor:
    #     """
    #     Frequency shaping on a denormalized copy, then re-normalize.
    #     """
    #     x01 = _denorm(image)  # [0,1]
    #     C, H, W = x01.shape
    #     # Work in frequency domain per-channel
    #     X = torch.fft.fft2(x01, dim=(-2, -1))
    #     Xshift = _fftshift2(X)

    #     # Build ring / lowpass mask
    #     yy, xx = torch.meshgrid(torch.arange(H, device=X.device), torch.arange(W, device=X.device), indexing='ij')
    #     cy, cx = H / 2.0, W / 2.0
    #     rr = torch.sqrt((yy - cy)**2 + (xx - cx)**2)
    #     rmax = rr.max()

    #     mode = np.random.choice(["boost_high", "boost_mid", "atten_low"])
    #     if mode == "boost_high":
    #         r1, r2 = 0.35*rmax, 0.85*rmax
    #         gain = np.random.uniform(1.2, 1.8)
    #         mask = ((rr >= r1) & (rr <= r2)).float()
    #         scale = 1 + (gain - 1) * mask
    #     elif mode == "boost_mid":
    #         r1, r2 = 0.15*rmax, 0.45*rmax
    #         gain = np.random.uniform(1.2, 1.6)
    #         mask = ((rr >= r1) & (rr <= r2)).float()
    #         scale = 1 + (gain - 1) * mask
    #     else:  # atten_low
    #         r1 = 0.15 * rmax
    #         gain = np.random.uniform(0.6, 0.9)
    #         mask = (rr <= r1).float()
    #         scale = 1 + (gain - 1) * mask

    #     scale = scale.unsqueeze(0)  # (1,H,W) broadcast to channels
    #     Xshift = Xshift * scale
    #     X_ishift = _ifftshift2(Xshift)
    #     x_new = torch.fft.ifft2(X_ishift, dim=(-2, -1)).real
    #     x_new = x_new.clamp(0., 1.)
    #     return _renorm(x_new)
    def _op_freq_las(self, image: torch.Tensor) -> torch.Tensor:
        x01 = _denorm(image)
        C,H,W = x01.shape
        X = torch.fft.fft2(x01, dim=(-2,-1))
        Xs = _fftshift2(X)

        yy, xx = torch.meshgrid(torch.arange(H, device=X.device), torch.arange(W, device=X.device), indexing='ij')
        cy, cx = H/2.0, W/2.0
        rr = torch.sqrt((yy-cy)**2 + (xx-cx)**2)
        rmax = rr.max()

        mode = np.random.choice(["boost_high","boost_mid","atten_low"])
        # stronger gains for textures
        hi_gain = np.random.uniform(1.6, 1.8) if self.is_texture else np.random.uniform(1.2, 1.6)
        mid_gain = np.random.uniform(1.3, 1.5) if self.is_texture else np.random.uniform(1.2, 1.4)

        if mode == "boost_high":
            r1, r2 = 0.35*rmax, 0.85*rmax
            gain = hi_gain
            mask = ((rr >= r1) & (rr <= r2)).float()
            scale = 1 + (gain - 1) * mask
        elif mode == "boost_mid":
            r1, r2 = 0.15*rmax, 0.45*rmax
            gain = mid_gain
            mask = ((rr >= r1) & (rr <= r2)).float()
            scale = 1 + (gain - 1) * mask
        else:
            r1 = 0.15*rmax
            gain = np.random.uniform(0.6, 0.9)
            mask = (rr <= r1).float()
            scale = 1 + (gain - 1) * mask

        scale = scale.unsqueeze(0)
        Xs = Xs * scale
        Xi = _ifftshift2(Xs)
        x_new = torch.fft.ifft2(Xi, dim=(-2,-1)).real
        x_new = x_new.clamp(0.,1.)
        return _renorm(x_new)


    def _op_style_shift(self, image: torch.Tensor, image_path: str) -> torch.Tensor:
        """
        AdaIN-like channelwise mean/std shift toward another same-class image (normalized space).
        """
        donor_path = self._sample_same_class_good(exclude_path=image_path)
        donor = PIL.Image.open(donor_path).convert("RGB")
        donor = self.transform_img(donor)  # normalized

        mean_x = image.mean(dim=(1,2), keepdim=True)
        std_x  = image.std(dim=(1,2), keepdim=True).clamp_min(1e-5)
        mean_y = donor.mean(dim=(1,2), keepdim=True)
        std_y  = donor.std(dim=(1,2), keepdim=True).clamp_min(1e-5)

        # Move only partway toward donor stats for stability
        alpha = np.random.uniform(0.4, 0.9)
        mean_t = (1 - alpha) * mean_x + alpha * mean_y
        std_t  = (1 - alpha) * std_x  + alpha * std_y

        x_hat = (image - mean_x) / std_x
        styled = x_hat * std_t + mean_t
        return styled

    # ---------------------------------------------------

    def __getitem__(self, idx):
        classname, anomaly, image_path, mask_path = self.data_to_iterate[idx]
        image = PIL.Image.open(image_path).convert("RGB")
        image = self.transform_img(image)  # (3,H,W) normalized

        mask_fg = mask_s = aug_image = torch.tensor([1.0])
        if self.split == DatasetSplit.TRAIN:
            # Build augmentation source (aug) either with GLASS-TF ops or legacy DTD
            if self.texture_free:
                # Decide which operator to use
                op = np.random.choice(self._ops, p=self._probs)###############n

                #op = np.random.choice(["patchmix", "freqlas", "styleshift"])#####n
                if op == "patchmix":
                    aug = self._op_patchmix(image, image_path)
                elif op == "freqlas":
                    aug = self._op_freq_las(image)
                else:
                    aug = self._op_style_shift(image, image_path)
            else:
                # Legacy DTD path (kept for A/B)
                aug = PIL.Image.open(np.random.choice(self.anomaly_source_paths)).convert("RGB")
                aug = (self.rand_augmenter() if self.rand_aug else self.transform_img)(aug)

            # Foreground mask (optional)
            if self.class_fg:
                fgmask_path = image_path.split(classname)[0] + 'fg_mask/' + classname + '/' + os.path.split(image_path)[-1]
                mask_fg = PIL.Image.open(fgmask_path)
                mask_fg = torch.ceil(self.transform_mask(mask_fg)[0])  # (H,W) in {0,1}

            # Perlin masks (small & large)
            mask_all = perlin_mask(image.shape, self.imgsize // self.downsampling, 0, 6, mask_fg, 1)
            mask_s = torch.from_numpy(mask_all[0]).to(image.dtype)      # (H/stride, W/stride)
            mask_l = torch.from_numpy(mask_all[1]).to(image.dtype)      # (H, W)
            #########n
            if np.random.rand() < 0.30:
                m = mask_l.unsqueeze(0).unsqueeze(0)            # (1,1,H,W)
                eroded = 1.0 - F.max_pool2d(1.0 - m, 3, stride=1, padding=1)
                mask_l = eroded.squeeze(0).squeeze(0).to(image.dtype)
                ###########n
            # Sample beta and mix
            beta = float(np.clip(np.random.normal(loc=self.mean, scale=self.std), .2, .8))
            # broadcasting: (3,H,W) with (H,W) works in PyTorch
            aug_image = image * (1 - mask_l) + (1 - beta) * aug * mask_l + beta * image * mask_l

        if self.split == DatasetSplit.TEST and mask_path is not None:
            mask_gt = PIL.Image.open(mask_path).convert('L')
            mask_gt = self.transform_mask(mask_gt)
        else:
            mask_gt = torch.zeros([1, *image.size()[1:]])

        return {
            "image": image,
            "aug": aug_image,
            "mask_s": mask_s,
            "mask_gt": mask_gt,
            "is_anomaly": int(anomaly != "good"),
            "image_path": image_path,
        }

    def __len__(self):
        return len(self.data_to_iterate)

    def get_image_data(self):
        imgpaths_per_class = {}
        maskpaths_per_class = {}

        classpath = os.path.join(self.source, self.classname, self.split.value)
        maskpath = os.path.join(self.source, self.classname, "ground_truth")
        anomaly_types = os.listdir(classpath)

        imgpaths_per_class[self.classname] = {}
        maskpaths_per_class[self.classname] = {}

        for anomaly in anomaly_types:
            anomaly_path = os.path.join(classpath, anomaly)
            anomaly_files = sorted(os.listdir(anomaly_path))
            imgpaths_per_class[self.classname][anomaly] = [os.path.join(anomaly_path, x) for x in anomaly_files]

            if self.split == DatasetSplit.TEST and anomaly != "good":
                anomaly_mask_path = os.path.join(maskpath, anomaly)
                anomaly_mask_files = sorted(os.listdir(anomaly_mask_path))
                maskpaths_per_class[self.classname][anomaly] = [os.path.join(anomaly_mask_path, x) for x in anomaly_mask_files]
            else:
                maskpaths_per_class[self.classname]["good"] = None

        data_to_iterate = []
        for classname in sorted(imgpaths_per_class.keys()):
            for anomaly in sorted(imgpaths_per_class[classname].keys()):
                for i, image_path in enumerate(imgpaths_per_class[classname][anomaly]):
                    data_tuple = [classname, anomaly, image_path]
                    if self.split == DatasetSplit.TEST and anomaly != "good":
                        data_tuple.append(maskpaths_per_class[classname][anomaly][i])
                    else:
                        data_tuple.append(None)
                    data_to_iterate.append(data_tuple)

        return imgpaths_per_class, data_to_iterate
