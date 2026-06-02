from loss import FocalLoss
from collections import OrderedDict
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
from model import Discriminator, Projection, PatchMaker

import numpy as np
import pandas as pd
import torch.nn.functional as F

import logging
import os
import math
import torch
import tqdm
import common
import metrics
import cv2
import utils
import glob
import shutil
from sklearn.metrics import precision_recall_curve, f1_score
import copy  #########stg


LOGGER = logging.getLogger(__name__)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TBWrapper:
    def __init__(self, log_dir):
        self.g_iter = 0
        self.logger = SummaryWriter(log_dir=log_dir)

    def step(self):
        self.g_iter += 1


class GLASS(torch.nn.Module):
    def __init__(self, device):
        super(GLASS, self).__init__()
        self.device = device

    def load(
            self,
            backbone,
            layers_to_extract_from,
            device,
            input_shape,
            pretrain_embed_dimension,
            target_embed_dimension,
            patchsize=3,
            patchstride=1,
            meta_epochs=640,
            eval_epochs=1,
            dsc_layers=2,
            dsc_hidden=1024,
            dsc_margin=0.5,
            train_backbone=False,
            pre_proj=1,
            mining=1,
            noise=0.015,
            radius=0.75,
            p=0.5,
            lr=0.0001,
            svd=0,
            step=20,
            limit=392,
            **kwargs,
    ):

        self.backbone = backbone.to(device)
        self.layers_to_extract_from = layers_to_extract_from
        self.input_shape = input_shape
        self.device = device

        self.forward_modules = torch.nn.ModuleDict({})
        feature_aggregator = common.NetworkFeatureAggregator(
            self.backbone, self.layers_to_extract_from, self.device, train_backbone
        )
        feature_dimensions = feature_aggregator.feature_dimensions(input_shape)
        self.forward_modules["feature_aggregator"] = feature_aggregator

        preprocessing = common.Preprocessing(feature_dimensions, pretrain_embed_dimension)
        self.forward_modules["preprocessing"] = preprocessing
        self.target_embed_dimension = target_embed_dimension
        preadapt_aggregator = common.Aggregator(target_dim=target_embed_dimension)
        preadapt_aggregator.to(self.device)
        self.forward_modules["preadapt_aggregator"] = preadapt_aggregator

        self.meta_epochs = meta_epochs
        self.lr = lr
        self.train_backbone = train_backbone
        if self.train_backbone:
            self.backbone_opt = torch.optim.AdamW(self.forward_modules["feature_aggregator"].backbone.parameters(), lr)

        self.pre_proj = pre_proj
        if self.pre_proj > 0:
            self.pre_projection = Projection(self.target_embed_dimension, self.target_embed_dimension, pre_proj)
            self.pre_projection.to(self.device)
            self.proj_opt = torch.optim.Adam(self.pre_projection.parameters(), lr, weight_decay=1e-5)

        self.eval_epochs = eval_epochs
        self.dsc_layers = dsc_layers
        self.dsc_hidden = dsc_hidden
        self.discriminator = Discriminator(self.target_embed_dimension, n_layers=dsc_layers, hidden=dsc_hidden)
        self.discriminator.to(self.device)
        self.dsc_opt = torch.optim.AdamW(self.discriminator.parameters(), lr=lr * 2)
        self.dsc_margin = dsc_margin

        self.c = torch.tensor(0)
        self.c_ = torch.tensor(0)
        self.p = p
        self.radius = radius
        self.mining = mining
        self.noise = noise
        self.svd = svd
        self.step = step
        self.limit = limit
        self.distribution = 0
        self.focal_loss = FocalLoss()

        self.patch_maker = PatchMaker(patchsize, stride=patchstride)
        self.anomaly_segmentor = common.RescaleSegmentor(device=self.device, target_size=input_shape[-2:])
        self.model_dir = ""
        self.dataset_name = ""
        self.logger = None

    def set_model_dir(self, model_dir, dataset_name):
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.ckpt_dir = os.path.join(self.model_dir, dataset_name)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.tb_dir = os.path.join(self.ckpt_dir, "tb")
        os.makedirs(self.tb_dir, exist_ok=True)
        self.logger = TBWrapper(self.tb_dir)

    def _embed(self, images, detach=True, provide_patch_shapes=False, evaluation=False):
        """Returns feature embeddings for images."""
        if not evaluation and self.train_backbone:
            self.forward_modules["feature_aggregator"].train()
            features = self.forward_modules["feature_aggregator"](images, eval=evaluation)
        else:
            self.forward_modules["feature_aggregator"].eval()
            with torch.no_grad():
                features = self.forward_modules["feature_aggregator"](images)

        features = [features[layer] for layer in self.layers_to_extract_from]

        for i, feat in enumerate(features):
            if len(feat.shape) == 3:
                B, L, C = feat.shape
                features[i] = feat.reshape(B, int(math.sqrt(L)), int(math.sqrt(L)), C).permute(0, 3, 1, 2)

        features = [self.patch_maker.patchify(x, return_spatial_info=True) for x in features]
        patch_shapes = [x[1] for x in features]
        patch_features = [x[0] for x in features]
        ref_num_patches = patch_shapes[0]

        for i in range(1, len(patch_features)):
            _features = patch_features[i]
            patch_dims = patch_shapes[i]

            _features = _features.reshape(
                _features.shape[0], patch_dims[0], patch_dims[1], *_features.shape[2:]
            )
            _features = _features.permute(0, 3, 4, 5, 1, 2)
            perm_base_shape = _features.shape
            _features = _features.reshape(-1, *_features.shape[-2:])
            _features = F.interpolate(
                _features.unsqueeze(1),
                size=(ref_num_patches[0], ref_num_patches[1]),
                mode="bilinear",
                align_corners=False,
            )
            _features = _features.squeeze(1)
            _features = _features.reshape(
                *perm_base_shape[:-2], ref_num_patches[0], ref_num_patches[1]
            )
            _features = _features.permute(0, 4, 5, 1, 2, 3)
            _features = _features.reshape(len(_features), -1, *_features.shape[-3:])
            patch_features[i] = _features

        patch_features = [x.reshape(-1, *x.shape[-3:]) for x in patch_features]
        patch_features = self.forward_modules["preprocessing"](patch_features)
        patch_features = self.forward_modules["preadapt_aggregator"](patch_features)

        return patch_features, patch_shapes

    def trainer(self, training_data, val_data, name,results_path):
        # print("hi")
        state_dict = {}
        ckpt_path = glob.glob(self.ckpt_dir + '/ckpt_best*')
        ckpt_path_save = os.path.join(self.ckpt_dir, "ckpt.pth")
        if len(ckpt_path) != 0:
            print(ckpt_path[0])
            # print("HI")
            LOGGER.info("Start testing, ckpt file found!")
            return 0., 0., 0., 0., 0., -1.
        def update_state_dict():
            state_dict["discriminator"] = OrderedDict({
                k: v.detach().cpu()
                for k, v in self.discriminator.state_dict().items()})
            if self.pre_proj > 0:
                state_dict["pre_projection"] = OrderedDict({
                    k: v.detach().cpu()
                    for k, v in self.pre_projection.state_dict().items()})
                #########stg
        # def update_state_dict():
        #     # student
        #     state_dict["discriminator"] = OrderedDict({k: v.detach().cpu() for k, v in self.discriminator.state_dict().items()})
        #     if self.pre_proj > 0:
        #         state_dict["pre_projection"] = OrderedDict({k: v.detach().cpu() for k, v in self.pre_projection.state_dict().items()})
        #     state_dict["radius_head"] = OrderedDict({k: v.detach().cpu() for k, v in self.radius_head.state_dict().items()})

        #     # teacher
        #     state_dict["teacher_discriminator"] = OrderedDict({k: v.detach().cpu() for k, v in self.teacher_discriminator.state_dict().items()})
        #     state_dict["teacher_radius_head"] = OrderedDict({k: v.detach().cpu() for k, v in self.teacher_radius_head.state_dict().items()})
         #######stg

        self.distribution = training_data.dataset.distribution
        xlsx_path = './datasets/excel/' + name.split('_')[0] + '_distribution.xlsx'
        try:
            if self.distribution == 1:  # rejudge by image-level spectrogram analysis
                self.distribution = 1
                self.svd = 1
            elif self.distribution == 2:  # manifold
                self.distribution = 0
                self.svd = 0
            elif self.distribution == 3:  # hypersphere
                self.distribution = 0
                self.svd = 1
            elif self.distribution == 4:  # opposite choose by file
                self.distribution = 0
                df = pd.read_excel(xlsx_path)
                self.svd = 1 - df.loc[df['Class'] == name, 'Distribution'].values[0]
            else:  # choose by file
                self.distribution = 0
                df = pd.read_excel(xlsx_path)
                self.svd = df.loc[df['Class'] == name, 'Distribution'].values[0]
        except:
            self.distribution = 1
            self.svd = 1

        # judge by image-level spectrogram analysis
        # print("HI")
        if self.distribution == 1:
            self.forward_modules.eval()
            with torch.no_grad():
                for i, data in enumerate(training_data):
                    img = data["image"]
                    img = img.to(torch.float).to(self.device)
                    batch_mean = torch.mean(img, dim=0)
                    if i == 0:
                        self.c = batch_mean
                    else:
                        self.c += batch_mean
                self.c /= len(training_data)

            avg_img = utils.torch_format_2_numpy_img(self.c.detach().cpu().numpy())
            self.svd = utils.distribution_judge(avg_img, name)
            os.makedirs(f'./{results_path}/judge/avg/{self.svd}', exist_ok=True)
            cv2.imwrite(f'./{results_path}/judge/avg/{self.svd}/{name}.png', avg_img)
            # return self.svd
        # print("HI")
        pbar = tqdm.tqdm(range(self.meta_epochs), unit='epoch')
        print(range(self.meta_epochs))
        pbar_str1 = ""
        best_record = None
        for i_epoch in pbar:
            # print("HI")
            self.forward_modules.eval()
            with torch.no_grad():  # compute center
                for i, data in enumerate(training_data):
                    img = data["image"]
                    img = img.to(torch.float).to(self.device)
                    if self.pre_proj > 0:
                        outputs = self.pre_projection(self._embed(img, evaluation=False)[0])
                        outputs = outputs[0] if len(outputs) == 2 else outputs
                    else:
                        outputs = self._embed(img, evaluation=False)[0]
                    outputs = outputs[0] if len(outputs) == 2 else outputs
                    outputs = outputs.reshape(img.shape[0], -1, outputs.shape[-1])

                    batch_mean = torch.mean(outputs, dim=0)
                    if i == 0:
                        self.c = batch_mean
                    else:
                        self.c += batch_mean
                self.c /= len(training_data)

            pbar_str, pt, pf = self._train_discriminator(training_data, i_epoch, pbar, pbar_str1)
            update_state_dict()

            if (i_epoch + 1) % self.eval_epochs == 0:
                images, scores, segmentations, labels_gt, masks_gt = self.predict(val_data)
                image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro,image_f1,threshold = self._evaluate(images, scores, segmentations,
                                                                                         labels_gt, masks_gt, name, results_path=results_path,path='training')

                self.logger.logger.add_scalar("i-auroc", image_auroc, i_epoch)
                self.logger.logger.add_scalar("i-ap", image_ap, i_epoch)
                self.logger.logger.add_scalar("p-auroc", pixel_auroc, i_epoch)
                self.logger.logger.add_scalar("p-ap", pixel_ap, i_epoch)
                self.logger.logger.add_scalar("p-pro", pixel_pro, i_epoch)

                eval_path = f'./{results_path}/eval/' + name + '/'
                train_path = f'./{results_path}/training/' + name + '/'
                if best_record is None:
                    best_record = [image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, i_epoch]
                    ckpt_path_best = os.path.join(self.ckpt_dir, "ckpt_best_{}.pth".format(i_epoch))
                    torch.save(state_dict, ckpt_path_best)
                    shutil.rmtree(eval_path, ignore_errors=True)
                    shutil.copytree(train_path, eval_path)

                elif image_auroc + pixel_auroc > best_record[0] + best_record[2]:
                    best_record = [image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, i_epoch]
                    os.remove(ckpt_path_best)
                    ckpt_path_best = os.path.join(self.ckpt_dir, "ckpt_best_{}.pth".format(i_epoch))
                    torch.save(state_dict, ckpt_path_best)
                    shutil.rmtree(eval_path, ignore_errors=True)
                    shutil.copytree(train_path, eval_path)

                pbar_str1 = f" IAUC:{round(image_auroc * 100, 2)}({round(best_record[0] * 100, 2)})" \
                            f" IAP:{round(image_ap * 100, 2)}({round(best_record[1] * 100, 2)})" \
                            f" PAUC:{round(pixel_auroc * 100, 2)}({round(best_record[2] * 100, 2)})" \
                            f" PAP:{round(pixel_ap * 100, 2)}({round(best_record[3] * 100, 2)})" \
                            f" PRO:{round(pixel_pro * 100, 2)}({round(best_record[4] * 100, 2)})" \
                            f" E:{i_epoch}({best_record[-1]})"
                pbar_str += pbar_str1
                pbar.set_description_str(pbar_str)

            torch.save(state_dict, ckpt_path_save)
        return best_record

    def _train_discriminator(self, input_data, cur_epoch, pbar, pbar_str1):
        self.forward_modules.eval()
        if self.pre_proj > 0:
            self.pre_projection.train()
        self.discriminator.train()

        all_loss, all_p_true, all_p_fake, all_r_t, all_r_g, all_r_f = [], [], [], [], [], []
        sample_num = 0
        for i_iter, data_item in enumerate(input_data):
            self.dsc_opt.zero_grad()
            if self.pre_proj > 0:
                self.proj_opt.zero_grad()

            aug = data_item["aug"]
            aug = aug.to(torch.float).to(self.device)
            img = data_item["image"]
            img = img.to(torch.float).to(self.device)
            if self.pre_proj > 0:
                fake_feats = self.pre_projection(self._embed(aug, evaluation=False)[0])
                fake_feats = fake_feats[0] if len(fake_feats) == 2 else fake_feats
                true_feats = self.pre_projection(self._embed(img, evaluation=False)[0])
                true_feats = true_feats[0] if len(true_feats) == 2 else true_feats
            else:
                fake_feats = self._embed(aug, evaluation=False)[0]
                fake_feats.requires_grad = True
                true_feats = self._embed(img, evaluation=False)[0]
                true_feats.requires_grad = True

            mask_s_gt = data_item["mask_s"].reshape(-1, 1).to(self.device)
            noise = torch.normal(0, self.noise, true_feats.shape).to(self.device)
            gaus_feats = true_feats + noise

            center = self.c.repeat(img.shape[0], 1, 1)
            center = center.reshape(-1, center.shape[-1])
            true_points = torch.concat([fake_feats[mask_s_gt[:, 0] == 0], true_feats], dim=0)
            c_t_points = torch.concat([center[mask_s_gt[:, 0] == 0], center], dim=0)
            dist_t = torch.norm(true_points - c_t_points, dim=1)
            r_t = torch.tensor([torch.quantile(dist_t, q=self.radius)]).to(self.device)

            for step in range(self.step + 1):
                scores = self.discriminator(torch.cat([true_feats, gaus_feats]))
                true_scores = scores[:len(true_feats)]
                gaus_scores = scores[len(true_feats):]
                true_loss = torch.nn.BCELoss()(true_scores, torch.zeros_like(true_scores))
                gaus_loss = torch.nn.BCELoss()(gaus_scores, torch.ones_like(gaus_scores))
                bce_loss = true_loss + gaus_loss

                if step == self.step:
                    break
                elif self.mining == 0:
                    dist_g = torch.norm(gaus_feats - center, dim=1)
                    r_g = torch.tensor([torch.quantile(dist_g, q=self.radius)]).to(self.device)
                    break

                grad = torch.autograd.grad(gaus_loss, [gaus_feats])[0]
                grad_norm = torch.norm(grad, dim=1)
                grad_norm = grad_norm.view(-1, 1)
                grad_normalized = grad / (grad_norm + 1e-10)

                with torch.no_grad():
                    gaus_feats.add_(0.001 * grad_normalized)

                if (step + 1) % 5 == 0:
                    dist_g = torch.norm(gaus_feats - center, dim=1)
                    r_g = torch.tensor([torch.quantile(dist_g, q=self.radius)]).to(self.device)
                    proj_feats = center if self.svd == 1 else true_feats
                    r = r_t if self.svd == 1 else 0.5

                    h = gaus_feats - proj_feats
                    h_norm = dist_g if self.svd == 1 else torch.norm(h, dim=1)
                    alpha = torch.clamp(h_norm, r, 2 * r)
                    proj = (alpha / (h_norm + 1e-10)).view(-1, 1)
                    h = proj * h
                    gaus_feats = proj_feats + h

            fake_points = fake_feats[mask_s_gt[:, 0] == 1]
            true_points = true_feats[mask_s_gt[:, 0] == 1]
            c_f_points = center[mask_s_gt[:, 0] == 1]
            dist_f = torch.norm(fake_points - c_f_points, dim=1)
            r_f = torch.tensor([torch.quantile(dist_f, q=self.radius)]).to(self.device)
            proj_feats = c_f_points if self.svd == 1 else true_points
            r = r_t if self.svd == 1 else 1

            if self.svd == 1:
                h = fake_points - proj_feats
                h_norm = dist_f if self.svd == 1 else torch.norm(h, dim=1)
                alpha = torch.clamp(h_norm, 2 * r, 4 * r)
                proj = (alpha / (h_norm + 1e-10)).view(-1, 1)
                h = proj * h
                fake_points = proj_feats + h
                fake_feats[mask_s_gt[:, 0] == 1] = fake_points

            fake_scores = self.discriminator(fake_feats)
            if self.p > 0:
                fake_dist = (fake_scores - mask_s_gt) ** 2
                d_hard = torch.quantile(fake_dist, q=self.p)
                fake_scores_ = fake_scores[fake_dist >= d_hard].unsqueeze(1)
                mask_ = mask_s_gt[fake_dist >= d_hard].unsqueeze(1)
            else:
                fake_scores_ = fake_scores
                mask_ = mask_s_gt
            output = torch.cat([1 - fake_scores_, fake_scores_], dim=1)
            focal_loss = self.focal_loss(output, mask_)

            loss = bce_loss + focal_loss
            loss.backward()
            if self.pre_proj > 0:
                self.proj_opt.step()
            if self.train_backbone:
                self.backbone_opt.step()
            self.dsc_opt.step()

            pix_true = torch.concat([fake_scores.detach() * (1 - mask_s_gt), true_scores.detach()])
            pix_fake = torch.concat([fake_scores.detach() * mask_s_gt, gaus_scores.detach()])
            p_true = ((pix_true < self.dsc_margin).sum() - (pix_true == 0).sum()) / ((mask_s_gt == 0).sum() + true_scores.shape[0])
            p_fake = (pix_fake >= self.dsc_margin).sum() / ((mask_s_gt == 1).sum() + gaus_scores.shape[0])

            self.logger.logger.add_scalar(f"p_true", p_true, self.logger.g_iter)
            self.logger.logger.add_scalar(f"p_fake", p_fake, self.logger.g_iter)
            self.logger.logger.add_scalar(f"r_t", r_t, self.logger.g_iter)
            self.logger.logger.add_scalar(f"r_g", r_g, self.logger.g_iter)
            self.logger.logger.add_scalar(f"r_f", r_f, self.logger.g_iter)
            self.logger.logger.add_scalar("loss", loss, self.logger.g_iter)
            self.logger.step()

            all_loss.append(loss.detach().cpu().item())
            all_p_true.append(p_true.cpu().item())
            all_p_fake.append(p_fake.cpu().item())
            all_r_t.append(r_t.cpu().item())
            all_r_g.append(r_g.cpu().item())
            all_r_f.append(r_f.cpu().item())

            all_loss_ = np.mean(all_loss)
            all_p_true_ = np.mean(all_p_true)
            all_p_fake_ = np.mean(all_p_fake)
            all_r_t_ = np.mean(all_r_t)
            all_r_g_ = np.mean(all_r_g)
            all_r_f_ = np.mean(all_r_f)
            sample_num = sample_num + img.shape[0]

            pbar_str = f"epoch:{cur_epoch} loss:{all_loss_:.2e}"
            pbar_str += f" pt:{all_p_true_ * 100:.2f}"
            pbar_str += f" pf:{all_p_fake_ * 100:.2f}"
            pbar_str += f" rt:{all_r_t_:.2f}"
            pbar_str += f" rg:{all_r_g_:.2f}"
            pbar_str += f" rf:{all_r_f_:.2f}"
            pbar_str += f" svd:{self.svd}"
            pbar_str += f" sample:{sample_num}"
            pbar_str2 = pbar_str
            pbar_str += pbar_str1
            pbar.set_description_str(pbar_str)

            if sample_num > self.limit:
                break

        return pbar_str2, all_p_true_, all_p_fake_

    def tester(self, test_data, name,results_path):
        ckpt_path = glob.glob(self.ckpt_dir + '/ckpt_best*')
        if len(ckpt_path) != 0:
            state_dict = torch.load(ckpt_path[0], map_location=self.device)
            if 'discriminator' in state_dict:
                self.discriminator.load_state_dict(state_dict['discriminator'])
                if "pre_projection" in state_dict:
                    self.pre_projection.load_state_dict(state_dict["pre_projection"])
            else:
                self.load_state_dict(state_dict, strict=False)

            images, scores, segmentations, labels_gt, masks_gt = self.predict(test_data)
            image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro ,image_f1,threshold= self._evaluate(images, scores, segmentations,
                                                                                     labels_gt, masks_gt, name, results_path=results_path,path='eval')
            epoch = int(ckpt_path[0].split('_')[-1].split('.')[0])
        else:
            image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, image_f1,threshold= 0., 0., 0., 0., 0., 0.,-1.
            LOGGER.info("No ckpt file found!")

        return image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, image_f1,threshold


    def _evaluate(self, images, scores, segmentations, labels_gt, masks_gt, name,results_path,path='training',):
        scores = np.squeeze(np.array(scores))
        image_scores = metrics.compute_imagewise_retrieval_metrics(scores, labels_gt, path)
        image_auroc = image_scores["auroc"]
        image_ap = image_scores["ap"]

        # --- F1 Score & Optimal Threshold ---
        precision, recall, thresholds = precision_recall_curve(labels_gt, scores)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        max_f1_idx = np.argmax(f1)
        max_f1 = f1[max_f1_idx]
        optimal_threshold = thresholds[max_f1_idx] if max_f1_idx < len(thresholds) else 0.5

        if len(masks_gt) > 0:
            segmentations = np.array(segmentations)
            pixel_scores = metrics.compute_pixelwise_retrieval_metrics(segmentations, masks_gt, path)
            pixel_auroc = pixel_scores["auroc"]
            pixel_ap = pixel_scores["ap"]
            if path == 'eval':
                try:
                    pixel_pro = metrics.compute_pro(np.squeeze(np.array(masks_gt)), segmentations)
                except:
                    pixel_pro = 0.
            else:
                pixel_pro = 0.
        else:
            pixel_auroc = -1.
            pixel_ap = -1.
            pixel_pro = -1.

            # Still return image-level metrics + F1
            return image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, max_f1, optimal_threshold

        # Visualization
        defects = np.array(images)
        targets = np.array(masks_gt)
        for i in range(len(defects)):
            defect = utils.torch_format_2_numpy_img(defects[i])
            target = utils.torch_format_2_numpy_img(targets[i])
            mask = cv2.cvtColor(cv2.resize(segmentations[i], (defect.shape[1], defect.shape[0])), cv2.COLOR_GRAY2BGR)
            mask = (mask * 255).astype('uint8')
            mask = cv2.applyColorMap(mask, cv2.COLORMAP_JET)

            img_up = np.hstack([defect, target, mask])
            img_up = cv2.resize(img_up, (256 * 3, 256))
            full_path = f'./{results_path}/{path}/{name}/'
            utils.del_remake_dir(full_path, del_flag=False)
            cv2.imwrite(full_path + str(i + 1).zfill(3) + '.png', img_up)
        return image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, max_f1, optimal_threshold


    def predict(self, test_dataloader):
        """This function provides anomaly scores/maps for full dataloaders."""
        self.forward_modules.eval()

        img_paths = []
        images = []
        scores = []
        masks = []
        labels_gt = []
        masks_gt = []

        with tqdm.tqdm(test_dataloader, desc="Inferring...", leave=False, unit='batch') as data_iterator:
            for data in data_iterator:
                if isinstance(data, dict):
                    labels_gt.extend(data["is_anomaly"].numpy().tolist())
                    if data.get("mask_gt", None) is not None:
                        masks_gt.extend(data["mask_gt"].numpy().tolist())
                    image = data["image"]
                    images.extend(image.numpy().tolist())
                    img_paths.extend(data["image_path"])
                _scores, _masks = self._predict(image)
                for score, mask in zip(_scores, _masks):
                    scores.append(score)
                    masks.append(mask)

        return images, scores, masks, labels_gt, masks_gt

    def _predict(self, img):
        """Infer score and mask for a batch of images."""
        img = img.to(torch.float).to(self.device)
        self.forward_modules.eval()

        if self.pre_proj > 0:
            self.pre_projection.eval()
        self.discriminator.eval()

        with torch.no_grad():

            patch_features, patch_shapes = self._embed(img, provide_patch_shapes=True, evaluation=True)
            if self.pre_proj > 0:
                patch_features = self.pre_projection(patch_features)
                patch_features = patch_features[0] if len(patch_features) == 2 else patch_features

            patch_scores = image_scores = self.discriminator(patch_features)
            patch_scores = self.patch_maker.unpatch_scores(patch_scores, batchsize=img.shape[0])
            scales = patch_shapes[0]
            patch_scores = patch_scores.reshape(img.shape[0], scales[0], scales[1])
            masks = self.anomaly_segmentor.convert_to_segmentation(patch_scores)

            image_scores = self.patch_maker.unpatch_scores(image_scores, batchsize=img.shape[0])
            image_scores = self.patch_maker.score(image_scores)
            if isinstance(image_scores, torch.Tensor):
                image_scores = image_scores.cpu().numpy()

        return list(image_scores), list(masks)
##########glint
class GLINT(GLASS):
    """
    GLINT = Gradient-Linked Implicit Normality Training (synthesis-free).
    Reuses embedding, pre-projection and discriminator from GLASS, but
    replaces the training loop with a one-step virtual-anomaly routine.
    """

    def load(self, *args, **kwargs):
        super().load(*args, **kwargs)
        from model import AdaptiveRadiusHead  # uses the class you added in model.py
        self.alpha = kwargs.get("alpha", 0.5)           # step size for the nudge    ###########glint3  was---, 0.5 tb-, 0.15
        self.margin = kwargs.get("margin", 1.0)         # push just beyond boundary
        self.compact_lambda = kwargs.get("compact_lambda", 1.0)
        self.r0 = kwargs.get("r0", 0.8)                 # target mean radius
        self.beta_tv = kwargs.get("beta_tv", 0.01)      # smoothness on radius map
        self.beta_mean = kwargs.get("beta_mean", 0.1)   # mean constraint on radius
        self.gamma = kwargs.get("gamma", 0.1)           # weight for ARF regularizer

        # tiny head to predict per-patch radius
        self.radius_head = AdaptiveRadiusHead(self.target_embed_dimension, hidden=256).to(self.device)
        self.rhead_opt = torch.optim.AdamW(self.radius_head.parameters(), lr=self.lr)
        ##########stg
        # ---------- student–teacher hyper-parameters ----------
        self.ema_decay = kwargs.get("ema_decay", 0.99)
        self.consistency_weight = kwargs.get("consistency_weight", 1.0)

        # ---------- teacher copies (EMA of student) ----------
        # teacher discriminator
        self.teacher_discriminator = copy.deepcopy(self.discriminator).to(self.device)
        for p in self.teacher_discriminator.parameters():
            p.requires_grad = False

        # teacher radius head
        self.teacher_radius_head = copy.deepcopy(self.radius_head).to(self.device)
        for p in self.teacher_radius_head.parameters():
            p.requires_grad = False
          #########stg

    # ---------- helpers ----------
    def _tv2d(self, r_map):
        # r_map: (B, H, W)
        dh = (r_map[:, 1:, :] - r_map[:, :-1, :]).abs().mean()
        dw = (r_map[:, :, 1:] - r_map[:, :, :-1]).abs().mean()
        return dh + dw

    # ---------- training ----------
    def _train_glint(self, input_data, cur_epoch, pbar, pbar_str1):
        self.forward_modules.eval()
        if self.pre_proj > 0: self.pre_projection.train()
        self.discriminator.train()
        self.radius_head.train()

        all_loss, all_pt, all_pf = [], [], []
        sample_num = 0

        bce = torch.nn.BCELoss()

        for i_iter, batch in enumerate(input_data):
            self.dsc_opt.zero_grad()
            self.rhead_opt.zero_grad()
            if self.pre_proj > 0: self.proj_opt.zero_grad()

            img = batch["image"].to(torch.float).to(self.device)

            # (1) embed patches
            patch_features, patch_shapes = self._embed(img, evaluation=False)
            feats = patch_features
            if self.pre_proj > 0:
                feats = self.pre_projection(feats)
                feats = feats[0] if isinstance(feats, (list, tuple)) else feats

            u = feats                    # [B*Patches, C]
            u.requires_grad_(True)

            # (2) per-image patch center like GLASS (mean across images)  :contentReference[oaicite:2]{index=2}
            center = self.c.repeat(img.shape[0], 1, 1).reshape(-1, u.shape[-1])

            # (3) scores for normals
            s_u = self.discriminator(u)

            # (4) gradient to 'make anomaly' (one step)
            loss_push = bce(s_u, torch.ones_like(s_u))         # pretend anomalous to get ascent dir
            g = torch.autograd.grad(loss_push, [u], retain_graph=True)[0]
            g = g / (g.norm(dim=1, keepdim=True) + 1e-8)
            u_tilde = u + self.alpha * g                       # one nudge

            # (5) adaptive radius per patch + projection just beyond it
            r_hat = self.radius_head(u)                        # (B*P,)
            h = u_tilde - center
            h_norm = h.norm(dim=1, keepdim=True) + 1e-8
            d_u = (u - center).norm(dim=1, keepdim=True)       # distance for compactness
            target = torch.maximum(r_hat.view(-1,1) + self.margin, d_u + 1e-3)
            scale = target / h_norm
            u_tilde = center + h * scale.detach()              # detach scale to stabilize

            # (6) detector losses: normal=0, virtual anomaly=1
            s_t = self.discriminator(u_tilde.detach())
            ########stg
            # det_loss = bce(s_u, torch.zeros_like(s_u)) + bce(s_t, torch.ones_like(s_t))

            # # (7) compactness + boundary-contrastive
            # compact = torch.relu(d_u.squeeze(1) - self.compact_lambda * r_hat).mean()

            # d_t = (u_tilde - center).norm(dim=1)               # after projection
            # bcl = torch.relu(self.margin * r_hat + d_u.squeeze(1) - d_t).mean()

            # # (8) ARF regularizer: mean-to-r0 + TV smoothness over (H,W)
            # H, W = patch_shapes[0]
            # r_map = r_hat.view(img.shape[0], H, W)
            # arf_reg = self.beta_mean * (r_hat.mean() - self.r0).abs() + self.beta_tv * self._tv2d(r_map)

            # loss = det_loss + compact + bcl + self.gamma * arf_reg
            # loss.backward()
            # if self.pre_proj > 0: self.proj_opt.step()
            # if self.train_backbone: self.backbone_opt.step()
            # self.dsc_opt.step()
            # self.rhead_opt.step()
                        # (6) discriminator loss (student)
            det_loss = bce(s_u, torch.zeros_like(s_u)) + bce(s_t, torch.ones_like(s_t))

            # (7) compactness + boundary-contrastive (student)
            compact = torch.relu(d_u.squeeze(1) - self.compact_lambda * r_hat).mean()

            d_t = (u_tilde - center).norm(dim=1)               # projected distance
            bcl = torch.relu(self.margin * r_hat + d_u.squeeze(1) - d_t).mean()

            # (8) ARF regularizer (student radius head)
            H, W = patch_shapes[0]
            r_map = r_hat.view(img.shape[0], H, W)
            arf_reg = self.beta_mean * (r_hat.mean() - self.r0).abs() + self.beta_tv * self._tv2d(r_map)

            # ---------- teacher forward (no gradients) ----------
            with torch.no_grad():
                s_u_teacher = self.teacher_discriminator(u)
                s_t_teacher = self.teacher_discriminator(u_tilde.detach())
                r_hat_teacher = self.teacher_radius_head(u)

            # ---------- student–teacher consistency ----------
            cons_scores = (s_u - s_u_teacher).pow(2).mean() + (s_t - s_t_teacher).pow(2).mean()
            cons_radius = (r_hat - r_hat_teacher).pow(2).mean()
            consistency_loss = cons_scores + cons_radius

            # ---------- total loss ----------
            loss = det_loss + compact + bcl + self.gamma * arf_reg \
                   + self.consistency_weight * consistency_loss

            loss.backward()
            if self.pre_proj > 0:
                self.proj_opt.step()
            if self.train_backbone:
                self.backbone_opt.step()
            self.dsc_opt.step()
            self.rhead_opt.step()

            # ---------- EMA update teacher AFTER student step ----------
            self._ema_update_teacher()
            ##########stg

            # logging like GLASS
            all_loss.append(loss.detach().cpu().item())
            with torch.no_grad():
                # approximate positives/negatives for the bar text
                pt = (s_u < self.dsc_margin).float().mean().cpu().item()
                pf = (s_t >= self.dsc_margin).float().mean().cpu().item()
            all_pt.append(pt); all_pf.append(pf)
            sample_num += img.shape[0]

            pbar_str = f"epoch:{cur_epoch} loss:{sum(all_loss)/len(all_loss):.2e} pt:{100*sum(all_pt)/len(all_pt):.2f} pf:{100*sum(all_pf)/len(all_pf):.2f}"
            pbar.set_description_str(pbar_str + pbar_str1)

            if sample_num > self.limit:
                break

        return pbar_str, pt, pf

    # ---------- override trainer to call our loop ----------
    def trainer(self, training_data, val_data, name, results_path):
        # keep ckpt logic the same as GLASS  :contentReference[oaicite:3]{index=3}
        state_dict = {}
        ckpt_path = glob.glob(self.ckpt_dir + '/ckpt_best*')
        ckpt_path_save = os.path.join(self.ckpt_dir, "ckpt.pth")
        if len(ckpt_path) != 0:
            LOGGER.info("Start testing, ckpt file found!")
            return 0., 0., 0., 0., 0., -1.
        #####stg
        # def update_state_dict():
        #     state_dict["discriminator"] = OrderedDict({k: v.detach().cpu() for k, v in self.discriminator.state_dict().items()})
        #     if self.pre_proj > 0:
        #         state_dict["pre_projection"] = OrderedDict({k: v.detach().cpu() for k, v in self.pre_projection.state_dict().items()})
        #     state_dict["radius_head"] = OrderedDict({k: v.detach().cpu() for k, v in self.radius_head.state_dict().items()})
        def update_state_dict():
        # student
            state_dict["discriminator"] = OrderedDict({
                k: v.detach().cpu()
                for k, v in self.discriminator.state_dict().items()
            })
            if self.pre_proj > 0:
                state_dict["pre_projection"] = OrderedDict({
                    k: v.detach().cpu()
                    for k, v in self.pre_projection.state_dict().items()
                })
            state_dict["radius_head"] = OrderedDict({
                k: v.detach().cpu()
                for k, v in self.radius_head.state_dict().items()
            })

            # teacher
            state_dict["teacher_discriminator"] = OrderedDict({
                k: v.detach().cpu()
                for k, v in self.teacher_discriminator.state_dict().items()
            })
            state_dict["teacher_radius_head"] = OrderedDict({
                k: v.detach().cpu()
                for k, v in self.teacher_radius_head.state_dict().items()
            })
        ###########stg

        # compute per-patch center c exactly like GLASS each epoch  :contentReference[oaicite:4]{index=4}
        pbar = tqdm.tqdm(range(self.meta_epochs), unit='epoch')
        best_record, pbar_str1 = None, ""
        for i_epoch in pbar:
            self.forward_modules.eval()
            with torch.no_grad():
                for j, data in enumerate(training_data):
                    img = data["image"].to(torch.float).to(self.device)
                    outputs = self._embed(img, evaluation=False)[0]
                    if self.pre_proj > 0:
                        outputs = self.pre_projection(outputs)
                        outputs = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
                    outputs = outputs.reshape(img.shape[0], -1, outputs.shape[-1])
                    batch_mean = torch.mean(outputs, dim=0)
                    self.c = batch_mean if j == 0 else self.c + batch_mean
                self.c /= len(training_data)

            pbar_str, pt, pf = self._train_glint(training_data, i_epoch, pbar, pbar_str1)
            update_state_dict()

            if (i_epoch + 1) % self.eval_epochs == 0:
                images, scores, segmentations, labels_gt, masks_gt = self.predict(val_data)
                image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, image_f1, threshold = \
                    self._evaluate(images, scores, segmentations, labels_gt, masks_gt, name, results_path=results_path, path='training')

                # tensorboard + best-ckpt identical to GLASS  :contentReference[oaicite:5]{index=5}
                self.logger.logger.add_scalar("i-auroc", image_auroc, i_epoch)
                self.logger.logger.add_scalar("i-ap", image_ap, i_epoch)
                self.logger.logger.add_scalar("p-auroc", pixel_auroc, i_epoch)
                self.logger.logger.add_scalar("p-ap", pixel_ap, i_epoch)
                self.logger.logger.add_scalar("p-pro", pixel_pro, i_epoch)

                eval_path = f'./{results_path}/eval/' + name + '/'
                train_path = f'./{results_path}/training/' + name + '/'
                if best_record is None or (image_auroc + pixel_auroc) > (best_record[0] + best_record[2]):
                    if best_record is not None:
                        os.remove(ckpt_path_best)
                        shutil.rmtree(eval_path, ignore_errors=True)
                    best_record = [image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, i_epoch]
                    ckpt_path_best = os.path.join(self.ckpt_dir, f"ckpt_best_{i_epoch}.pth")
                    torch.save(state_dict, ckpt_path_best)
                    shutil.copytree(train_path, eval_path)

                pbar_str1 = (f" IAUC:{round(image_auroc*100,2)}({round(best_record[0]*100,2)})"
                             f" IAP:{round(image_ap*100,2)}({round(best_record[1]*100,2)})"
                             f" PAUC:{round(pixel_auroc*100,2)}({round(best_record[2]*100,2)})"
                             f" PAP:{round(pixel_ap*100,2)}({round(best_record[3]*100,2)})"
                             f" PRO:{round(pixel_pro*100,2)}({round(best_record[4]*100,2)})"
                             f" E:{i_epoch}({best_record[-1]})")
                pbar.set_description_str(pbar_str + pbar_str1)

            torch.save(state_dict, ckpt_path_save)
        return best_record
    ######sdg
    def _ema_update_teacher(self):
        """EMA update: teacher = decay * teacher + (1 - decay) * student."""
        def _ema_update(student, teacher):
            for param_t, param_s in zip(teacher.parameters(), student.parameters()):
                param_t.data.mul_(self.ema_decay).add_(param_s.data, alpha=1.0 - self.ema_decay)
            for buf_t, buf_s in zip(teacher.buffers(), student.buffers()):
                buf_t.data.copy_(buf_s.data)

        _ema_update(self.discriminator, self.teacher_discriminator)
        _ema_update(self.radius_head, self.teacher_radius_head)
    def _predict(self, img):
        """Infer using the TEACHER network (more stable)."""
        img = img.to(torch.float).to(self.device)
        self.forward_modules.eval()

        if self.pre_proj > 0:
            self.pre_projection.eval()
        self.teacher_discriminator.eval()

        with torch.no_grad():
            patch_features, patch_shapes = self._embed(img, provide_patch_shapes=True, evaluation=True)

            if self.pre_proj > 0:
                patch_features = self.pre_projection(patch_features)
                if isinstance(patch_features, (list, tuple)):
                    patch_features = patch_features[0]

            # teacher anomaly scores
            patch_scores = image_scores = self.teacher_discriminator(patch_features)

            patch_scores = self.patch_maker.unpatch_scores(patch_scores, batchsize=img.shape[0])
            scales = patch_shapes[0]
            patch_scores = patch_scores.reshape(img.shape[0], scales[0], scales[1])
            masks = self.anomaly_segmentor.convert_to_segmentation(patch_scores)

            image_scores = self.patch_maker.unpatch_scores(image_scores, batchsize=img.shape[0])
            image_scores = self.patch_maker.score(image_scores)
            if isinstance(image_scores, torch.Tensor):
                image_scores = image_scores.cpu().numpy()

        return list(image_scores), list(masks)
    def tester(self, test_data, name, results_path):
        ckpt_path = glob.glob(self.ckpt_dir + '/ckpt_best*')
        if len(ckpt_path) != 0:
            state_dict = torch.load(ckpt_path[0], map_location=self.device)

            if 'discriminator' in state_dict:
                # student
                self.discriminator.load_state_dict(state_dict['discriminator'])
                if "pre_projection" in state_dict and self.pre_proj > 0:
                    self.pre_projection.load_state_dict(state_dict["pre_projection"])
                if "radius_head" in state_dict:
                    self.radius_head.load_state_dict(state_dict["radius_head"])

                # teacher (fallback to student if teacher missing)
                if "teacher_discriminator" in state_dict:
                    self.teacher_discriminator.load_state_dict(state_dict["teacher_discriminator"])
                else:
                    self.teacher_discriminator.load_state_dict(state_dict["discriminator"])

                if "teacher_radius_head" in state_dict and hasattr(self, "teacher_radius_head"):
                    self.teacher_radius_head.load_state_dict(state_dict["teacher_radius_head"])
                elif hasattr(self, "teacher_radius_head") and "radius_head" in state_dict:
                    self.teacher_radius_head.load_state_dict(state_dict["radius_head"])
            else:
                # very old ckpt format, fallback
                self.load_state_dict(state_dict, strict=False)

            images, scores, segmentations, labels_gt, masks_gt = self.predict(test_data)
            image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, image_f1, threshold = \
                self._evaluate(images, scores, segmentations,
                               labels_gt, masks_gt, name, results_path=results_path, path='eval')
            epoch = int(ckpt_path[0].split('_')[-1].split('.')[0])
        else:
            image_auroc = image_ap = pixel_auroc = pixel_ap = pixel_pro = image_f1 = 0.
            threshold = -1.
            LOGGER.info("No ckpt file found!")
            epoch = -1

        return image_auroc, image_ap, pixel_auroc, pixel_ap, pixel_pro, image_f1, threshold
    ###########stg
   
########glint