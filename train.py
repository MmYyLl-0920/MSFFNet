import datetime
import os
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from torch.utils.data import DataLoader
from functools import partial
from models.MSFFNet_new import create_msffnet_model
from nets.deeplabv3_training import (get_lr_scheduler, set_optimizer_lr, weights_init)
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import DeeplabDataset, deeplab_dataset_collate
from utils.utils import (download_weights, seed_everything, show_config, worker_init_fn)
from utils.utils_fit import fit_one_epoch

from models.visualize_fft import visualize_feature_fft, extract_frequency_distribution


class MSFFNetTrainer:
    def __init__(self, config):
        self.config = config
        self.device = None
        self.local_rank = 0
        self.rank = 0
        self.model = None
        self.model_train = None
        self.optimizer = None
        self.scaler = None
        self.loss_history = None
        self.eval_callback = None

    def setup_environment(self):
        seed_everything(self.config['seed'])

        if self.config['distributed']:
            dist.init_process_group(backend="nccl")
            self.local_rank = int(os.environ["LOCAL_RANK"])
            self.rank = int(os.environ["RANK"])
            self.device = torch.device("cuda", self.local_rank)
            if self.local_rank == 0:
                print(f"[{os.getpid()}] (rank = {self.rank}, local_rank = {self.local_rank}) training...")
                print("GPU Device Count:", torch.cuda.device_count())
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.local_rank = 0
            self.rank = 0

        return self.device

    def create_model(self):
        print(f"Creating MSFFNet model with backbone: {self.config['backbone']}")

        model = create_msffnet_model(
            num_classes=self.config['num_classes'],
            backbone=self.config['backbone'],
            downsample_factor=self.config['downsample_factor'],
            pretrained=False,  # 训练时不使用预训练权重
            enable_visualization=self.config.get('enable_visualization', False)
        )

        if not self.config['pretrained'] and self.config['model_path'] == '':
            print("Initializing model weights...")
            weights_init(model)

        if self.config['model_path'] != '':
            print(f"Loading weights from {self.config['model_path']}...")
            model_dict = model.state_dict()
            pretrained_dict = torch.load(self.config['model_path'], map_location=self.device)

            load_key, no_load_key, temp_dict = [], [], {}
            for k, v in pretrained_dict.items():
                if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                    temp_dict[k] = v
                    load_key.append(k)
                else:
                    no_load_key.append(k)

            model_dict.update(temp_dict)
            model.load_state_dict(model_dict)

            if self.local_rank == 0:
                print(f"Successful Load Key Num: {len(load_key)}")
                print(f"Fail To Load Key Num: {len(no_load_key)}")
                if no_load_key:
                    print(f"First 10 failed keys: {no_load_key[:10]}")

        return model

    def setup_training(self, model, num_train, num_val):
        if self.local_rank == 0:
            time_str = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
            log_dir = os.path.join(self.config['save_dir'], "loss_" + str(time_str))
            self.loss_history = LossHistory(log_dir, model, input_shape=self.config['input_shape'])
        else:
            self.loss_history = None

        if self.config['fp16']:
            from torch.cuda.amp import GradScaler as GradScaler
            self.scaler = GradScaler()
        else:
            self.scaler = None

        model_train = model.train()

        if self.config['sync_bn'] and torch.cuda.device_count() > 1 and self.config['distributed']:
            model_train = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model_train)
        elif self.config['sync_bn']:
            print("Sync_bn is not support in one gpu or not distributed.")

        if self.config['Cuda']:
            if self.config['distributed']:
                model_train = model_train.cuda(self.local_rank)
                model_train = torch.nn.parallel.DistributedDataParallel(
                    model_train, device_ids=[self.local_rank], find_unused_parameters=True
                )
            else:
                model_train = torch.nn.DataParallel(model)
                cudnn.benchmark = True
                model_train = model_train.cuda()

        return model_train

    def create_data_loaders(self, train_lines, val_lines):
        train_dataset = DeeplabDataset(
            train_lines,
            self.config['input_shape'],
            self.config['num_classes'],
            True,
            self.config['VOCdevkit_path']
        )
        val_dataset = DeeplabDataset(
            val_lines,
            self.config['input_shape'],
            self.config['num_classes'],
            False,
            self.config['VOCdevkit_path']
        )

        num_train = len(train_lines)
        num_val = len(val_lines)

        batch_size = self.config['Freeze_batch_size'] if self.config['Freeze_Train'] else self.config[
            'Unfreeze_batch_size']

        if self.config['distributed']:
            train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
            val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
            batch_size = batch_size // torch.cuda.device_count()
            shuffle = False
        else:
            train_sampler = None
            val_sampler = None
            shuffle = True

        gen = DataLoader(
            train_dataset,
            shuffle=shuffle,
            batch_size=batch_size,
            num_workers=self.config['num_workers'],
            pin_memory=True,
            drop_last=True,
            collate_fn=deeplab_dataset_collate,
            sampler=train_sampler,
            worker_init_fn=partial(worker_init_fn, rank=self.rank, seed=self.config['seed'])
        )

        gen_val = DataLoader(
            val_dataset,
            shuffle=shuffle,
            batch_size=batch_size,
            num_workers=self.config['num_workers'],
            pin_memory=True,
            drop_last=True,
            collate_fn=deeplab_dataset_collate,
            sampler=val_sampler,
            worker_init_fn=partial(worker_init_fn, rank=self.rank, seed=self.config['seed'])
        )

        return gen, gen_val, num_train, num_val, batch_size

    def create_optimizer(self, model_train, batch_size):
        nbs = 16
        lr_limit_max = 5e-4 if self.config['optimizer_type'] == 'adam' else 1e-1
        lr_limit_min = 3e-4 if self.config['optimizer_type'] == 'adam' else 5e-4

        if self.config['backbone'] == "xception":
            lr_limit_max = 1e-4 if self.config['optimizer_type'] == 'adam' else 1e-1
            lr_limit_min = 1e-4 if self.config['optimizer_type'] == 'adam' else 5e-4

        Init_lr_fit = min(max(batch_size / nbs * self.config['Init_lr'], lr_limit_min), lr_limit_max)
        Min_lr_fit = min(max(batch_size / nbs * self.config['Min_lr'], lr_limit_min * 1e-2), lr_limit_max * 1e-2)

        if self.config['optimizer_type'] == 'adam':
            optimizer = optim.Adam(
                model_train.parameters(),
                Init_lr_fit,
                betas=(self.config['momentum'], 0.999),
                weight_decay=self.config['weight_decay']
            )
        else:
            optimizer = optim.SGD(
                model_train.parameters(),
                Init_lr_fit,
                momentum=self.config['momentum'],
                nesterov=True,
                weight_decay=self.config['weight_decay']
            )

        lr_scheduler_func = get_lr_scheduler(
            self.config['lr_decay_type'],
            Init_lr_fit,
            Min_lr_fit,
            self.config['UnFreeze_Epoch']
        )

        return optimizer, lr_scheduler_func, Init_lr_fit, Min_lr_fit

    def visualize_frequency_features(self, model, gen, epoch):
        if epoch % 10 == 0 and self.local_rank == 0:
            model.eval()
            with torch.no_grad():
                try:
                    data_batch = next(iter(gen))
                    sample_inputs = data_batch[0]

                    if sample_inputs is not None:
                        if self.config['Cuda']:
                            sample_inputs = sample_inputs.cuda()

                        outputs = model(sample_inputs)

                        visualize_feature_fft(outputs, epoch=epoch, tag="msffnet_output")

                        extract_frequency_distribution(outputs, epoch=epoch, tag="msffnet_output")

                        print(f"[Epoch {epoch}] Frequency feature visualization completed.")

                except StopIteration:
                    print(f"[Warning] Cannot get sample for visualization at epoch {epoch}")
                except Exception as e:
                    print(f"[Error] Frequency visualization failed: {e}")

            model.train()

    def train_epoch(self, epoch, model_train, model, optimizer, lr_scheduler_func,
                    gen, gen_val, epoch_step, epoch_step_val, UnFreeze_flag):

        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)

        fit_one_epoch(
            model_train,
            model,
            self.loss_history,
            self.eval_callback,
            optimizer,
            epoch,
            epoch_step,
            epoch_step_val,
            gen,
            gen_val,
            self.config['UnFreeze_Epoch'],
            self.config['Cuda'],
            self.config['dice_loss'],
            self.config['focal_loss'],
            self.config['cls_weights'],
            self.config['num_classes'],
            self.config['fp16'],
            self.scaler,
            self.config['save_period'],
            self.config['save_dir'],
            self.local_rank
        )

        self.visualize_frequency_features(model, gen, epoch)

        if self.config['distributed']:
            dist.barrier()

    def run(self):

        self.setup_environment()

        with open(os.path.join(self.config['VOCdevkit_path'], "VOC2007/ImageSets/Segmentation/train.txt"), "r") as f:
            train_lines = f.readlines()
        with open(os.path.join(self.config['VOCdevkit_path'], "VOC2007/ImageSets/Segmentation/val.txt"), "r") as f:
            val_lines = f.readlines()

        self.model = self.create_model()

        self.model_train = self.setup_training(self.model, len(train_lines), len(val_lines))

        gen, gen_val, num_train, num_val, batch_size = self.create_data_loaders(train_lines, val_lines)

        self.optimizer, lr_scheduler_func, Init_lr_fit, Min_lr_fit = self.create_optimizer(self.model_train, batch_size)

        epoch_step = num_train // batch_size
        epoch_step_val = num_val // batch_size

        if epoch_step == 0 or epoch_step_val == 0:
            raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")

        if self.local_rank == 0:
            self.eval_callback = EvalCallback(
                self.model,
                self.config['input_shape'],
                self.config['num_classes'],
                val_lines,
                self.config['VOCdevkit_path'],
                self.loss_history.log_dir if self.loss_history else '',
                self.config['Cuda'],
                eval_flag=self.config['eval_flag'],
                period=self.config['eval_period']
            )

        if self.local_rank == 0:
            show_config(
                num_classes=self.config['num_classes'],
                backbone=self.config['backbone'],
                model_path=self.config['model_path'],
                input_shape=self.config['input_shape'],
                Init_Epoch=self.config['Init_Epoch'],
                Freeze_Epoch=self.config['Freeze_Epoch'],
                UnFreeze_Epoch=self.config['UnFreeze_Epoch'],
                Freeze_batch_size=self.config['Freeze_batch_size'],
                Unfreeze_batch_size=self.config['Unfreeze_batch_size'],
                Freeze_Train=self.config['Freeze_Train'],
                Init_lr=Init_lr_fit,
                Min_lr=Min_lr_fit,
                optimizer_type=self.config['optimizer_type'],
                momentum=self.config['momentum'],
                lr_decay_type=self.config['lr_decay_type'],
                save_period=self.config['save_period'],
                save_dir=self.config['save_dir'],
                num_workers=self.config['num_workers'],
                num_train=num_train,
                num_val=num_val
            )

        UnFreeze_flag = False
        if self.config['Freeze_Train']:
            for param in self.model.backbone.parameters():
                param.requires_grad = False

        for epoch in range(self.config['Init_Epoch'], self.config['UnFreeze_Epoch']):
            if epoch >= self.config['Freeze_Epoch'] and not UnFreeze_flag and self.config['Freeze_Train']:
                batch_size = self.config['Unfreeze_batch_size']

                nbs = 16
                lr_limit_max = 5e-4 if self.config['optimizer_type'] == 'adam' else 1e-1
                lr_limit_min = 3e-4 if self.config['optimizer_type'] == 'adam' else 5e-4

                if self.config['backbone'] == "xception":
                    lr_limit_max = 1e-4 if self.config['optimizer_type'] == 'adam' else 1e-1
                    lr_limit_min = 1e-4 if self.config['optimizer_type'] == 'adam' else 5e-4

                Init_lr_fit = min(max(batch_size / nbs * self.config['Init_lr'], lr_limit_min), lr_limit_max)
                Min_lr_fit = min(max(batch_size / nbs * self.config['Min_lr'], lr_limit_min * 1e-2),
                                 lr_limit_max * 1e-2)

                lr_scheduler_func = get_lr_scheduler(
                    self.config['lr_decay_type'],
                    Init_lr_fit,
                    Min_lr_fit,
                    self.config['UnFreeze_Epoch']
                )

                for param in self.model.backbone.parameters():
                    param.requires_grad = True

                epoch_step = num_train // batch_size
                epoch_step_val = num_val // batch_size

                if epoch_step == 0 or epoch_step_val == 0:
                    raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")

                if self.config['distributed']:
                    batch_size = batch_size // torch.cuda.device_count()

                train_dataset = DeeplabDataset(
                    train_lines,
                    self.config['input_shape'],
                    self.config['num_classes'],
                    True,
                    self.config['VOCdevkit_path']
                )
                val_dataset = DeeplabDataset(
                    val_lines,
                    self.config['input_shape'],
                    self.config['num_classes'],
                    False,
                    self.config['VOCdevkit_path']
                )

                if self.config['distributed']:
                    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
                    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
                    shuffle = False
                else:
                    train_sampler = None
                    val_sampler = None
                    shuffle = True

                gen = DataLoader(
                    train_dataset,
                    shuffle=shuffle,
                    batch_size=batch_size,
                    num_workers=self.config['num_workers'],
                    pin_memory=True,
                    drop_last=True,
                    collate_fn=deeplab_dataset_collate,
                    sampler=train_sampler,
                    worker_init_fn=partial(worker_init_fn, rank=self.rank, seed=self.config['seed'])
                )

                gen_val = DataLoader(
                    val_dataset,
                    shuffle=shuffle,
                    batch_size=batch_size,
                    num_workers=self.config['num_workers'],
                    pin_memory=True,
                    drop_last=True,
                    collate_fn=deeplab_dataset_collate,
                    sampler=val_sampler,
                    worker_init_fn=partial(worker_init_fn, rank=self.rank, seed=self.config['seed'])
                )

                UnFreeze_flag = True

            if self.config['distributed']:
                gen.sampler.set_epoch(epoch)

            self.train_epoch(
                epoch,
                self.model_train,
                self.model,
                self.optimizer,
                lr_scheduler_func,
                gen,
                gen_val,
                epoch_step,
                epoch_step_val,
                UnFreeze_flag
            )

        if self.local_rank == 0 and self.loss_history:
            self.loss_history.writer.close()

        print("Training completed!")


def main():
    config = {
        "Cuda": True,
        "seed": 11,
        "distributed": False,
        "sync_bn": False,
        "fp16": False,

        "num_classes": 2,
        "backbone": "mobilenet",
        "pretrained": False,
        "model_path": "",
        "downsample_factor": 8,
        "input_shape": [512, 512],

        "Init_Epoch": 0,
        "Freeze_Epoch": 50,
        "Freeze_batch_size": 8,
        "UnFreeze_Epoch": 100,
        "Unfreeze_batch_size": 4,
        "Freeze_Train": False,

        "Init_lr": 5e-3,
        "Min_lr": 5e-5,
        "optimizer_type": "sgd",
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "lr_decay_type": 'cos',

        "save_period": 5,
        "save_dir": 'logs',
        "eval_flag": True,
        "eval_period": 5,

        "VOCdevkit_path": 'VOCdevkit',
        "dice_loss": True,
        "focal_loss": False,
        "cls_weights": np.ones([2], np.float32),
        "num_workers": 4,

        "enable_visualization": True,
    }

    trainer = MSFFNetTrainer(config)
    trainer.run()


if __name__ == "__main__":
    main()