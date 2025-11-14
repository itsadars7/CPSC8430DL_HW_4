#!/usr/bin/env python3
"""
Adarsha Neupane
CPSC 8430 - Deep Learning
HW-4

Implementation of:
 - DCGAN
 - WGAN-GP
 - ACGAN

Usage:
    python train_gans.py --model dcgan --epochs 20
"""

import os
import argparse
import random
from pathlib import Path
from itertools import chain
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
import torchvision
import numpy as np

# seed for reproduction
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02) # GANs Conv-> Weight Initialization with mean=0 and std=0.02
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02) # GANs BAtchNorm-> Weight Initialization with mean=1 and std=0.02
        nn.init.constant_(m.bias.data, 0)
    elif classname.find('InstanceNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02) # WGAN InstanceNorm-> Weight Initialization with mean=1 and std=0.02
        nn.init.constant_(m.bias.data, 0)
        
def save_sample_grid(images, path, nrow=8, normalize=True):
    grid = utils.make_grid(images, nrow=nrow, normalize=normalize, scale_each=True)
    utils.save_image(grid, path)


# Models

# DCGAN Generator    
class DCGAN_G(nn.Module):
    def __init__(self, nz=100, ngf=64, nc=3):
        super().__init__()
        # Project and reshape to 4x4
        self.net = nn.Sequential(
            # input Z: nz x 1 x 1
            nn.ConvTranspose2d(nz, ngf * 8, kernel_size=5, stride=2, padding=1, output_padding=1, bias=False),  # 4x4
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=5, stride=2, padding=2, output_padding=1, bias=False),  # 8x8
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=5, stride=2, padding=2, output_padding=1, bias=False),  # 16x16
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=5, stride=2, padding=2, output_padding=1, bias=False),  # 32x32
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(ngf, nc, kernel_size=5, stride=2, padding=2,output_padding=1, bias=False),  # 64 * 64
            nn.Tanh()
        )

    def forward(self, z):
        # z shape: (B, nz)
        z = z.view(z.size(0), z.size(1), 1, 1)
        return self.net(z)

# DCGAN Discriminator
class DCGAN_D(nn.Module):
    def __init__(self, nc=3, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            # input 3 x 64 x 64
            nn.Conv2d(nc, ndf, kernel_size=5, stride=2, padding=2, bias=False),  # 32x32
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf, ndf * 2, kernel_size=5, stride=2, padding=2, bias=False),  # 16*16
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=5, stride=2, padding=2, bias=False),  # 8x8
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=5, stride=2, padding=2, bias=False),  # 4x4
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=0, bias=False),  # 1x1
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).view(-1, 1).squeeze(1)  # (B,)

# WGAN Critic 
class WGAN_Critic(nn.Module):
    def __init__(self, nc=3, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(nc, ndf, kernel_size=5, stride=2, padding=2), # 32*32
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf, ndf * 2, kernel_size=5, stride=2, padding=2, bias=False), # 16*16
            nn.InstanceNorm2d(ndf * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=5, stride=2, padding=2, bias=False), # 8*8
            nn.InstanceNorm2d(ndf * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
 
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=5, stride=2, padding=2, bias=False), # 4*4 
            nn.InstanceNorm2d(ndf * 8, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=0), #1*1
        )

    def forward(self, x):
        return self.net(x).view(-1)
    
    
# ACGAN: conditional generator and discriminator
class ACGAN_G(nn.Module):
    def __init__(self, nz=100, n_classes=10, ngf=64, nc=3, emb_dim=100):
        super().__init__()
        self.nz = nz
        self.embed = nn.Embedding(n_classes, emb_dim)
        input_dim = nz + emb_dim
        self.net = nn.Sequential(
            nn.ConvTranspose2d(input_dim, ngf * 8, kernel_size=5, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=5, stride=2, padding=2, output_padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=5, stride=2, padding=2, output_padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=5, stride=2, padding=2, output_padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(ngf, nc, kernel_size=5, stride=2, padding=2, output_padding=1, bias=False),
            nn.Tanh()
        )

    def forward(self, z, labels):
        # z: (B, nz), labels: (B,)
        emb = self.embed(labels)  # (B, emb_dim)
        x = torch.cat([z, emb], dim=1)
        x = x.view(x.size(0), x.size(1), 1, 1)
        return self.net(x)

class ACGAN_D(nn.Module):
    def __init__(self, nc=3, ndf=64, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(nc, ndf, kernel_size=5, stride=2, padding=2),  # 32x32
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf, ndf * 2, kernel_size=5, stride=2, padding=2, bias=False),  # 16*16
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=5, stride=2, padding=2, bias=False),  # 8*8
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=5, stride=2, padding=2, bias=False),  # 4*4
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),            
        )
        self.adv_head = nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=0)  # real/fake scalar (sigmoid applied later)
        self.classifier = nn.Sequential(
            nn.Conv2d(ndf * 8, 128, kernel_size=4, stride=1, padding=0),  # 1x1
            nn.Flatten(),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        feats = self.features(x)
        adv = self.adv_head(feats).view(-1)  # (B,)
        cls_logits = self.classifier(feats)  # (B, n_classes)
        return torch.sigmoid(adv), cls_logits  


# Function for shared noise for all 3 GAN models
def make_fixed_noise(nz=100, n_samples=64, n_classes=10, device='cpu'):
    """
    Create a shared fixed noise tensor (for all models)
    and fixed labels (for ACGAN).

    fixed_noise:  (n_samples, nz)
    fixed_labels: (n_samples,)  labels 0..n_classes-1 repeating
    """
    fixed_noise = torch.randn(n_samples, nz, device=device)
    fixed_labels = torch.arange(n_samples, device=device) % n_classes
    return fixed_noise, fixed_labels

# Gradient Penalty for WGAN
def gradient_penalty(critic, real, fake, device='cpu', lambda_gp=10.0):
    batch_size = real.size(0)
    eps = torch.rand(batch_size, 1, 1, 1, device=device)
    interp = eps * real + (1 - eps) * fake
    interp.requires_grad_(True)
    pred = critic(interp)
    grads = torch.autograd.grad(outputs=pred, inputs=interp,
                                grad_outputs=torch.ones_like(pred, device=device),
                                create_graph=True, retain_graph=True, only_inputs=True)[0]
    grads = grads.view(grads.size(0), -1)
    grad_norm = grads.norm(2, dim=1)
    gp = lambda_gp * ((grad_norm - 1.0) ** 2).mean()
    return gp


# Training loops
def train_dcgan(cfg):
    device = cfg.device
    nz = cfg.nz
    # models
    netG = DCGAN_G(nz=nz).to(device)
    netD = DCGAN_D().to(device)
    netG.apply(weights_init)
    netD.apply(weights_init)

    # data
    dataloader = cfg.dataloader

    criterion = nn.BCELoss()
    optimizerD = torch.optim.Adam(netD.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    optimizerG = torch.optim.Adam(netG.parameters(), lr=cfg.lr, betas=(0.5, 0.999))

    # fixed_noise = torch.randn(64, nz, device=device)
    fixed_noise = cfg.fixed_noise

    real_label = 1.
    fake_label = 0.

    out_dir = cfg.out_dir
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(cfg.epochs):
        for i, (data, _) in enumerate(dataloader):
            b_size = data.size(0)
            data = data.to(device)

            # Update D: maximize log(D(x)) + log(1 - D(G(z)))
            netD.zero_grad()
            label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
            output = netD(data)
            errD_real = criterion(output, label)
            errD_real.backward()

            noise = torch.randn(b_size, nz, device=device)
            fake = netG(noise)
            label.fill_(fake_label)
            output = netD(fake.detach())
            errD_fake = criterion(output, label)
            errD_fake.backward()
            optimizerD.step()

            # Update G: maximize log(D(G(z)))
            netG.zero_grad()
            label.fill_(real_label)  # we want D(G(z)) to be real
            output = netD(fake)
            errG = criterion(output, label)
            errG.backward()
            optimizerG.step()

            if i % 50 == 0:
                print(f"[DCGAN] Epoch {epoch}/{cfg.epochs} Batch {i}/{len(dataloader)} "
                      f"Loss_D={(errD_real+errD_fake).item():.4f} Loss_G={errG.item():.4f}")

        # save samples
        if epoch == cfg.epochs - 1:
            with torch.no_grad():
                samples = netG(fixed_noise).cpu()
                # save_sample_grid((samples + 1) / 2.0, os.path.join(out_dir, f"epoch_{epoch:03d}.png"))
                samples = (samples + 1) / 2.0 

                epoch_dir = os.path.join(out_dir, f"epoch_{epoch:03d}")
                os.makedirs(epoch_dir, exist_ok=True)

                for j, img in enumerate(samples):
                    img_path = os.path.join(epoch_dir, f"sample_{j:03d}.png")
                    utils.save_image(img, img_path)
                                 
        # checkpoint
        torch.save({'G': netG.state_dict(), 'D': netD.state_dict()}, os.path.join(out_dir, f"ckpt_epoch_{epoch:03d}.pt"))

def train_wgangp(cfg):
    device = cfg.device
    nz = cfg.nz
    # models
    netG = DCGAN_G(nz=nz).to(device)   # generator same as DCGAN
    critic = WGAN_Critic().to(device)
    netG.apply(weights_init)
    critic.apply(weights_init)

    dataloader = cfg.dataloader

    optimizerC = torch.optim.Adam(critic.parameters(), lr=cfg.lr, betas=(0.0, 0.9))
    optimizerG = torch.optim.Adam(netG.parameters(), lr=cfg.lr, betas=(0.0, 0.9))

    # fixed_noise = torch.randn(64, nz, device=device)
    fixed_noise = cfg.fixed_noise

    out_dir = cfg.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # hyperparams
    n_critic = cfg.n_critic # no. of discriminator update per generator updates
    lambda_gp = cfg.lambda_gp

    for epoch in range(cfg.epochs):
        for i, (real, _) in enumerate(dataloader):
            real = real.to(device)
            b_size = real.size(0)

            # train critic n_critic times
            for _ in range(n_critic):
                z = torch.randn(b_size, nz, device=device)
                fake = netG(z)
                critic.zero_grad()
                real_pred = critic(real)
                fake_pred = critic(fake.detach())
                gp = gradient_penalty(critic, real, fake.detach(), device=device, lambda_gp=lambda_gp)
                loss_c = fake_pred.mean() - real_pred.mean() + gp
                loss_c.backward()
                optimizerC.step()

            # train generator
            netG.zero_grad()
            z = torch.randn(b_size, nz, device=device)
            fake = netG(z)
            gen_loss = -critic(fake).mean()
            gen_loss.backward()
            optimizerG.step()

            if i % 50 == 0:
                print(f"[WGAN-GP] Epoch {epoch}/{cfg.epochs} Batch {i}/{len(dataloader)} "
                      f"Loss_C={loss_c.item():.4f} Loss_G={gen_loss.item():.4f}")

        # save samples
        if epoch == cfg.epochs - 1:
            with torch.no_grad():
                samples = netG(fixed_noise).cpu()
                # save_sample_grid((samples + 1) / 2.0, os.path.join(out_dir, f"epoch_{epoch:03d}.png"))
                samples = (samples + 1) / 2.0 

                epoch_dir = os.path.join(out_dir, f"epoch_{epoch:03d}")
                os.makedirs(epoch_dir, exist_ok=True)

                for j, img in enumerate(samples):
                    img_path = os.path.join(epoch_dir, f"sample_{j:03d}.png")
                    utils.save_image(img, img_path)
                                 
        torch.save({'G': netG.state_dict(), 'C': critic.state_dict()}, os.path.join(out_dir, f"ckpt_epoch_{epoch:03d}.pt"))

def train_acgan(cfg):
    device = cfg.device
    nz = cfg.nz
    n_classes = cfg.n_classes

    netG = ACGAN_G(nz=nz, n_classes=n_classes).to(device)
    netD = ACGAN_D(n_classes=n_classes).to(device)
    netG.apply(weights_init)
    netD.apply(weights_init)

    dataloader = cfg.dataloader

    criterion_adv = nn.BCELoss()
    criterion_cls = nn.CrossEntropyLoss()
    optD = torch.optim.Adam(netD.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    optG = torch.optim.Adam(netG.parameters(), lr=cfg.lr, betas=(0.5, 0.999))

    # fixed_noise = torch.randn(64, nz, device=device)
    fixed_noise = cfg.fixed_noise
    # fixed_labels = torch.randint(0, n_classes, (64,), device=device)
    fixed_labels = cfg.fixed_labels

    out_dir = cfg.out_dir
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(cfg.epochs):
        for i, (imgs, labels) in enumerate(dataloader):
            b_size = imgs.size(0)
            imgs = imgs.to(device)
            labels = labels.to(device)

            # Train Distcriminator on real
            netD.zero_grad()
            real_adv, real_cls = netD(imgs)
            real_label = torch.ones(b_size, device=device)
            loss_real_adv = criterion_adv(real_adv, real_label)
            loss_real_cls = criterion_cls(real_cls, labels)
            loss_real = loss_real_adv + loss_real_cls
            loss_real.backward()

            # Train Distcriminator on fake
            noise = torch.randn(b_size, nz, device=device)
            fake_labels = torch.randint(0, n_classes, (b_size,), device=device)
            fake_imgs = netG(noise, fake_labels)
            fake_adv, fake_cls_logits = netD(fake_imgs.detach())
            fake_label = torch.zeros(b_size, device=device)
            loss_fake_adv = criterion_adv(fake_adv, fake_label)
            loss_fake_cls = criterion_cls(fake_cls_logits, fake_labels)  
            loss_fake = loss_fake_adv + loss_fake_cls
            loss_fake.backward()
            optD.step()

            # Train Generator
            netG.zero_grad()
            fake_adv, fake_cls_logits = netD(fake_imgs)
            # For generator: want Discriminator to predict real and correct class
            loss_g_adv = criterion_adv(fake_adv, torch.ones_like(fake_adv, device=device))
            loss_g_cls = criterion_cls(fake_cls_logits, fake_labels)
            loss_g = loss_g_adv + loss_g_cls
            loss_g.backward()
            optG.step()

            if i % 50 == 0:
                print(f"[ACGAN] Epoch {epoch}/{cfg.epochs} Batch {i}/{len(dataloader)} "
                      f"LossD={(loss_real+loss_fake).item():.4f} LossG={loss_g.item():.4f}")

        # save samples
        if epoch == cfg.epochs - 1:
            with torch.no_grad():
                samples = netG(fixed_noise, fixed_labels).cpu()
                # save_sample_grid((samples + 1) / 2.0, os.path.join(out_dir, f"epoch_{epoch:03d}.png"))
                samples = (samples + 1) / 2.0 

                epoch_dir = os.path.join(out_dir, f"epoch_{epoch:03d}")
                os.makedirs(epoch_dir, exist_ok=True)

                for j, img in enumerate(samples):
                    img_path = os.path.join(epoch_dir, f"sample_{j:03d}.png")
                    utils.save_image(img, img_path)
        
        torch.save({'G': netG.state_dict(), 'D': netD.state_dict()}, os.path.join(out_dir, f"ckpt_epoch_{epoch:03d}.pt"))

        
# Main entry
def get_dataloader(batch_size=128, data_root="./data"):
    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
    ])
    ds = datasets.CIFAR10(root=data_root, train=True, download=False, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    return loader

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["dcgan","wgangp","acgan"], required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--nz", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--n_critic", type=int, default=5) 
    p.add_argument("--lambda_gp", type=float, default=10.0)
    p.add_argument("--out", type=str, default="./outputs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n_classes", type=int, default=10)
    return p.parse_args()

def main():
    cfg = parse_args()
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    cfg.device = device

    dataloader = get_dataloader(batch_size=cfg.batch, data_root="./data")
    cfg.dataloader = dataloader
    cfg.out_dir = os.path.join(cfg.out, cfg.model)
    cfg.n_classes = cfg.n_classes

    # Shared fixed noise / labels for *all* models
    fixed_noise, fixed_labels = make_fixed_noise(
        nz=cfg.nz,
        n_samples=1000,
        n_classes=cfg.n_classes,
        device=device
    )
    cfg.fixed_noise = fixed_noise
    cfg.fixed_labels = fixed_labels

    print("Model:", cfg.model)
    print("Device:", device)
    print("Batches per epoch:", len(dataloader))

    if cfg.model == "dcgan":
        train_dcgan(cfg)
    elif cfg.model == "wgangp":
        cfg.lr = 1e-4
        train_wgangp(cfg)
    elif cfg.model == "acgan":
        train_acgan(cfg)
    else:
        raise ValueError("Unknown model")

if __name__ == "__main__":
    main()