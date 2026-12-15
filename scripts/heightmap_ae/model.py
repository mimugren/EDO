"""Compact deterministic 2-D convolutional autoencoder for 1 x 64 x 64 heights."""
import torch
from torch import nn


class HeightmapAE(nn.Module):
    def __init__(self, resolution=64, latent_dim=128):
        super().__init__()
        if resolution % 8:
            raise ValueError('Resolution must be divisible by 8')
        self.resolution=resolution; self.latent_dim=latent_dim; self.side=resolution//8
        self.encoder_conv=nn.Sequential(
            nn.Conv2d(1,8,4,2,1),nn.LeakyReLU(.1),
            nn.Conv2d(8,16,4,2,1),nn.LeakyReLU(.1),
            nn.Conv2d(16,32,4,2,1),nn.LeakyReLU(.1))
        self.to_latent=nn.Linear(32*self.side*self.side,latent_dim)
        self.from_latent=nn.Linear(latent_dim,32*self.side*self.side)
        self.decoder_conv=nn.Sequential(
            nn.ConvTranspose2d(32,16,4,2,1),nn.LeakyReLU(.1),
            nn.ConvTranspose2d(16,8,4,2,1),nn.LeakyReLU(.1),
            nn.ConvTranspose2d(8,1,4,2,1),nn.Sigmoid())

    def encode(self,x):
        return self.to_latent(self.encoder_conv(x).flatten(1))

    def decode(self,z):
        return self.decoder_conv(self.from_latent(z).reshape(-1,32,self.side,self.side))

    def forward(self,x):return self.decode(self.encode(x))


def reconstruction_loss(prediction,target,gradient_weight=.05):
    mse=(prediction-target).square().mean()
    dx=((prediction[:,:,:,1:]-prediction[:,:,:,:-1])-(target[:,:,:,1:]-target[:,:,:,:-1])).abs().mean()
    dy=((prediction[:,:,1:,:]-prediction[:,:,:-1,:])-(target[:,:,1:,:]-target[:,:,:-1,:])).abs().mean()
    return mse+gradient_weight*(dx+dy)/2


class DeblurredHeightmapAE(nn.Module):
    """Learned residual deblurring after the bottleneck, without input shortcuts.

    This learns an inverse correction from paired AE outputs and heightmaps;
    it is not an analytic deconvolution with a known blur kernel.
    """
    def __init__(self, resolution=64, latent_dim=128, channels=8):
        super().__init__()
        self.ae=HeightmapAE(resolution,latent_dim)
        self.refiner=nn.Sequential(
            nn.Conv2d(1,channels,3,padding=1),nn.LeakyReLU(.1),
            nn.Conv2d(channels,channels,3,padding=2,dilation=2),nn.LeakyReLU(.1),
            nn.Conv2d(channels,channels,3,padding=1),nn.LeakyReLU(.1),
            nn.Conv2d(channels,1,3,padding=1))
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)

    def encode(self,x):return self.ae.encode(x)

    def refine(self,raw):
        return (raw+self.refiner(raw)).clamp(0,1)

    def decode(self,z):return self.refine(self.ae.decode(z))

    def forward(self,x):return self.decode(self.encode(x))


def load_model(state):
    if state.get('model_type')=='ae_with_deblur':
        model=DeblurredHeightmapAE(state['resolution'],state['config']['training']['latent_dim'],
                                  state['config']['deblur']['channels'])
    else:
        model=HeightmapAE(state['resolution'],state['config']['training']['latent_dim'])
    model.load_state_dict(state['model'])
    return model.to('cpu')
