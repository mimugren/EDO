"""CPU heightmap autoencoder: learned latent vector, occupancy and height heads."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from torch import nn
import torch.nn.functional as F

class CSGAutoencoder(nn.Module):
    def __init__(self,resolution=128,latent_dim=128):
        super().__init__();self.resolution=resolution;self.latent_dim=latent_dim;self.side=resolution//16
        self.encoder=nn.Sequential(nn.Conv2d(1,8,4,2,1),nn.LeakyReLU(.1),nn.Conv2d(8,16,4,2,1),nn.LeakyReLU(.1),nn.Conv2d(16,24,4,2,1),nn.LeakyReLU(.1),nn.Conv2d(24,32,4,2,1),nn.LeakyReLU(.1))
        self.to_z=nn.Linear(32*self.side**2,latent_dim);self.from_z=nn.Linear(latent_dim,32*self.side**2)
        layers=[]
        for a,b in ((32,24),(24,16),(16,8),(8,8)):
            layers.extend([nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),nn.Conv2d(a,b,3,padding=1),nn.LeakyReLU(.1)])
        layers.append(nn.Conv2d(8,2,3,padding=1));self.decoder=nn.Sequential(*layers)

    def encode(self,x):return torch.tanh(self.to_z(self.encoder(x).flatten(1)))
    def heads(self,z):
        y=self.decoder(self.from_z(z).reshape(-1,32,self.side,self.side))
        return y[:,:1],torch.sigmoid(y[:,1:])
    def decode(self,z):
        mask,height=self.heads(z)
        # Explicit deterministic application rule; no reference image enters this path.
        return torch.where((mask>=0)&(height>=.05),height,torch.zeros_like(height))
    def forward(self,x,noise=0):
        z=self.encode(x)
        if noise:z=(z+torch.randn_like(z)*noise).clamp(-1,1)
        return self.heads(z),z

def objective(heads,target):
    logits,height=heads;m=(target>=.05).float();prob=torch.sigmoid(logits)
    bce=F.binary_cross_entropy_with_logits(logits,m)
    dice=1-((2*(prob*m).sum((1,2,3))+1)/(prob.sum((1,2,3))+m.sum((1,2,3))+1)).mean()
    height_loss=((height-target).abs()*m).sum()/m.sum().clamp_min(1)
    soft=height*prob
    pixel=(soft-target).square().mean()
    dx=((soft[:,:,:,1:]-soft[:,:,:,:-1])-(target[:,:,:,1:]-target[:,:,:,:-1])).abs().mean()
    dy=((soft[:,:,1:,:]-soft[:,:,:-1,:])-(target[:,:,1:,:]-target[:,:,:-1,:])).abs().mean()
    return bce+.5*dice+2*height_loss+2*pixel+.15*(dx+dy)

def load(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=CSGAutoencoder(state['resolution'],state['latent_dim']);model.load_state_dict(state['model']);model.eval()
    return model,state
