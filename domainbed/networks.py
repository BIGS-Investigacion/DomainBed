# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models

from domainbed.lib import wide_resnet
import copy

import timm


def remove_batch_norm_from_resnet(model):
    fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
    model.eval()

    model.conv1 = fuse(model.conv1, model.bn1)
    model.bn1 = Identity()

    for name, module in model.named_modules():
        if name.startswith("layer") and len(name) == 6:
            for b, bottleneck in enumerate(module):
                for name2, module2 in bottleneck.named_modules():
                    if name2.startswith("conv"):
                        bn_name = "bn" + name2[-1]
                        setattr(bottleneck, name2,
                                fuse(module2, getattr(bottleneck, bn_name)))
                        setattr(bottleneck, bn_name, Identity())
                if isinstance(bottleneck.downsample, torch.nn.Sequential):
                    bottleneck.downsample[0] = fuse(bottleneck.downsample[0],
                                                    bottleneck.downsample[1])
                    bottleneck.downsample[1] = Identity()
    model.train()
    return model


class Identity(nn.Module):
    """An identity layer"""
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class MLP(nn.Module):
    """Just  an MLP"""
    def __init__(self, n_inputs, n_outputs, hparams):
        super(MLP, self).__init__()
        self.input = nn.Linear(n_inputs, hparams['mlp_width'])
        self.dropout = nn.Dropout(hparams['mlp_dropout'])
        self.hiddens = nn.ModuleList([
            nn.Linear(hparams['mlp_width'], hparams['mlp_width'])
            for _ in range(hparams['mlp_depth']-2)])
        self.output = nn.Linear(hparams['mlp_width'], n_outputs)
        self.n_outputs = n_outputs
        self.activation = nn.Identity() # for URM; does not affect other algorithms

    def forward(self, x):
        x = self.input(x)
        x = self.dropout(x)
        x = F.relu(x)
        for hidden in self.hiddens:
            x = hidden(x)
            x = self.dropout(x)
            x = F.relu(x)
        x = self.output(x)
        x = self.activation(x) # for URM; does not affect other algorithms
        return x

class DinoV2(torch.nn.Module):
    """ """
    def __init__(self,input_shape, hparams):
        super(DinoV2, self).__init__()

        self.network = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        self.n_outputs =  5 * 768

        nc = input_shape[0]

        if nc != 3:
            raise RuntimeError("Inputs must have 3 channels")

        self.hparams = hparams
        self.dropout = nn.Dropout(hparams['vit_dropout'])

        if hparams["vit_attn_tune"]:
            for n,p in self.network.named_parameters():
                if 'attn' in n:
                    p.requires_grad = True
                else:
                    p.requires_grad = False


    def forward(self, x):
        x = self.network.get_intermediate_layers(x, n=4, return_class_token=True)
        linear_input = torch.cat([
            x[0][1],
            x[1][1],
            x[2][1],
            x[3][1],
            x[3][0].mean(1)
            ], dim=1)
        return self.dropout(linear_input)

class CLIP(torch.nn.Module):

    def __init__(self, input_shape, hparams):
        super(CLIP, self).__init__()

        self.network = timm.create_model('vit_base_patch16_clip_224.laion2b', pretrained=True, pretrained_strict=False)
        self.n_outputs = self.network.num_features
        self.network.head = Identity()

        # adapt number of channels
        nc = input_shape[0]
        if nc != 3:
            tmp = self.network.conv1.weight.data.clone()

            self.network.conv1 = nn.Conv2d(
                nc, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False
            )

            for i in range(nc):
                self.network.conv1.weight.data[:, i, :, :] = tmp[:, i % 3, :, :]

        self.hparams = hparams
        self.dropout = nn.Dropout(hparams["resnet_dropout"])
        self.freeze_bn()

    def forward(self, x):
        """Encode x into a feature vector of size n_outputs."""
        return self.dropout(self.network(x))

    def train(self, mode=True):
        """
        Override the default train() to freeze the BN parameters
        """
        super().train(mode)
        self.freeze_bn()

    def freeze_bn(self):
        for m in self.network.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

class ResNet(torch.nn.Module):
    """ResNet with the softmax chopped off and the batchnorm frozen"""
    def __init__(self, input_shape, hparams):
        super(ResNet, self).__init__()
        print('Model:')
        if hparams['resnet18']:
            self.network = torchvision.models.resnet18(pretrained=True)
            self.n_outputs = 512
            print("\ResNet18 pretrained on ImageNet")
        else:
            self.network = torchvision.models.resnet50(pretrained=True)
            self.n_outputs = 2048
            print("\ResNet50 pretrained on ImageNet")

        if hparams['resnet50_augmix']:
            self.network = timm.create_model('resnet50.ram_in1k', pretrained=True)
            self.n_outputs = 2048
            print("\ResNet50 pretrained on ImageNet with AugMix")
        
        if hparams["checkpoint_path"]:
            self.network.load_state_dict(torch.load(hparams["checkpoint_path"]))

        # self.network = remove_batch_norm_from_resnet(self.network)

        # adapt number of channels
        nc = input_shape[0]
        if nc != 3:
            tmp = self.network.conv1.weight.data.clone()

            self.network.conv1 = nn.Conv2d(
                nc, 64, kernel_size=(7, 7),
                stride=(2, 2), padding=(3, 3), bias=False)

            for i in range(nc):
                self.network.conv1.weight.data[:, i, :, :] = tmp[:, i % 3, :, :]

        # save memory
        del self.network.fc
        self.network.fc = Identity()

        if hparams["freeze_bn"]:
            self.freeze_bn()
        self.hparams = hparams
        self.dropout = nn.Dropout(hparams['resnet_dropout'])
        self.activation = nn.Identity() # for URM; does not affect other algorithms

    def forward(self, x):
        """Encode x into a feature vector of size n_outputs."""
        return self.activation(self.dropout(self.network(x)))

    def train(self, mode=True):
        """
        Override the default train() to freeze the BN parameters
        """
        super().train(mode)
        if self.hparams["freeze_bn"]:
            self.freeze_bn()

    def freeze_bn(self):
        for m in self.network.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()


class MNIST_CNN(nn.Module):
    """
    Hand-tuned architecture for MNIST.
    Weirdness I've noticed so far with this architecture:
    - adding a linear layer after the mean-pool in features hurts
        RotatedMNIST-100 generalization severely.
    """
    n_outputs = 128

    def __init__(self, input_shape):
        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(input_shape[0], 64, 3, 1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 128, 3, 1, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, 1, padding=1)

        self.bn0 = nn.GroupNorm(8, 64)
        self.bn1 = nn.GroupNorm(8, 128)
        self.bn2 = nn.GroupNorm(8, 128)
        self.bn3 = nn.GroupNorm(8, 128)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.activation = nn.Identity() # for URM; does not affect other algorithms

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn0(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn1(x)

        x = self.conv3(x)
        x = F.relu(x)
        x = self.bn2(x)

        x = self.conv4(x)
        x = F.relu(x)
        x = self.bn3(x)

        x = self.avgpool(x)
        x = x.view(len(x), -1)
        return self.activation(x)


class ContextNet(nn.Module):
    def __init__(self, input_shape):
        super(ContextNet, self).__init__()

        # Keep same dimensions
        padding = (5 - 1) // 2
        self.context_net = nn.Sequential(
            nn.Conv2d(input_shape[0], 64, 5, padding=padding),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 5, padding=padding),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 5, padding=padding),
        )

    def forward(self, x):
        return self.context_net(x)

class CustomModel(torch.nn.Module):
    require_checkpoint: bool = False
    checkpoint_loaded_in_build: bool = False

    def __init__(self, hparams):
        super(CustomModel, self).__init__()
        self.hparams = hparams
        self.network, self.n_outputs = self.build_network()

        if hparams["checkpoint_path"]:
            if not self.checkpoint_loaded_in_build:
                self.network.load_state_dict(torch.load(hparams["checkpoint_path"]), strict=True)
        elif self.require_checkpoint:
            raise NotImplementedError

        if hparams["freeze_bn"]:
            self.freeze_bn()
        
        self.dropout = nn.Dropout(hparams['resnet_dropout'])

    def build_network(self):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError

    def train(self, mode=True):
        """
        Override the default train() to freeze the BN parameters
        """
        super().train(mode)
        if self.hparams["freeze_bn"]:
            self.freeze_bn()

    def freeze_bn(self):
        for m in self.network.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

class RetCCL(CustomModel):
    require_checkpoint = True

    def build_network(self):
        from domainbed.patho_networks import retccl_rn50

        print('Model:')
        print("\tRestNet50 pretrained on RetCCL")

        network = retccl_rn50(num_classes=128,mlp=False, two_branch=False, normlinear=True)
        n_outputs = network.fc.in_features
        
        # save memory
        del network.fc
        network.fc = Identity()

        return network, n_outputs

    def forward(self, x):
        return self.activation(self.dropout(self.network(x)))

class BiomedCLIP(CustomModel):
    require_checkpoint = False

    def build_network(self):
        from open_clip import create_model_from_pretrained, get_tokenizer

        print('Model:')
        print("\tBiomedCLIP")

        network, _ = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        n_outputs = network._modules['visual'].head.proj.out_features

        return network, n_outputs

    def forward(self, x):
        """Encode x into a feature vector of size n_outputs."""
        return self.dropout(self.network(x)[0])

class Uni(CustomModel):
    require_checkpoint = False

    def build_network(self):

        print('Model:')
        print("\tUni (ViT-L16)")

        network = timm.create_model("vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True)
        n_outputs = network.norm.normalized_shape[0]

        return network, n_outputs

    def forward(self, x):
        """Encode x into a feature vector of size n_outputs."""
        return self.dropout(self.network(x))

class Virchow2(CustomModel):
    require_checkpoint = False

    def build_network(self):
        from timm.layers import SwiGLUPacked

        print('Model:')
        print("\tVirchow2 (ViT-H14)")

        network = timm.create_model("hf_hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
        n_outputs = 2560

        return network, n_outputs

    def forward(self, x):
        output = self.dropout(self.network(x))
        
        class_token = output[:, 0]
        patch_tokens = output[:, 5:]

        return torch.cat([class_token, patch_tokens.mean(1)], dim=-1)

class GPFM(CustomModel):
    require_checkpoint = False

    def build_network(self):
        from domainbed.patho_networks import GPFM_get_model,GPFM_get_custom_transformer

        print('Model:')
        print("\tGPFM (ViT-L14)")

        network = GPFM_get_model('GPFM', 0, 1)
        n_outputs = 1024

        return network, n_outputs

    def forward(self, x):
        return self.dropout(self.network(x))

class mSTAR(CustomModel):
    require_checkpoint = False

    def build_network(self):

        print('Model:')
        print("\tmSTAR (ViT-L16)")
        
        network = timm.create_model('hf-hub:Wangyh/mSTAR', pretrained=True, init_values=1e-5, dynamic_img_size=True)
        n_outputs = 1024

        return network, n_outputs

    def forward(self, x):
        return self.dropout(self.network(x))

class Conch(CustomModel):
    require_checkpoint = True
    checkpoint_loaded_in_build = True

    def build_network(self):
        from conch.open_clip_custom import create_model_from_pretrained

        print('Model:')
        print("\tmConch (ViT-B16)")

        checkpoint_path = self.hparams["checkpoint_path"]
        if not checkpoint_path:
            raise ValueError("Conch requires --checkpoint_path with the pretrained weights file.")

        network, _ = create_model_from_pretrained(
            "conch_ViT-B-16", checkpoint_path=checkpoint_path)

        # disable contrastive learning
        network.visual.use_attentional_pool_contrast = True
        network.visual.use_attentional_pool_caption = False

        n_outputs = 512 if network.visual.use_attentional_pool_contrast else 768
        
        return network, n_outputs

    def forward(self, x):
        return self.dropout(self.network.encode_image(x, normalize=True, proj_contrast=self.network.visual.use_attentional_pool_contrast))

class Phikon(CustomModel):
    require_checkpoint = False

    def build_network(self):
        from transformers import AutoImageProcessor, AutoModel
        print('Model:')
        print("\tPhikon (ViT-B16)")

        network = AutoModel.from_pretrained("owkin/phikon")
        n_outputs = 768

        return network, n_outputs

    def forward(self, x):
        return  self.dropout(self.network(x).last_hidden_state[:, 0, :])

def Featurizer(input_shape, hparams):
    """Auto-select an appropriate featurizer for the given input shape."""
    if hparams["custom_net"]:
        if hparams["custom_net"] in globals():
            return globals()[hparams["custom_net"]](hparams)
        else:
            raise NotImplementedError
    if len(input_shape) == 1:
        return MLP(input_shape[0], hparams["mlp_width"], hparams)
    elif input_shape[1:3] == (28, 28):
        return MNIST_CNN(input_shape)
    elif input_shape[1:3] == (32, 32):
        return wide_resnet.Wide_ResNet(input_shape, 16, 2, 0.)
    elif input_shape[1:3] == (224, 224):
        if hparams["vit"]:
            if hparams["dinov2"]:
                return DinoV2(input_shape, hparams)
            elif hparams["clip"]:
                return CLIP(input_shape, hparams)
            else:
                raise NotImplementedError
        return ResNet(input_shape, hparams)
    else:
        raise NotImplementedError


def Classifier(in_features, out_features, is_nonlinear=False):
    if is_nonlinear:
        return torch.nn.Sequential(
            torch.nn.Linear(in_features, in_features // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 2, in_features // 4),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 4, out_features))
    else:
        return torch.nn.Linear(in_features, out_features)


class WholeFish(nn.Module):
    def __init__(self, input_shape, num_classes, hparams, weights=None):
        super(WholeFish, self).__init__()
        featurizer = Featurizer(input_shape, hparams)
        classifier = Classifier(
            featurizer.n_outputs,
            num_classes,
            hparams['nonlinear_classifier'])
        self.net = nn.Sequential(
            featurizer, classifier
        )
        if weights is not None:
            self.load_state_dict(copy.deepcopy(weights))

    def reset_weights(self, weights):
        self.load_state_dict(copy.deepcopy(weights))

    def forward(self, x):
        return self.net(x)
