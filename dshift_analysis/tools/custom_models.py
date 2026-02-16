import torch
from typing import Callable, List, Optional, Sequence, Tuple, Union, Literal, Type
from torch import nn

class CustomModel(torch.nn.Module):
    require_checkpoint: bool = False

    def __init__(self, checkpoint_path=None):
        super(CustomModel, self).__init__()
        self.network, self.n_outputs = self.build_network(checkpoint_path=checkpoint_path)

    def build_network(self):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError

    def freeze_bn(self):
        for m in self.network.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

class Conch(CustomModel):
    require_checkpoint = True

    def build_network(self, checkpoint_path):
        from conch.open_clip_custom import create_model_from_pretrained, create_model

        print('Model:')
        print("\tmConch (ViT-B16)")

        network, _ = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=checkpoint_path)

        # disable contrastive learning
        network.visual.use_attentional_pool_contrast = True
        network.visual.use_attentional_pool_caption = False

        n_outputs = 512 if network.visual.use_attentional_pool_contrast else 768
        
        return network, n_outputs

    def forward(self, x):
        return self.network.encode_image(x, normalize=True, proj_contrast=self.network.visual.use_attentional_pool_contrast)

class ResNet50(CustomModel):
    require_checkpoint = False

    def build_network(self, checkpoint_path=None):
        import timm
        print('Model:')
        print("\tmResNet50")

        network= timm.create_model('resnet50', pretrained=True)
        n_outputs = network.fc.out_features
        return network, n_outputs

    def forward(self, x):
        return self.network(x)
