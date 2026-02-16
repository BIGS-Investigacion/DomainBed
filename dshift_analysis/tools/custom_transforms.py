from torchvision import transforms as T

base = T.Compose([
    T.ToTensor(),
])

basic_conch = T.Compose(
            [
                T.Resize(size=(224,224), interpolation=T.InterpolationMode.BICUBIC, max_size=None, antialias=True),
                T.ToTensor(),
                T.Normalize(mean = (0.48145466, 0.4578275, 0.40821073),
                            std = (0.26862954, 0.26130258, 0.27577711))
            ]
        )

basic_resnet = T.Compose(
            [
                T.Resize(size=(224,224), interpolation=T.InterpolationMode.BICUBIC, max_size=None, antialias=True),
                T.ToTensor(),
                T.Normalize(mean = (0.485, 0.456, 0.406),
                            std = (0.229, 0.224, 0.225))
            ]
        )


Transform_Dict = {
    'Conch': basic_conch,
    'ResNet50': basic_resnet,
    'Base': base
}