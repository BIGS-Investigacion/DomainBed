from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

UNI_MEAN = (0.485, 0.456, 0.406)
UNI_STD = (0.229, 0.224, 0.225)
CONCH_MEAN = (0.48145466, 0.4578275, 0.40821073)
CONCH_STD = (0.26862954, 0.26130258, 0.27577711)

basic_img = T.Compose([
            T.Resize((224,224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

aug_img = T.Compose([
    # T.Resize((224,224)),
    T.RandomResizedCrop(224, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.3, 0.3, 0.3, 0.3),
    T.RandomGrayscale(),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

basic_uni = T.Compose(
    [
        T.Resize((224,224)),
        T.ToTensor(),
        T.Normalize(mean=UNI_MEAN, std=UNI_STD),
    ]
)

aug_uni = T.Compose(
    [
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.3),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean=UNI_MEAN, std=UNI_STD),
    ]
)

basic_biomed = T.Compose(
    [
        T.Resize((224,224)),
        T.ToTensor(),
        T.Normalize(mean=CONCH_MEAN, std=CONCH_STD),
    ]
)

aug_biomed = T.Compose(
    [
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.3),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean=CONCH_MEAN, std=CONCH_STD),
    ]
)

basic_retccl = T.Compose(
    [
        T.Resize((256,256)),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD)
    ]
)

aug_retccl = T.Compose(
    [
        T.RandomResizedCrop(256, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.3),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD),
    ]
)

basic_virchow2 = T.Compose(
    [
        T.Resize(size=(224,224), interpolation=InterpolationMode.BICUBIC, max_size=None, antialias=True),
        T.CenterCrop(size=(224, 224)),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD)
    ]
)

aug_virchow2 = T.Compose(
    [
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.3),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD)
    ]
)


basic_gpfm = T.Compose(
    [
        T.Resize(size=(224,224), interpolation=InterpolationMode.BICUBIC, max_size=None, antialias=True),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD)
    ]
)

aug_gpfm = T.Compose(
    [
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.3),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD)
    ]
)

basic_mstar = T.Compose(
    [
        T.Resize(size=(224,224)),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD)
    ]
)

aug_mstar = T.Compose(
    [
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.3),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD)
    ]
)

basic_conch = T.Compose(
    [
        T.Resize(size=(224,224), interpolation=InterpolationMode.BICUBIC, max_size=None, antialias=True),
        T.ToTensor(),
        T.Normalize(mean = CONCH_MEAN, std = CONCH_STD)
    ]
)

aug_conch = T.Compose(
    [
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.3),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean = CONCH_MEAN, std = CONCH_STD)
    ]
)

basic_phikon = T.Compose(
    [
        T.Resize(size=(224,224), interpolation=InterpolationMode.BICUBIC, max_size=None, antialias=True),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD)
    ]
)

aug_phikon = T.Compose(
    [
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.3),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(mean = UNI_MEAN, std = UNI_STD)
    ]
)