from domainbed.transforms import transforms as DBT

def set_transforms(data_type, model):

    if data_type == "train":
        if "Resnet" in model or "vit" in model:
            transforms = DBT.aug_img
        elif "Uni" in model:
            transforms = DBT.aug_uni
        elif "Biomed" in model:
            transforms = DBT.aug_biomed
        elif "RetCCL" in model:
            transforms = DBT.aug_retccl
        else:
            raise NotImplementedError
    
    elif data_type == "valid" or data_type == "test":
        if "Resnet" in model or "vit" in model:
            transforms = DBT.basic_img
        elif "Uni" in model:
            transforms = DBT.basic_uni
        elif "Biomed" in model:
            transforms = DBT.basic_biomed
        elif "RetCCL" in model:
            transforms = DBT.basic_retccl
        else:
            raise NotImplementedError

    else:
        raise ValueError(data_type)

    return transforms

__all__ = ['set_transforms']