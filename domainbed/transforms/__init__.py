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
        elif "Virchow2" in model:
            transforms = DBT.aug_virchow2
        elif "GPFM" in model:
            transforms = DBT.aug_gpfm
        elif "mSTAR" in model:
            transforms = DBT.aug_mstar
        elif "Conch" in model:
            transforms = DBT.aug_conch
        elif "Phikon" in model:
            transforms = DBT.aug_phikon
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
        elif "Virchow2" in model:
            transforms = DBT.basic_virchow2
        elif "GPFM" in model:
            transforms = DBT.basic_gpfm
        elif "mSTAR" in model:
            transforms = DBT.basic_mstar
        elif "Conch" in model:
            transforms = DBT.basic_conch
        elif "Phikon" in model:
            transforms = DBT.basic_phikon
        else:
            raise NotImplementedError

    else:
        raise ValueError(data_type)

    return transforms

__all__ = ['set_transforms']