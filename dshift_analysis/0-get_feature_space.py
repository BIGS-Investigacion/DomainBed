import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms as T
import os
import argparse

from dshift_analysis.tools.custom_transforms import Transform_Dict
import dshift_analysis.tools.custom_models as custom_models

import PIL.PngImagePlugin
PIL.PngImagePlugin.MAX_TEXT_CHUNK = 4 * 1024 * 1024

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--data_dir', type=str)
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--model', type=str)
    parser.add_argument('--checkpoint_path', default="/home/jesferrom/pytorch-models/conch_chkpt.bin", type=str)
    parser.add_argument('--output_dir', default="dshift_analysis/features", type=str)
    args = parser.parse_args()

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    data_dir = args.data_dir + '/' + args.dataset

    all_domains = [i for i in os.scandir(data_dir) if i.is_dir()]
    all_domains = sorted(all_domains, key=lambda x: x.name)
    dataloaders = {f'env_{i}':() for i in range(len(all_domains))}

    print(f"Dataset: {args.dataset}")
    print(f'Domains Found: {[d.name for d in all_domains]}')

    for idx, domain in enumerate(all_domains):

        cur_dataset = ImageFolder(domain, transform=Transform_Dict[args.model])
        cur_dataloader = DataLoader(cur_dataset, batch_size=64, shuffle=False)

        dataloaders[f'env_{idx}'] = (domain.name, cur_dataset, cur_dataloader)

    model = vars(custom_models)[args.model](args.checkpoint_path) if vars(custom_models)[args.model].require_checkpoint else vars(custom_models)[args.model]()
    model.to(device)
    feature_path = os.path.join(args.output_dir, args.model, args.dataset)

    for env, (name, _, loader) in dataloaders.items():

        features_list = []
        labels_list = []

        for x,y in loader:
            x = x.to(device)
            with torch.no_grad():
                out = model(x)

            features_list.append(out.detach().cpu())
            labels_list.append(y)

        features = torch.cat(features_list)
        labels = torch.cat(labels_list)
        
        data = {
            "parent":args.dataset,
            "name":name,
            "features": features,
            "labels": labels,
            "domain": env
            }
        
        save_dir = os.path.join(feature_path, f"{env}_{name}.pt")
        os.makedirs(feature_path, exist_ok=True)
        torch.save(data, save_dir)
