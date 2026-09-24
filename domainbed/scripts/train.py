# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import argparse
import collections
import json
import os
import random
import sys
import time
import uuid

import numpy as np
import PIL
import torch
import torchvision
import torch.utils.data

from domainbed import datasets
from domainbed import hparams_registry
from domainbed import algorithms
from domainbed.lib import misc
from domainbed.lib.fast_data_loader import InfiniteDataLoader, FastDataLoader

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Domain generalization')
    parser.add_argument('--data_dir', type=str)
    parser.add_argument('--dataset', type=str, default="RotatedMNIST")
    parser.add_argument('--algorithm', type=str, default="ERM")
    parser.add_argument('--task', type=str, default="domain_generalization",
        choices=["domain_generalization", "domain_adaptation"])
    parser.add_argument('--hparams', type=str,
        help='JSON-serialized hparams dict')
    parser.add_argument('--hparams_seed', type=int, default=0,
        help='Seed for random hparams (0 means "default hparams")')
    parser.add_argument('--trial_seed', type=int, default=0,
        help='Trial number (used for seeding split_dataset and '
        'random_hparams).')
    parser.add_argument('--seed', type=int, default=0,
        help='Seed for everything else')
    parser.add_argument('--steps', type=int, default=None,
        help='Number of steps. Default is dataset-dependent.')
    parser.add_argument('--checkpoint_freq', type=int, default=None,
        help='Checkpoint every N steps. Default is dataset-dependent.')
    parser.add_argument('--test_envs', type=int, nargs='+', default=[0])
    parser.add_argument('--output_dir', type=str, default="train_output")
    parser.add_argument('--holdout_fraction', type=float, default=0.0)
    parser.add_argument('--uda_holdout_fraction', type=float, default=0,
        help="For domain adaptation, % of test to use unlabeled for training.")
    parser.add_argument('--skip_model_save', action='store_true')
    parser.add_argument('--save_model_every_checkpoint', action='store_true')
    parser.add_argument('--es_val', type=int, default=-1)
    parser.add_argument('--checkpoint_path', type=str)
    parser.add_argument('--model', type=str)
    parser.add_argument('--full_test_data', action='store_true')
    args = parser.parse_args()

    # If we ever want to implement checkpointing, just persist these values
    # every once in a while, and then load them from disk here.
    start_step = 0
    algorithm_dict = None

    os.makedirs(args.output_dir, exist_ok=True)
    sys.stdout = misc.Tee(os.path.join(args.output_dir, 'out.txt'))
    sys.stderr = misc.Tee(os.path.join(args.output_dir, 'err.txt'))

    print("Environment:")
    print("\tPython: {}".format(sys.version.split(" ")[0]))
    print("\tPyTorch: {}".format(torch.__version__))
    print("\tTorchvision: {}".format(torchvision.__version__))
    print("\tCUDA: {}".format(torch.version.cuda))
    print("\tCUDNN: {}".format(torch.backends.cudnn.version()))
    print("\tNumPy: {}".format(np.__version__))
    print("\tPIL: {}".format(PIL.__version__))

    print('Args:')
    for k, v in sorted(vars(args).items()):
        print('\t{}: {}'.format(k, v))

    if args.hparams_seed == 0:
        hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
    else:
        hparams = hparams_registry.random_hparams(args.algorithm, args.dataset,
            misc.seed_hash(args.hparams_seed, args.trial_seed))
    if args.hparams:
        if os.path.exists(args.hparams):
            with open(args.hparams, 'r') as file:
                hparams.update(json.load(file))

    # The arguments below override values in the hparams configuration. If
    # you provide a .json file via --hparams specifying the model and/or
    # path, omit these arguments when running the script.

    # Load custom model (overrides hparams configuration)
    if args.model:
        hparams.update({"custom_net":args.model})
    # Load pre-trained weights from checkpoint path if provided (overrides
    # hparams configuration).
    if args.checkpoint_path:
        hparams.update({"checkpoint_path":args.checkpoint_path})

    print('HParams:')
    for k, v in sorted(hparams.items()):
        print('\t{}: {}'.format(k, v))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if args.dataset in vars(datasets):
        dataset = vars(datasets)[args.dataset](args.data_dir,
            args.test_envs, hparams)
    else:
        raise NotImplementedError

    # Split each env into an 'in-split' and an 'out-split'. We'll train on
    # each in-split except the test envs, and evaluate on all splits.

    # To allow unsupervised domain adaptation experiments, we split each test
    # env into 'in-split', 'uda-split' and 'out-split'. The 'in-split' is used
    # by collect_results.py to compute classification accuracies.  The
    # 'out-split' is used by the Oracle model selectino method. The unlabeled
    # samples in 'uda-split' are passed to the algorithm at training time if
    # args.task == "domain_adaptation". If we are interested in comparing
    # domain generalization and domain adaptation results, then domain
    # generalization algorithms should create the same 'uda-splits', which will
    # be discared at training.
    in_splits = []
    out_splits = []
    uda_splits = []
    for env_i, env in enumerate(dataset):
        uda = []

        """if env_i in args.test_envs and args.full_test_data:
            _, in_ = misc.split_dataset(env,
                0,
                misc.seed_hash(args.trial_seed, env_i))
            out = in_
        else:
            out, in_ = misc.split_dataset(env,
            int(len(env)*args.holdout_fraction),
            misc.seed_hash(args.trial_seed, env_i))"""

        out, in_ = misc.split_dataset(env,
            int(len(env)*args.holdout_fraction),
            misc.seed_hash(args.trial_seed, env_i))

        if env_i in args.test_envs:
            uda, in_ = misc.split_dataset(in_,
                int(len(in_)*args.uda_holdout_fraction),
                misc.seed_hash(args.trial_seed, env_i))

        if hparams['class_balanced']:
            in_weights = misc.make_weights_for_balanced_classes(in_)
            out_weights = misc.make_weights_for_balanced_classes(out)
            if uda is not None:
                uda_weights = misc.make_weights_for_balanced_classes(uda)
        else:
            in_weights, out_weights, uda_weights = None, None, None
        in_splits.append((in_, in_weights))
        out_splits.append((out, out_weights))
        if len(uda):
            uda_splits.append((uda, uda_weights))
    
    print('Test_envs:')
    for i, (env, env_weights) in enumerate(in_splits):
        if i in args.test_envs:
            env_root = env.underlying_dataset.underlying_dataset.root
            env_name = env_root.split('/')[-1]
            env_classes = env.underlying_dataset.underlying_dataset.class_to_idx
            print(f"\t{env_name} at {env_root}")
            print(f"\tClasses: {env_classes}")

    if args.task == "domain_adaptation" and len(uda_splits) == 0:
        raise ValueError("Not enough unlabeled samples for domain adaptation.")

    train_loaders = [InfiniteDataLoader(
        dataset=env,
        weights=env_weights,
        batch_size=hparams['batch_size'],
        num_workers=dataset.N_WORKERS)
        for i, (env, env_weights) in enumerate(in_splits)
        if i not in args.test_envs]

    uda_loaders = [InfiniteDataLoader(
        dataset=env,
        weights=env_weights,
        batch_size=hparams['batch_size'],
        num_workers=dataset.N_WORKERS)
        for i, (env, env_weights) in enumerate(uda_splits)]

    """eval_loaders = [FastDataLoader(
        dataset=env,
        batch_size=64,
        num_workers=dataset.N_WORKERS)
        for env, _ in (in_splits + out_splits + uda_splits)]"""
    eval_loaders = [FastDataLoader( 
        dataset=env, 
        batch_size=64, 
        num_workers=dataset.N_WORKERS) 
        for env, _ in (in_splits + out_splits + uda_splits)
        if len(env) > 0]
    eval_weights = [None for _, weights in (in_splits + out_splits + uda_splits)]
    eval_loader_names = ['env{}_in'.format(i)
        for i in range(len(in_splits))]
    eval_loader_names += ['env{}_out'.format(i)
        for i in range(len(out_splits))]
    eval_loader_names += ['env{}_uda'.format(i)
        for i in range(len(uda_splits))]

    algorithm_class = algorithms.get_algorithm_class(args.algorithm)
    algorithm = algorithm_class(dataset.input_shape, dataset.num_classes, len(dataset) - len(args.test_envs), hparams)

    if algorithm_dict is not None:
        algorithm.load_state_dict(algorithm_dict)

    algorithm.to(device)

    total = sum(p.numel() for p in algorithm.network.parameters())
    trainable = sum(p.numel() for p in algorithm.network.parameters() if p.requires_grad)
    print(f"# of params = {total}")
    print(f"# of trainable params = {trainable}")

    train_minibatches_iterator = zip(*train_loaders)
    uda_minibatches_iterator = zip(*uda_loaders)
    checkpoint_vals = collections.defaultdict(lambda: [])

    steps_per_epoch = min([len(env)/hparams['batch_size'] for env,_ in in_splits])

    n_steps = args.steps or dataset.N_STEPS
    checkpoint_freq = args.checkpoint_freq or dataset.CHECKPOINT_FREQ

    def save_checkpoint(filename):
        if args.skip_model_save:
            return
        save_dict = {
            "args": vars(args),
            "model_input_shape": dataset.input_shape,
            "model_num_classes": dataset.num_classes,
            "model_num_domains": len(dataset) - len(args.test_envs),
            "model_hparams": hparams,
            "model_dict": algorithm.state_dict()
        }
        torch.save(save_dict, os.path.join(args.output_dir, filename))


    last_results_keys = None
    best_loss = 10000
    es_count = 0
    for step in range(start_step, n_steps):
        step_start_time = time.time()
        minibatches_device = [(x.to(device), y.to(device))
            for x,y in next(train_minibatches_iterator)]
        if args.task == "domain_adaptation":
            uda_device = [x.to(device)
                for x,_ in next(uda_minibatches_iterator)]
        else:
            uda_device = None
        step_vals = algorithm.update(minibatches_device, uda_device)
        checkpoint_vals['step_time'].append(time.time() - step_start_time)

        for key, val in step_vals.items():
            checkpoint_vals[key].append(val)

        if (step % checkpoint_freq == 0) or (step == n_steps - 1):
            eval_start_time = time.time()
            results = {
                'step': step,
                'epoch': step / steps_per_epoch,
            }
            summaries = results.copy()

            for key, val in checkpoint_vals.items():
                results[key] = np.mean(val)

            evals = zip(eval_loader_names, eval_loaders, eval_weights)
            train_out = collections.defaultdict(list)
            bacc_out = collections.defaultdict(list)
            f1_out = collections.defaultdict(list)
            auroc_out = collections.defaultdict(list)
            results_per_domain = {}

            split_metrics = {
                'in': collections.defaultdict(list),
                'out': collections.defaultdict(list),
            }

            for name, loader, weights in evals:
                # get evaluation results (probs, preds, labels, weights) for metric computation
                domain_results = misc.get_predictions(algorithm, loader, weights, device)
                results_per_domain[name] = {k:v.tolist() for k,v in domain_results.items()}

                metrics = {
                    'acc': misc.accuracy(algorithm, loader, weights, device),
                    'bacc': misc.balanced_accuracy(domain_results),
                    'f1': misc.macro_f1(domain_results),
                    'f1_pos0': misc.binary_f1(domain_results, positive_class=0),
                    'f1_pos1': misc.binary_f1(domain_results, positive_class=1),
                    'auroc': misc.auroc(domain_results),
                    'loss': misc.mean_loss(domain_results),
                    'sensitivity': misc.sensitivity(domain_results),
                    'specificity': misc.specificity(domain_results),
                    'macro_sensitivity': misc.macro_sensitivity(domain_results),
                    'macro_specificity': misc.macro_specificity(domain_results),
                }

                for metric_name, value in metrics.items():
                    results[f'{name}_{metric_name}'] = value

                check_test = any(str(i) in name for i in args.test_envs)
                if not check_test:
                    for split in ('in', 'out'):
                        if split in name:
                            for metric_name, value in metrics.items():
                                if metric_name not in ('sensitivity', 'specificity'):
                                    split_metrics[split][metric_name].append(value)

            for split, metrics in split_metrics.items():
                for metric_name, values in metrics.items():
                    key = f'{metric_name}_{split}'
                    summaries[key] = np.mean(values) if values else float('nan')

            results['mem_gb'] = torch.cuda.max_memory_allocated() / (1024.*1024.*1024.)
            results['eval_time'] = time.time() - eval_start_time

            # results_keys = sorted(list(results.keys()) + ['train_out'])
            # results.update(summaries)
            results_keys = summaries.keys()
            if results_keys != last_results_keys:
                misc.print_row(results_keys, colwidth=12)
                last_results_keys = results_keys
            misc.print_row([summaries[key] for key in results_keys],
                colwidth=12)

            results.update({
                'hparams': hparams,
                'args': vars(args)
            })

            epochs_path = os.path.join(args.output_dir, 'results.jsonl')
            with open(epochs_path, 'a') as f:
                f.write(json.dumps(results, sort_keys=True) + "\n")

            epochs_path = os.path.join(args.output_dir, 'outputs.jsonl')
            with open(epochs_path, 'a') as f:
                f.write(json.dumps(results_per_domain, sort_keys=True) + "\n")

            algorithm_dict = algorithm.state_dict()
            start_step = step + 1
            checkpoint_vals = collections.defaultdict(lambda: [])

            if args.save_model_every_checkpoint:
                save_checkpoint(f'model_step{step}.pkl')

            # model registration
            if summaries["loss_in"] < best_loss:
                best_loss = summaries["loss_in"]
                #save_checkpoint('model.pkl') if not args.save_model_every_checkpoint else None

    """if args.es_val <= 0:
        save_checkpoint('model.pkl')"""

    with open(os.path.join(args.output_dir, 'done'), 'w') as f:
        f.write('done')
