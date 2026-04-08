import argparse
import os

import numpy as np
import torch

from config_utils import load_config
from dataloader import TcnDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Export TCN sample to float32 bin files for C++ RKNN demo.")
    parser.add_argument("--config_path", type=str, default="configs.default_config", help="Config module path.")
    parser.add_argument("--data_dir", type=str, default="../data", help="Dataset root directory.")
    parser.add_argument("--seq_len", type=int, default=300, help="Export sequence length T.")
    parser.add_argument("--trial_index", type=int, default=0, help="Trial index in dataset.")
    parser.add_argument("--output_dir", type=str, default="../model", help="Output directory for *.bin files.")
    parser.add_argument("--input_name", type=str, default="input_f32.bin", help="Input bin filename.")
    parser.add_argument("--label_name", type=str, default="label_f32.bin", help="Label bin filename.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config_path)
    config.data_dir = args.data_dir

    data_dir = os.path.abspath(config.data_dir)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"data_dir not found: {data_dir}")

    input_names = [name.replace("*", config.side) for name in config.input_names]
    label_names = [name.replace("*", config.side) for name in config.label_names]

    dataset = TcnDataset(
        data_dir=config.data_dir,
        input_names=input_names,
        label_names=label_names,
        side=config.side,
        participant_masses=config.participant_masses,
        device=torch.device("cpu"),
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No samples found under: {data_dir}")

    if args.trial_index < 0 or args.trial_index >= len(dataset):
        raise IndexError(f"trial_index out of range: {args.trial_index}, dataset size: {len(dataset)}")

    x, y, lengths = dataset[:]
    seq_len = args.seq_len
    idx = args.trial_index
    trial_len = int(lengths[idx])
    if seq_len > trial_len:
        print(f"[WARN] seq_len({seq_len}) > trial_len({trial_len}), using trial_len.")
        seq_len = trial_len

    inp = x[idx : idx + 1, :, :seq_len].detach().cpu().numpy().astype(np.float32)
    lab = y[idx : idx + 1, :, :seq_len].detach().cpu().numpy().astype(np.float32)

    os.makedirs(args.output_dir, exist_ok=True)
    input_path = os.path.join(args.output_dir, args.input_name)
    label_path = os.path.join(args.output_dir, args.label_name)

    inp.tofile(input_path)
    lab.tofile(label_path)

    trial_names = dataset.get_trial_names()
    trial_name = trial_names[idx] if idx < len(trial_names) else str(idx)

    print(f"Export done.")
    print(f"  trial_index: {idx}")
    print(f"  trial_name: {trial_name}")
    print(f"  input shape: {inp.shape}, file: {os.path.abspath(input_path)}")
    print(f"  label shape: {lab.shape}, file: {os.path.abspath(label_path)}")
    print(f"  input float count: {inp.size}")
    print(f"  label float count: {lab.size}")


if __name__ == "__main__":
    main()
