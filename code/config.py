import argparse

from constants import IDX_TO_NAME_DICT

parser = argparse.ArgumentParser(description='PyTorch implementation of pre-training of graph neural networks')
parser.add_argument('--device', type=int, default=0,
                    help='which gpu to use if any (default: 0)')
parser.add_argument('--batch_size', type=int, default=128,
                    help='input batch size for training (default: 128)') 
parser.add_argument('--batch_size_eval', type=int, default=128,
                    help='input batch size for test (default: 128)')                     

parser.add_argument('--lr', type=float, default=0.00005,
                    help='learning rate (default: 0.001)')
parser.add_argument('--decay', type=float, default=0.002,
                    help='weight decay (default: 0.002)')

parser.add_argument('--emb_dim', type=int, default=1024,
                    help='embedding dimensions (default: 300)')
parser.add_argument('--dropout_ratio', type=float, default=0.5,
                    help='dropout ratio (default: 0.5)')

parser.add_argument('--dataset', type=str, default = 'HME_datatset', help='root directory of dataset. For now, only classification.')
parser.add_argument('--runseed', type=int, default=0, help = "Seed for minibatch selection, random initialization.")
parser.add_argument('--num_workers', type=int, default = 0, help='number of workers for dataset loading')


parser.add_argument('--layer_size', type=str, default='moderate',
                    help='size of bond(shared) layers(shallow, moderate, deep, task_relate), default "deep"')
# parser.add_argument('--task_names', type=str, default='JMJD2,KDM4E,LSD1,KDM4C,KDM5B,KDM5A,KDM2B,KDM5C,KDM4B,KDM2A,PHF8,JMJD3,JMJD4,LSD2',
#                     help='comma-separated protein names from protein_list.csv to train (e.g., "JMJD2,HDAC1")')
parser.add_argument('--task_names', type=str, default='',
                    help='comma-separated protein names from protein_list.csv to train (e.g., "JMJD2,HDAC1")')

args = parser.parse_args()

# there are 78 protein in HDM dataset
args.train_percent = 80
args.path_head = 'dataset/HME_dataset/split/'
args.epoch = 1000

if args.task_names:
    name_to_idx = {name: idx for idx, name in IDX_TO_NAME_DICT.items()}
    selected_names = [name.strip() for name in args.task_names.split(',') if name.strip()]
    unknown = [name for name in selected_names if name not in name_to_idx]
    if unknown:
        raise ValueError(f"Unknown protein names in --task_names: {unknown}")
    args.task_no = [name_to_idx[name] for name in selected_names]
else:
    args.task_no = list(range(78))

args.num_tasks = len(args.task_no)
