import argparse
from datetime import datetime
import torch.utils.data as data

from datasets_operations import *
from utils import *

from train_test import *
from sklearn.metrics import classification_report
import numpy as np
import torch
import os
from UGRNet import UGRNet
import time
from scipy.io import savemat

try:
    from thop import profile
except ImportError:
    profile = None

datasets_file = {
    'PU': ['paviaU.mat', 'paviaU_7gt.mat'],
    'PC': ['paviaC.mat', 'paviaC_7gt.mat'],
    'D': ['Dioni.mat', 'Dioni_gt_out68.mat'],
    'L': ['Loukia.mat', 'Loukia_gt_out68.mat'],
    'H13': ['Houston13.mat', 'Houston13_7gt.mat'],
    'H18': ['Houston18.mat', 'Houston18_7gt.mat'],
    # 'HC':['WHU_Hi_HanChuan.mat','WHU_Hi_HanChuan_gt.mat'],
    # 'HH':['WHU_Hi_HongHu.mat','WHU_Hi_HongHu_gt.mat']
}


parser = argparse.ArgumentParser(description='UGRNet training and evaluation')
parser.add_argument('--save_path', type=str, default="results",
                    help='the path to save the model')
parser.add_argument('--data_path', type=str, default=r'datasets/',
                    help='the path to load the data')
parser.add_argument('--model_results', type=str, default=r"UGRNet/",
                    help='the path to save the model')
parser.add_argument('--model_name', type=str, default="UGRNet", choices=["UGRNet"],
                    help='model architecture')

parser.add_argument('--pretrained_model_path', type=str, default=None,
                    help='If there is a pre-trained model, this is set to its path')
parser.add_argument('--cuda', type=int, default=0,
                    help="Specify CUDA device (defaults to -1, which learns on CPU)")  # CPU:-1 || GPU:0

# parser.add_argument('--dataset_name', type=str, default='Houston',
#                     help='Task dataset name')
# source_data, source_label = datasets_file['H13']
# target_data, target_label = datasets_file['H18']

# parser.add_argument('--dataset_name', type=str, default='Pavia',
#                     help='Task dataset name')
# source_data, source_label = datasets_file['PU']
# target_data, target_label = datasets_file['PC']

parser.add_argument('--dataset_name', type=str, default='Hyrank',
                    help='Task dataset name')
source_data, source_label = datasets_file['D']
target_data, target_label = datasets_file['L']

# parser.add_argument('--dataset_name', type=str, default='Wuhan',
#                     help='Task dataset name')
# source_data, source_label = datasets_file['HH']
# target_data, target_label = datasets_file['HC']

parser.add_argument('--source_data', type=str, default=source_data,
                    help='the name of the source data file')
parser.add_argument('--source_label', type=str, default=source_label,
                    help='the name of the source label file')
parser.add_argument('--target_data', type=str, default=target_data,
                    help='the name of the test data file')
parser.add_argument('--target_label', type=str, default=target_label,
                    help='the name of the test label file')

parser.add_argument('--patch_size', type=int, default=12, help="Size of the spatial neighbourhood (optional, if "
                    "absent will be set by the model)")
parser.add_argument('--lr', type=float, default=1e-2, help="Learning rate, set by the model if not specified.")
parser.add_argument('--batch_size', type=int, default=256,
                    help="Batch size (optional, if absent will be set by the model")
parser.add_argument('--seed', type=int, default=555, metavar='S',
                    help='random seed ')

parser.add_argument('--log_interval', type=int, default=4, metavar='N',
                    help='how many batches to wait before logging training status')
parser.add_argument('--num_epoch', type=int, default=300,
                    help='the number of epoch')
parser.add_argument('--early_stop_patience', type=int, default=20,
                    help='stop training after this many epochs without target OA improvement; <=0 disables early stopping')
parser.add_argument('--num_trials', type=int, default=1,
                    help='the number of epoch')
parser.add_argument('--training_sample_ratio', type=float, default=0.8,
                    help='training sample ratio')
parser.add_argument('--re_ratio', type=int, default=3,
                    help='multiple of of data augmentation')
parser.add_argument('--consistency_weight', type=float, default=1.0,
                    help='weight for source perturbation consistency regularization')
parser.add_argument('--logit_consistency_weight', type=float, default=0.2,
                    help='logit term inside consistency regularization')
parser.add_argument('--feature_consistency_weight', type=float, default=0.1,
                    help='feature term inside consistency regularization')
parser.add_argument('--relation_consistency_weight', type=float, default=0.05,
                    help='token relation term inside consistency regularization')
parser.add_argument('--use_lcc', type=int, default=1,
                    help='use Local Contrast Calibrator branch in UGRNet: 1 or 0')
parser.add_argument('--relation_prior', type=str, default="ugr", choices=["none", "fixed", "learnable", "ugr"],
                    help='relation prior design for UGRNet')
parser.add_argument('--topology_max_scale', type=float, default=0.2,
                    help='maximum topology prior injection strength for UGRNet')
parser.add_argument('--graph_depth', type=int, default=2,
                    help='number of UGR relation layers')
parser.add_argument('--band_groups', type=int, default=16,
                    help='number of adaptive spectral groups in SGE')
parser.add_argument('--stem_ch', type=int, default=8,
                    help='stem channel width for UGRNet')
parser.add_argument('--stage_ch', type=int, default=24,
                    help='local calibration stage channel width for UGRNet')
parser.add_argument('--token_dim', type=int, default=24,
                    help='token feature dimension for UGRNet')
parser.add_argument('--relation_dim', type=int, default=8,
                    help='query/key relation dimension for UGRNet')
parser.add_argument('--perturb_scale_range', type=float, default=0.1,
                    help='spectral multiplicative perturbation range in consistency branch')
parser.add_argument('--perturb_noise_std', type=float, default=0.02,
                    help='additive Gaussian noise std in consistency branch')

# Data augmentation parameters
group_da = parser.add_argument_group('Data augmentation')
group_da.add_argument('--flip_augmentation', action='store_true', default=True,
                      help="Random flips (if patch_size > 1)")
group_da.add_argument('--radiation_augmentation', action='store_true', default=True,
                      help="Random radiation noise (illumination)")
group_da.add_argument('--mixture_augmentation', action='store_true', default=False,
                      help="Random mixes between spectra")


args = parser.parse_args()
DEVICE = get_device(args.cuda)


def profile_model(model, num_bands, patch_size, device):
    """Return parameter count and THOP MAC/FLOP estimates for one input patch."""
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if profile is None:
        return total_params, None

    was_training = model.training
    model.eval()
    dummy = torch.randn(1, num_bands, patch_size, patch_size, device=device)
    with torch.no_grad():
        macs, _ = profile(model, inputs=(dummy,), verbose=False)
    if was_training:
        model.train()
    return total_params, float(macs)

def save_prediction_as_mat(predict_list, test_dataset, original_target_shape, filename):
    """Save target predictions as a MATLAB map using original image coordinates."""
    all_predictions = np.concatenate(predict_list)
    prediction_map = np.zeros(original_target_shape, dtype=np.uint8)
    test_indices = test_dataset.indices
    r = test_dataset.patch_size // 2

    for i, (x, y) in enumerate(test_indices):
        if i >= len(all_predictions):
            break
        orig_x = x - r
        orig_y = y - r
        if 0 <= orig_x < original_target_shape[0] and 0 <= orig_y < original_target_shape[1]:
            prediction_map[orig_x, orig_y] = all_predictions[i] + 1

    savemat(filename, {'map': prediction_map})
    print(f"Prediction map saved to {filename}")
    return prediction_map

if __name__ == '__main__':
    seed_worker(args.seed)  # args.seed

    source_hsi, source_gt, target_hsi, target_gt, ignored_labels = get_dataset(args)

    num_classes = int(source_gt.max())
    N_BANDS = source_hsi.shape[-1]
    hyperparams = vars(args)
    hyperparams.update({'n_classes': num_classes, 'n_bands': N_BANDS, 'ignored_labels': ignored_labels,
                        'device': DEVICE, 'center_pixel': False, 'supervision': 'full', 'seed': args.seed})

    r = int(hyperparams['patch_size'] / 2)

    source_hsi = np.pad(source_hsi, ((r, r), (r, r), (0, 0)), 'symmetric')
    target_hsi = np.pad(target_hsi, ((r, r), (r, r), (0, 0)), 'symmetric')

    source_gt = np.pad(source_gt, ((r, r), (r, r)), 'constant', constant_values=(0, 0))
    target_gt = np.pad(target_gt, ((r, r), (r, r)), 'constant', constant_values=(0, 0))

    train_gt_src, _, _, _ = sample_gt(source_gt, args.training_sample_ratio, mode='random')
    test_gt_tar, _, _, _ = sample_gt(target_gt, 1, mode='random')
    source_hsi_re, train_gt_src_re = source_hsi, train_gt_src

    for i in range(args.re_ratio - 1):
        source_hsi_re = np.concatenate((source_hsi_re, source_hsi))
        train_gt_src_re = np.concatenate(
            (train_gt_src_re, train_gt_src))

    train_dataset = HyperX(source_hsi_re, train_gt_src_re, **hyperparams)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = data.DataLoader(train_dataset,
                                   batch_size=hyperparams['batch_size'],
                                   pin_memory=True,
                                   worker_init_fn=seed_worker,
                                   generator=g,
                                   shuffle=True,
                                   drop_last=True)
    test_dataset = HyperX(target_hsi, test_gt_tar, **hyperparams)
    test_loader = data.DataLoader(test_dataset,
                                  pin_memory=True,
                                  # worker_init_fn=seed_worker,
                                  # generator=g,
                                  batch_size=hyperparams['batch_size'],
                                  drop_last=False)
    len_src_dataset = len(train_loader.dataset)
    len_tar_dataset = len(test_loader.dataset)

    hyperparams.update({'Number of training set samples': len_src_dataset, 'Number of testing set samples': len_tar_dataset})

    model = UGRNet(
        num_classes,
        N_BANDS,
        hyperparams['patch_size'],
        stem_ch=args.stem_ch,
        stage=args.stage_ch,
        tf_dim=args.token_dim,
        band_groups=args.band_groups,
        relation_dim=args.relation_dim,
        graph_depth=args.graph_depth,
        use_lcc=bool(args.use_lcc),
        relation_prior=args.relation_prior,
        topology_max_scale=args.topology_max_scale,
        perturb_scale_range=args.perturb_scale_range,
        perturb_noise_std=args.perturb_noise_std,
    ).to(DEVICE)
    model_dict = model.state_dict()
    if args.pretrained_model_path and os.path.exists(args.pretrained_model_path):
        pretrained_dict = torch.load(args.pretrained_model_path, map_location=DEVICE).state_dict()
        model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    total_trainable_params, macs = profile_model(model, N_BANDS, hyperparams['patch_size'], DEVICE)
    compute_lines = [f'{total_trainable_params / 1024:.2f}K training parameters.']
    if macs is None:
        compute_lines.append('FLOPs/MACs: unavailable because thop is not installed.')
    else:
        compute_lines.append(f'MACs: {macs / 1e6:.2f}M')
        compute_lines.append(f'FLOPs: {2.0 * macs / 1e6:.2f}M')
    print('\n'.join(compute_lines))
    root_path = os.path.join(args.save_path)
    now_time = datetime.now()
    time_str = datetime.strftime(now_time, '%m-%d_%H-%M-%S')
    task_logit_dir = os.path.join(root_path, args.dataset_name, args.model_results, time_str)
    if not os.path.exists(task_logit_dir):
        os.makedirs(task_logit_dir)
    with open(os.path.join(task_logit_dir, 'hyperparams.txt'), 'a') as file:
        for k, v in hyperparams.items():
            print(f'{k}:{v}')
            file.write(f'{k}:{v}\n')
        file.write('\n'.join(compute_lines) + '\n')

    max_acc = 0
    epochs_without_improvement = 0
    epoch_times = []
    test_accuracy,aa,Kappa,predict_list, label_list = test(model, test_loader, DEVICE, task_logit_dir)
    for epoch in range(1, args.num_epoch + 1):
        epoch_start_time = time.time()
        model, _ = train(args, epoch, train_loader, len_src_dataset, DEVICE, model)
        epoch_end_time = time.time()
        test_accuracy, aa, Kappa, predict_list, label_list = test(model, test_loader, DEVICE, task_logit_dir)
        epoch_duration = epoch_end_time - epoch_start_time
        epoch_times.append(epoch_duration)
        if test_accuracy > max_acc:
            max_acc = test_accuracy
            epochs_without_improvement = 0
            predict_all = np.concatenate(predict_list)
            label_all = np.concatenate(label_list)

            logs_report = classification_report(label_all, predict_all,
                                                target_names=[str(i) for i in range(1, num_classes + 1)],digits=4)
            print(logs_report)

            logs_max = f'max accuracy: {max_acc:.2f}%, AA: {aa:.2f}%, Kappa: {Kappa:.2f}%\n{logs_report}\n'
            print(logs_max, end='')

            with open(os.path.join(task_logit_dir, 'log_accuracy.txt'), 'a') as file:
                file.write(logs_max)
                file.write(f'model_epoch{epoch}_acc{test_accuracy}_AA{aa}_Kappa{Kappa}\n')

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'test_accuracy': test_accuracy,
                'AA': aa,
                'Kappa': Kappa
            }, os.path.join(task_logit_dir, f'best_model_epoch.pt'))
            original_target_shape = (target_gt.shape[0] - 2*r, target_gt.shape[1] - 2*r)
            mat_filename = os.path.join(task_logit_dir, f'prediction_map.mat')
            prediction_map = save_prediction_as_mat(predict_list, test_dataset, original_target_shape, mat_filename)

        else:
            epochs_without_improvement += 1
            logs_acc = f'Test result decline, present accuracy: {test_accuracy:.2f}% | max accuracy: {max_acc:.2f}%\n'
            print(logs_acc)
            if args.early_stop_patience > 0 and epochs_without_improvement >= args.early_stop_patience:
                early_stop_log = (
                    f'Early stopping triggered at epoch {epoch}: '
                    f'no target OA improvement for {epochs_without_improvement} consecutive epochs '
                    f'(patience={args.early_stop_patience}, best OA={max_acc:.2f}%).\n'
                )
                print(early_stop_log, end='')
                with open(os.path.join(task_logit_dir, 'log_accuracy.txt'), 'a') as file:
                    file.write(early_stop_log)
                break

    avg_epoch_time = sum(epoch_times) / max(len(epoch_times), 1)
    total_training_time = sum(epoch_times)
    time_stats = f'\nTraining time statistics:\n' \
                    f'Total epochs: {len(epoch_times)}\n' \
                    f'Total training time: {total_training_time:.2f} seconds\n' \
                    f'Average time per epoch: {avg_epoch_time:.2f} seconds\n'
    with open(os.path.join(task_logit_dir, 'log_accuracy.txt'), 'a') as file:
            file.write(time_stats)
