import torch.optim as optim
import time
import torch
import torch.nn.functional as F
import os
import numpy as np
from losses import consistency_loss


def _classification_metrics(pred_list, label_list):
    prediction = np.concatenate(pred_list)
    target = np.concatenate(label_list)
    n_classes = int(max(prediction.max(), target.max()) + 1)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for true_label, pred_label in zip(target, prediction):
        cm[int(true_label), int(pred_label)] += 1

    total = cm.sum()
    oa = 100.0 * np.trace(cm) / max(total, 1)
    per_class_total = cm.sum(axis=1)
    valid = per_class_total > 0
    aa = 100.0 * np.mean(np.diag(cm)[valid] / per_class_total[valid]) if valid.any() else 0.0

    pe = np.sum(cm.sum(axis=0) * cm.sum(axis=1)) / max(float(total * total), 1.0)
    po = np.trace(cm) / max(float(total), 1.0)
    kappa = 100.0 * (po - pe) / (1.0 - pe) if pe < 1.0 else 0.0
    return oa, aa, kappa


def train(args, epoch, train_loader, len_src_dataset, device, model, **kwargs):
    # learning_rate = args.lr / math.pow((1 + 10 * (epoch - 1) / num_epoch), 0.75)
    learning_rate = args.lr
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    correct_sample_num = 0
    one_epoch_time = 0
    model.train()

    for i, (data, label) in enumerate(train_loader):
        start_time = time.time()
        data, label = data.to(device), label.to(device)
        label = label - 1

        optimizer.zero_grad()
        if getattr(args, "consistency_weight", 0.0) > 0 and hasattr(model, "forward_consistency"):
            label_src_pred, feature, aux, logits_aug, feature_aug, aux_aug = model.forward_consistency(data)
            cls_loss = F.nll_loss(F.log_softmax(label_src_pred, dim=1), label.long())
            reg_loss = consistency_loss(
                label_src_pred,
                logits_aug=logits_aug,
                features=feature,
                features_aug=feature_aug,
                relation=aux.get("relation"),
                relation_aug=aux_aug.get("relation"),
                logit_weight=getattr(args, "logit_consistency_weight", 0.2),
                feature_weight=getattr(args, "feature_consistency_weight", 0.1),
                relation_weight=getattr(args, "relation_consistency_weight", 0.05),
            )
            loss = cls_loss if reg_loss is None else cls_loss + args.consistency_weight * reg_loss
        else:
            label_src_pred, _ = model(data)
            loss = F.nll_loss(F.log_softmax(label_src_pred, dim=1), label.long())
        loss.backward()
        optimizer.step()

        one_batch_time = time.time() - start_time
        one_epoch_time += one_batch_time

        pred = label_src_pred.data.max(1)[1]
        correct_sample_num += pred.eq(label.data.view_as(pred)).cpu().sum()
        if (i + 1) % args.log_interval == 0:
            logs1 = 'Train Epoch: {} [current samples:{}/{} ({:.0f}%)]\n'.format(epoch, i*args.batch_size+len(label), len_src_dataset,
                                                                 100. * (i + 1) / len(train_loader))
            logs2 = 'loss: {:.6f}\n'.format(loss.item())
            print(logs1, end='')
            print(logs2, end='')

    accuracy = correct_sample_num / len_src_dataset
    logs3 = '[epoch: {:4}]  Train Accuracy: {:.4f} | epoch time:{}\n'.format(epoch, accuracy, one_epoch_time)
    print(logs3, end='')

    return model, accuracy


def test(model, test_loader, device, task_logit_dir):
    model.eval()
    loss = 0
    correct_sample_num = 0
    pred_list, label_list = [], []
    with torch.no_grad():
        for data, label in test_loader:
            data, label = data.to(device), label.to(device)
            label = label - 1

            label_predict, _ = model(data)

            pred = label_predict.data.max(1)[1]
            pred_list.append(pred.cpu().numpy())
            label_list.append(label.cpu().numpy())
            loss += F.nll_loss(F.log_softmax(label_predict, dim=1), label.long()).item()

            correct_sample_num += pred.eq(label.data.view_as(pred)).cpu().sum()
        loss /= len(test_loader)
        accuracy, aa, kappa = _classification_metrics(pred_list, label_list)
        logs = 'test loss of one batch: {:.4f}, test Accuracy: {}/{} ({:.2f}%), AA: {:.2f}%, Kappa: {:.2f}%\n'.format(
            loss,
            correct_sample_num,
            len(test_loader.dataset),
            accuracy,
            aa,
            kappa,
        )
        print(logs, end='')
        with open(os.path.join(task_logit_dir, 'log_accuracy.txt'), 'a') as file:
            file.write(logs)
    return accuracy, aa, kappa, pred_list, label_list
