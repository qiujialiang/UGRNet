import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeConsistencyLoss(nn.Module):
    def __init__(self, num_classes, feat_dim, momentum=0.9, temperature=0.2, eps=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.momentum = momentum
        self.temperature = temperature
        self.eps = eps
        self.register_buffer("prototypes", torch.zeros(num_classes, feat_dim))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))

    @torch.no_grad()
    def _update(self, features, labels):
        detached = F.normalize(features.detach(), dim=1)
        for cls_idx in labels.unique():
            cls_int = int(cls_idx.item())
            mask = labels == cls_idx
            if cls_int < 0 or cls_int >= self.num_classes or not bool(mask.any().item()):
                continue
            proto = detached[mask].mean(dim=0)
            proto = F.normalize(proto, dim=0)
            if bool(self.initialized[cls_int].item()):
                proto = self.momentum * self.prototypes[cls_int] + (1.0 - self.momentum) * proto
                proto = F.normalize(proto, dim=0)
            self.prototypes[cls_int] = proto
            self.initialized[cls_int] = True

    def forward(self, features, labels):
        self._update(features, labels)
        valid = self.initialized[labels]
        if not valid.any():
            return features.new_tensor(0.0)
        features = F.normalize(features[valid], dim=1)
        labels = labels[valid]
        prototypes = F.normalize(self.prototypes, dim=1, eps=self.eps)
        logits = torch.matmul(features, prototypes.t()) / self.temperature
        return F.cross_entropy(logits, labels)


def token_consistency_loss(tokens, strength=0.05):
    if tokens is None or strength <= 0:
        return None
    centered = tokens - tokens.mean(dim=1, keepdim=True)
    return centered.pow(2).mean()


def relation_entropy_loss(relation, eps=1e-6):
    if relation is None:
        return None
    entropy = -(relation * (relation + eps).log()).sum(dim=-1).mean()
    max_entropy = torch.log(torch.tensor(relation.size(-1), device=relation.device, dtype=relation.dtype))
    return entropy / (max_entropy + eps)


def consistency_loss(logits, logits_aug=None, features=None, features_aug=None,
                     relation=None, relation_aug=None, temperature=2.0,
                     logit_weight=0.0, feature_weight=0.1, relation_weight=0.05):
    loss = None
    if logits_aug is not None and logit_weight > 0:
        p = F.softmax(logits.detach() / temperature, dim=1)
        log_q = F.log_softmax(logits_aug / temperature, dim=1)
        value = F.kl_div(log_q, p, reduction="batchmean") * (temperature ** 2)
        loss = logit_weight * value if loss is None else loss + logit_weight * value
    if features is not None and features_aug is not None and feature_weight > 0:
        value = 1.0 - F.cosine_similarity(
            F.normalize(features.detach(), dim=1),
            F.normalize(features_aug, dim=1),
            dim=1,
        ).mean()
        loss = feature_weight * value if loss is None else loss + feature_weight * value
    if relation is not None and relation_aug is not None and relation_weight > 0:
        value = F.mse_loss(relation_aug, relation.detach())
        loss = relation_weight * value if loss is None else loss + relation_weight * value
    return loss
