import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision


class EfficientNetB0(nn.Module):
    def __init__(self):
        super(EfficientNetB0, self).__init__()
        effnet = models.efficientnet_b0(pretrained=False)

        self.features = nn.Sequential(
            effnet.features,
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.out_features = effnet.classifier[1].in_features  # 1280

        self.block_list = self._create_block_list()
        self.block_count = len(self.block_list)

    def _create_block_list(self):
        block_list = []
        for block in self.features[0]:
            if block.__class__.__name__ == 'Sequential':
                for sub_block in block:
                    block_list.append(sub_block)
            else:
                block_list.append(block)
        return nn.ModuleList(block_list)

    def forward(self, x):
        # --- ensure 3 channels ---
        if x.dim() == 4 and x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        x = self.features(x)
        x = x.view(x.size(0), -1)
        return x  # [B, 1280]


class LocalModel(nn.Module):
    def __init__(self, base_model, num_classes, init_prototypes=None,
                 out_feats=128, tau=1.0):
        super().__init__()
        self.base = base_model
        self.out_feats = out_feats
        self.tau = float(tau)            
        self.init_prototypes = init_prototypes

        base_dim = self.base.out_features    

        self.feat_to_text = nn.Linear(base_dim, self.out_feats, bias=False)

        self.predictor_block = nn.Linear(base_dim, num_classes)

        if self.init_prototypes is not None:
            assert self.init_prototypes.shape[1] == self.out_feats, (
                f"prototype dim {self.init_prototypes.shape[1]} "
                f"!= out_feats {self.out_feats}"
            )
            self.prototypes = nn.Parameter(
                F.normalize(init_prototypes.clone(), dim=1),
                requires_grad=False,
            )

        self.base.block_list.append(self.feat_to_text)
        self.base.block_count += 1
        self.block_list = self.base.block_list
        self.num_blocks = self.base.block_count
        self.block_features = {}
        self._register_block_hooks()

    # --------------------------------------------------
    # Prototype loss: cosine similarity to FIXED prototypes / tau
    # --------------------------------------------------
    def prototype_loss(self, base_feats, labels):
        v = F.normalize(self.feat_to_text(base_feats), dim=1)   # [B, out_feats]
        proto = F.normalize(self.prototypes, dim=1)             # [C, out_feats]
        sim_logits = torch.matmul(v, proto.T) / self.tau        # (6) fixed tau
        loss = F.cross_entropy(sim_logits, labels)
        return loss, sim_logits

    def _register_block_hooks(self):
        def make_hook(bidx):
            def hook(module, inp, out):
                if isinstance(out, torch.Tensor):
                    feat = out
                    if feat.dim() > 2:
                        feat = feat.mean(dim=(2, 3))
                    self.block_features[bidx] = feat.detach()
            return hook
        for bidx, block in enumerate(self.block_list):
            block.register_forward_hook(make_hook(bidx))

    # --------------------------------------------------
    # Forward
    # --------------------------------------------------
    def forward(self, x, y=None, use_proto=False, alpha=0.5):
        base_feats = self.base(x)                       # [B, 1280]
        logits = self.predictor_block(base_feats)       # [B, C]  (3)

        if use_proto and y is not None:
            proto_loss, _ = self.prototype_loss(base_feats, y)
            ce_loss = F.cross_entropy(logits, y)
            # (4) proto loss + CE loss with mixing factor alpha
            loss = alpha * proto_loss + (1.0 - alpha) * ce_loss
            return loss, logits

        return logits

    # --------------------------------------------------
    # Freeze / unfreeze helpers
    # --------------------------------------------------
    def unfreeze_all_blocks(self):
        for block in self.block_list:
            for p in block.parameters():
                p.requires_grad = True
        for p in self.predictor_block.parameters():
            p.requires_grad = True
        if hasattr(self, "prototypes"):
            self.prototypes.requires_grad = False   # prototypes stay fixed

    def freeze_base_blocks(self):
        for block in self.block_list:
            for p in block.parameters():
                p.requires_grad = False

    def unfreeze_predictor_only(self):
        self.freeze_base_blocks()
        for p in self.predictor_block.parameters():
            p.requires_grad = True
        if hasattr(self, "prototypes"):
            self.prototypes.requires_grad = False

    def freeze_blocks(self, start, end):
        if end is None:
            end = self.num_blocks - 1
        blocks_frozen = 0
        for i, block in enumerate(self.block_list):
            if i >= start and i <= end and start < end:
                for param in block.parameters():
                    param.requires_grad = False
                blocks_frozen += 1
        print(f"Blocks Frozen: {blocks_frozen}")
