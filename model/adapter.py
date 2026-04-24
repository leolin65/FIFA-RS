import torch
from torch import nn
import torch.nn.functional as F
from .adapter_modules import SimpleAdapter, SimpleProj, MultiScaleFusion


class SpatialHighPass2D(nn.Module):
    """
    Lightweight image-only 2D spatial high-pass branch.
    Input:  patch tokens in (B, N, C)
    Output: residual-enhanced patch tokens in (B, N, C)

    Notes:
      - Only valid for patch tokens with a square spatial layout.
      - Uses a fixed depthwise Laplacian filter + learnable residual scale.
      - This module is NOT used in the text branch.
    """
    def __init__(self, channels: int, init_alpha: float = 0.05):
        super().__init__()
        lap = torch.tensor(
            [[0.0, -1.0, 0.0],
             [-1.0, 4.0, -1.0],
             [0.0, -1.0, 0.0]],
            dtype=torch.float32,
        )
        self.register_buffer("kernel", lap.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
        self.alpha_2d = nn.Parameter(torch.tensor(init_alpha, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C)
        if x.dim() != 3:
            return x

        B, N, C = x.shape
        H = W = int(N ** 0.5)
        if H * W != N:
            # non-square token length: keep safe fallback
            return x

        feat = x.transpose(1, 2).reshape(B, C, H, W)  # (B,C,H,W)
        hp = F.conv2d(feat, self.kernel.to(feat.dtype), padding=1, groups=C)
        feat = feat + self.alpha_2d * hp
        out = feat.reshape(B, C, N).transpose(1, 2)   # (B,N,C)
        return out


class AdaptedCLIP(nn.Module):
    def __init__(
        self,
        clip_model,
        text_adapt_weight: float = 0.1,
        image_adapt_weight: float = 0.1,
        text_adapt_until: int = 3,
        image_adapt_until: int = 6,
        levels: list = [6, 12, 18, 24],
        relu: bool = True,
        enable_text_adapter: bool = True,
        enable_image_adapter: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.clipmodel = clip_model
        self.image_encoder = clip_model.visual
        self.text_adapt_until = text_adapt_until
        self.image_adapt_until = image_adapt_until
        self.levels = levels
        self.enable_text_adapter = enable_text_adapter
        self.enable_image_adapter = enable_image_adapter

        # -------------------------------------------------
        # 1) image / text adapter modules
        #    keep existing 1D SimpleAdapter unchanged
        #    add image-only 2D spatial high-pass branch
        # -------------------------------------------------
        layer_adapters = nn.ModuleList(
            [SimpleAdapter(1024, 1024) for _ in range(image_adapt_until)]
        )
        seg_proj = nn.ModuleList(
            [SimpleProj(1024, 768, relu) for _ in range(len(levels))]
        )
        det_proj = SimpleProj(1024, 768, relu)
        spatial_hp = nn.ModuleList(
            [SpatialHighPass2D(1024, init_alpha=0.05) for _ in range(len(levels))]
        )

        self.image_adapter = nn.ModuleDict(
            {
                "layer_adapters": layer_adapters,
                "seg_proj": seg_proj,
                "det_proj": det_proj,
                "spatial_hp": spatial_hp,
            }
        )

        self.text_adapter = nn.ModuleList(
            [SimpleAdapter(768, 768) for _ in range(text_adapt_until)]
            + [SimpleProj(768, 768, relu=True)]
        )

        # -------------------------------------------------
        # 2) per-layer learnable gates
        # -------------------------------------------------
        init_i = torch.logit(torch.tensor(image_adapt_weight))
        init_t = torch.logit(torch.tensor(text_adapt_weight))

        self.image_layer_gates = nn.Parameter(init_i.repeat(image_adapt_until))
        self.text_layer_gates = nn.Parameter(init_t.repeat(text_adapt_until))

        # -------------------------------------------------
        # 3) learnable multi-scale fusion
        # -------------------------------------------------
        self.ms_fusion = MultiScaleFusion(num_scales=len(self.levels))

        self._init_weights_()

    def _init_weights_(self):
        for p in self.image_adapter.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for p in self.text_adapter.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward_original(self, x, modality="visual"):
        if modality == "visual":
            cls_features, patch_features = self.clipmodel.encode_image(x, [24])
            patch_features = [
                self.clipmodel.visual._global_pool(t)[1] for t in patch_features
            ]
            patch_features = [self.clipmodel.visual.ln_post(t) for t in patch_features]
            patch_features = [t @ self.clipmodel.visual.proj for t in patch_features]
            return patch_features, cls_features
        else:
            raise ValueError("modality must be visual")

    def forward(self, x):
        if not self.enable_image_adapter:
            cls_token, patch_tokens = self.clipmodel.encode_image(x, self.levels)
            cls_token = F.normalize(cls_token, dim=-1)
            patch_tokens = [self.clipmodel.visual.ln_post(t[:, 1:, :]) for t in patch_tokens]
            patch_tokens = [t @ self.clipmodel.visual.proj for t in patch_tokens]
            patch_tokens = [F.normalize(t, dim=-1) + cls_token.unsqueeze(1) for t in patch_tokens]
            return patch_tokens, cls_token

        # ========== patch embedding ==========
        x = self.image_encoder.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)

        # prepend CLS
        x = torch.cat(
            [
                self.image_encoder.class_embedding.to(x.dtype)
                + torch.zeros(
                    x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
                ),
                x,
            ],
            dim=1,
        )
        x = x + self.image_encoder.positional_embedding.to(x.dtype)

        x = self.image_encoder.patch_dropout(x)
        x = self.image_encoder.ln_pre(x)

        # (B,N,C) -> (L=N,B,C) for transformer
        x = x.permute(1, 0, 2)

        tokens = []
        for i in range(24):
            x, attn = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)

            if i < self.image_adapt_until:
                gate = torch.sigmoid(self.image_layer_gates[i])

                adapt_out = self.image_adapter["layer_adapters"][i](x)
                adapt_out = (
                    adapt_out
                    * x.norm(dim=-1, keepdim=True)
                    / (adapt_out.norm(dim=-1, keepdim=True) + 1e-6)
                )
                x = gate * adapt_out + (1.0 - gate) * x

            if i + 1 in self.levels:
                tokens.append(x[1:, :, :])  # remove CLS first

        # (L,B,C) -> (B,L,C)
        x = x.permute(1, 0, 2)
        tokens = [t.permute(1, 0, 2) for t in tokens]  # each scale: (B,N,C)

        # layer norm in image branch
        tokens = [self.image_encoder.ln_post(t) for t in tokens]

        # image-only 2D spatial high-pass on patch grids
        tokens = [self.image_adapter["spatial_hp"][i](t) for i, t in enumerate(tokens)]

        # seg branch: each scale projected + normalized
        seg_tokens = [
            self.image_adapter["seg_proj"][i](t) for i, t in enumerate(tokens)
        ]
        seg_tokens = [F.normalize(t, dim=-1) for t in seg_tokens]

        # det branch: use the last scale after 2D spatial high-pass
        det_token = self.image_adapter["det_proj"](tokens[-1])
        det_token = F.normalize(det_token, dim=-1).mean(1)  # (B,C)

        return seg_tokens, det_token

    def forward_with_heatmap(self, x):
        seg_tokens, det_token = self.forward(x)

        scale_maps = []
        for t in seg_tokens:
            B, N, C = t.shape
            H = W = int(N ** 0.5)
            feat = t.mean(dim=-1).reshape(B, H, W)
            scale_maps.append(feat)

        multi = torch.stack(scale_maps, dim=1)
        fused = self.ms_fusion(multi)

        return seg_tokens, det_token, fused

    def encode_text(self, text, adapt_text=True):
        if (not self.enable_text_adapter) or (not adapt_text):
            return self.clipmodel.encode_text(text)

        cast_dtype = self.clipmodel.transformer.get_cast_dtype()
        x = self.clipmodel.token_embedding(text).to(cast_dtype)

        x = x + self.clipmodel.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2)

        for i in range(12):
            x, attn = self.clipmodel.transformer.resblocks[i](
                x, attn_mask=self.clipmodel.attn_mask
            )
            if i < self.text_adapt_until:
                gate = torch.sigmoid(self.text_layer_gates[i])

                adapt_out = self.text_adapter[i](x)
                adapt_out = (
                    adapt_out
                    * x.norm(dim=-1, keepdim=True)
                    / (adapt_out.norm(dim=-1, keepdim=True) + 1e-6)
                )
                x = gate * adapt_out + (1.0 - gate) * x

        x = x.permute(1, 0, 2)
        x = self.clipmodel.ln_final(x)

        x = self.text_adapter[-1](x[torch.arange(x.shape[0]), text.argmax(dim=-1)])
        return x
