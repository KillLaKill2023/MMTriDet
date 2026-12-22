import copy
import torch
import torch.nn as nn
from .linear_attention import LinearAttention, FullAttention


class CFAREncoderLayer(nn.Module):

    def __init__(self,
                 d_model,
                 nhead,
                 attention='linear'):
        super(CFAREncoderLayer, self).__init__()

        self.dim = d_model // nhead
        self.nhead = nhead

        # multi-head attention
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.attention = LinearAttention() if attention == 'linear' else FullAttention()
        self.merge = nn.Linear(d_model, d_model, bias=False)

        # feed-forward network
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2, bias=False),
            nn.ReLU(True),
            nn.Linear(d_model * 2, d_model, bias=False),
        )

        # norm
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, feat_query, feat_source, query_mask=None, source_mask=None):
        """
        Args:
            feat_query (Tensor):  [B, L, C]
            feat_source (Tensor): [B, S, C]
            query_mask (Tensor):  [B, L], optional
            source_mask (Tensor): [B, S], optional

        Returns:
            Tensor: updated feat_query, shape [B, L, C]
        """
        bs = feat_query.size(0)

        query = feat_query
        key = feat_source
        value = feat_source

        # multi-head attention
        query = self.q_proj(query).view(bs, -1, self.nhead, self.dim)
        key = self.k_proj(key).view(bs, -1, self.nhead, self.dim)
        value = self.v_proj(value).view(bs, -1, self.nhead, self.dim)

        message = self.attention(
            query,
            key,
            value,
            q_mask=query_mask,
            kv_mask=source_mask
        )

        message = self.merge(
            message.view(bs, -1, self.nhead * self.dim)
        )

        message = self.norm1(message)

        # feed-forward network
        message = self.mlp(
            torch.cat([feat_query, message], dim=2)
        )
        message = self.norm2(message)

        return feat_query + message


class CFARCoarseFeatureTransformer(nn.Module):

    def __init__(self, config):
        super(CFARCoarseFeatureTransformer, self).__init__()

        self.config = config
        self.d_model = config['d_model']
        self.nhead = config['nhead']
        self.layer_names = config['layer_names']

        encoder_layer = CFAREncoderLayer(
            config['d_model'],
            config['nhead'],
            config['attention']
        )

        self.layers = nn.ModuleList([
            copy.deepcopy(encoder_layer)
            for _ in range(len(self.layer_names))
        ])

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, feat_src, feat_tgt, mask_src=None, mask_tgt=None):

        assert self.d_model == feat_src.size(2), \
            "The channel dimension of feat_src must equal transformer d_model."

        assert self.d_model == feat_tgt.size(2), \
            "The channel dimension of feat_tgt must equal transformer d_model."

        for layer, name in zip(self.layers, self.layer_names):
            if name == 'self':
                feat_src = layer(
                    feat_src,
                    feat_src,
                    query_mask=mask_src,
                    source_mask=mask_src
                )

                feat_tgt = layer(
                    feat_tgt,
                    feat_tgt,
                    query_mask=mask_tgt,
                    source_mask=mask_tgt
                )

            elif name == 'cross':
                feat_src_new = layer(
                    feat_src,
                    feat_tgt,
                    query_mask=mask_src,
                    source_mask=mask_tgt
                )

                feat_tgt_new = layer(
                    feat_tgt,
                    feat_src,
                    query_mask=mask_tgt,
                    source_mask=mask_src
                )

                feat_src, feat_tgt = feat_src_new, feat_tgt_new

            else:
                raise KeyError(f"Unsupported layer type: {name}")

        return feat_src, feat_tgt
