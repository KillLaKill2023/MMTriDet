import math
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmengine.model import BaseModule

from mmrotate.registry import MODELS
from mmrotate.structures.bbox import rbox2qbox


class _LearnablePromptTextEncoder(nn.Module):
    """Encode class-specific context with a frozen text transformer."""

    _SUPPORTED_ENCODERS = ("clip", "siglip2", "blip", "bert", "t5")

    def __init__(
        self,
        class_names: Sequence[str],
        text_encoder_type: str,
        text_model_path: str,
        context_length: int,
        context_init_std: float,
        text_embed_dim: int,
    ) -> None:
        super().__init__()
        try:
            import transformers
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "SCS2P requires the `transformers` "
                "package to load its frozen text encoder."
            ) from exc

        self.class_names = tuple(str(name).strip() for name in class_names)
        self.num_classes = len(self.class_names)
        self.context_length = int(context_length)
        self.text_embed_dim = int(text_embed_dim)
        self.text_encoder_type = str(text_encoder_type).lower().strip()
        if self.text_encoder_type not in self._SUPPORTED_ENCODERS:
            raise ValueError(
                "text_encoder_type must be one of "
                f"{self._SUPPORTED_ENCODERS}, got "
                f"{self.text_encoder_type!r}"
            )

        tokenizer, self.text_encoder = self._load_text_encoder(
            transformers=transformers,
            auto_tokenizer_cls=AutoTokenizer,
            text_model_path=text_model_path,
        )
        self.text_encoder.eval()
        for parameter in self.text_encoder.parameters():
            parameter.requires_grad_(False)

        token_embedding = self.text_encoder.get_input_embeddings()
        if token_embedding is None or not hasattr(
            token_embedding, "embedding_dim"
        ):
            raise ValueError(
                f"{self.text_encoder_type} does not expose a usable token "
                "embedding layer"
            )
        token_embed_dim = int(token_embedding.embedding_dim)

        context_shape = (
            self.num_classes,
            self.context_length,
            token_embed_dim,
        )
        self.context_tokens = nn.Parameter(torch.empty(context_shape))
        nn.init.normal_(self.context_tokens, std=float(context_init_std))

        input_ids, attention_mask, eos_indices, context_start = (
            self._build_prompt_inputs(tokenizer)
        )
        self.context_start = int(context_start)
        self.register_buffer(
            "prompt_input_ids",
            input_ids,
            persistent=True,
        )
        self.register_buffer(
            "prompt_attention_mask",
            attention_mask,
            persistent=True,
        )
        self.register_buffer(
            "prompt_eos_indices",
            eos_indices,
            persistent=True,
        )

        native_output_dim = self._native_output_dim()
        if native_output_dim == self.text_embed_dim:
            self.output_adapter = nn.Identity()
        else:
            self.output_adapter = nn.Sequential(
                nn.LayerNorm(native_output_dim),
                nn.Linear(
                    native_output_dim,
                    self.text_embed_dim,
                    bias=False,
                ),
            )

    def _load_text_encoder(
        self,
        transformers,
        auto_tokenizer_cls,
        text_model_path: str,
    ):
        tokenizer_kwargs = dict(local_files_only=True)
        model_kwargs = dict(local_files_only=True)

        if self.text_encoder_type == "clip":
            tokenizer = transformers.CLIPTokenizer.from_pretrained(
                text_model_path,
                **tokenizer_kwargs,
            )
            text_encoder = transformers.CLIPTextModel.from_pretrained(
                text_model_path,
                use_safetensors=False,
                **model_kwargs,
            )
        elif self.text_encoder_type == "siglip2":
            try:
                from transformers.utils.versions import require_version

                require_version(
                    "transformers>=4.49.0",
                    "SigLIP2 requires transformers>=4.49.0.",
                )
            except (ImportError, AttributeError) as exc:
                raise ImportError(
                    "SigLIP2 requires transformers>=4.49.0 with "
                    "SigLIP text-model support."
                ) from exc
            model_config = transformers.AutoConfig.from_pretrained(
                text_model_path,
                **model_kwargs,
            )
            if model_config.model_type == "siglip":
                siglip_text_model = transformers.SiglipTextModel
            elif model_config.model_type == "siglip2":
                siglip_text_model = transformers.Siglip2TextModel
            else:
                raise ValueError(
                    "The siglip2 backend requires a SigLIP/SigLIP2 "
                    f"checkpoint, got model_type={model_config.model_type!r}"
                )
            tokenizer = auto_tokenizer_cls.from_pretrained(
                text_model_path,
                **tokenizer_kwargs,
            )
            text_encoder = siglip_text_model.from_pretrained(
                text_model_path,
                **model_kwargs,
            )
        elif self.text_encoder_type == "blip":
            tokenizer = auto_tokenizer_cls.from_pretrained(
                text_model_path,
                **tokenizer_kwargs,
            )
            blip_model = transformers.BlipModel.from_pretrained(
                text_model_path,
                **model_kwargs,
            )
            text_encoder = blip_model.text_model
            del blip_model
        elif self.text_encoder_type == "bert":
            tokenizer = auto_tokenizer_cls.from_pretrained(
                text_model_path,
                **tokenizer_kwargs,
            )
            text_encoder = transformers.BertModel.from_pretrained(
                text_model_path,
                add_pooling_layer=False,
                **model_kwargs,
            )
        else:
            tokenizer = auto_tokenizer_cls.from_pretrained(
                text_model_path,
                **tokenizer_kwargs,
            )
            text_encoder = transformers.T5EncoderModel.from_pretrained(
                text_model_path,
                **model_kwargs,
            )
        return tokenizer, text_encoder

    def _native_output_dim(self) -> int:
        config = self.text_encoder.config
        if self.text_encoder_type == "t5":
            return int(config.d_model)
        if self.text_encoder_type == "siglip2":
            return int(
                getattr(config, "projection_size", config.hidden_size)
            )
        return int(config.hidden_size)

    @staticmethod
    def _require_token_id(tokenizer, name: str) -> int:
        token_id = getattr(tokenizer, f"{name}_token_id", None)
        if token_id is None:
            raise ValueError(
                f"The tokenizer must define {name}_token_id"
            )
        return int(token_id)

    def _build_prompt_inputs(
        self,
        tokenizer,
    ) -> Tuple[Tensor, Tensor, Tensor, int]:
        pad_token_id = self._require_token_id(tokenizer, "pad")

        if self.text_encoder_type == "clip":
            prefix_ids = [self._require_token_id(tokenizer, "bos")]
            eos_token_id = self._require_token_id(tokenizer, "eos")
            max_positions = int(
                self.text_encoder.config.max_position_embeddings
            )
        elif self.text_encoder_type in ("blip", "bert"):
            prefix_ids = [self._require_token_id(tokenizer, "cls")]
            eos_token_id = self._require_token_id(tokenizer, "sep")
            max_positions = int(
                self.text_encoder.config.max_position_embeddings
            )
        elif self.text_encoder_type == "siglip2":
            prefix_ids = []
            eos_token_id = self._require_token_id(tokenizer, "eos")
            max_positions = min(
                64,
                int(self.text_encoder.config.max_position_embeddings),
            )
        else:
            prefix_ids = []
            eos_token_id = self._require_token_id(tokenizer, "eos")
            max_positions = int(
                getattr(self.text_encoder.config, "n_positions", 512)
            )

        class_names = self.class_names
        if self.text_encoder_type == "siglip2":
            class_names = tuple(name.lower() for name in class_names)
        class_token_ids = [
            tokenizer.encode(name, add_special_tokens=False)
            for name in class_names
        ]
        if any(len(token_ids) == 0 for token_ids in class_token_ids):
            raise ValueError(
                "Every class name must produce at least one token"
            )

        required_lengths = [
            len(prefix_ids)
            + self.context_length
            + len(token_ids)
            + 1
            for token_ids in class_token_ids
        ]
        if max(required_lengths) > max_positions:
            raise ValueError(
                f"Class prompts require {max(required_lengths)} tokens, "
                f"but {self.text_encoder_type} supports {max_positions}"
            )

        if self.text_encoder_type in ("clip", "siglip2"):
            sequence_length = max_positions
        else:
            sequence_length = max(required_lengths)

        placeholder_token_id = getattr(tokenizer, "unk_token_id", None)
        if placeholder_token_id is None or int(placeholder_token_id) == (
            eos_token_id
        ):
            placeholder_token_id = (
                prefix_ids[0] if prefix_ids else pad_token_id
            )

        input_ids = torch.full(
            (self.num_classes, sequence_length),
            fill_value=pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(
            (self.num_classes, sequence_length),
            dtype=torch.long,
        )
        eos_indices = torch.empty(self.num_classes, dtype=torch.long)
        context_start = len(prefix_ids)

        for class_idx, token_ids in enumerate(class_token_ids):
            sequence = (
                prefix_ids
                + [int(placeholder_token_id)] * self.context_length
                + [int(token_id) for token_id in token_ids]
                + [eos_token_id]
            )
            sequence_end = len(sequence)
            input_ids[class_idx, :sequence_end] = torch.tensor(
                sequence,
                dtype=torch.long,
            )
            attention_mask[class_idx, :sequence_end] = 1
            eos_indices[class_idx] = sequence_end - 1

        return input_ids, attention_mask, eos_indices, context_start

    def _inject_context_tokens(
        self,
        _module: nn.Module,
        _inputs: Tuple[Tensor, ...],
        token_embeddings: Tensor,
    ) -> Tensor:
        context = self.context_tokens.to(
            device=token_embeddings.device,
            dtype=token_embeddings.dtype,
        )
        if token_embeddings.size(0) != context.size(0):
            raise ValueError(
                "Prompt batch and learnable context batch do not match: "
                f"{token_embeddings.size(0)} vs {context.size(0)}"
            )
        context_end = self.context_start + self.context_length
        token_embeddings = token_embeddings.clone()
        token_embeddings[:, self.context_start : context_end] = context
        return token_embeddings

    def train(self, mode: bool = True):
        super().train(mode)
        self.text_encoder.eval()
        return self

    def forward(self) -> Tensor:
        token_embedding = self.text_encoder.get_input_embeddings()
        hook = token_embedding.register_forward_hook(
            self._inject_context_tokens
        )
        try:
            outputs = self.text_encoder(
                input_ids=self.prompt_input_ids,
                attention_mask=self.prompt_attention_mask,
                return_dict=True,
            )
        finally:
            hook.remove()

        if self.text_encoder_type in ("clip", "siglip2", "blip"):
            prompts = outputs.pooler_output
        elif self.text_encoder_type == "bert":
            prompts = outputs.last_hidden_state[:, 0]
        else:
            batch_indices = torch.arange(
                self.num_classes,
                device=outputs.last_hidden_state.device,
            )
            prompts = outputs.last_hidden_state[
                batch_indices, self.prompt_eos_indices
            ]

        prompts = self.output_adapter(prompts)
        expected_shape = (
            self.num_classes,
            self.text_embed_dim,
        )
        if tuple(prompts.shape) != expected_shape:
            raise ValueError(
                f"Unexpected {self.text_encoder_type} prompt shape: "
                f"{tuple(prompts.shape)}, expected {expected_shape}"
            )
        return F.normalize(prompts, p=2, dim=-1)


class _ChannelAttention(nn.Module):
    """CBAM-style channel attention used when computing prompt scores."""

    def __init__(self, channels: int, reduction: int) -> None:
        super().__init__()
        hidden_channels = max(int(channels) // int(reduction), 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=False),
        )

    def forward(self, feat: Tensor) -> Tensor:
        avg_context = F.adaptive_avg_pool2d(feat, 1)
        max_context = F.adaptive_max_pool2d(feat, 1)
        channel_gate = torch.sigmoid(
            self.mlp(avg_context) + self.mlp(max_context)
        )
        return feat * channel_gate


class _PromptScoreEnhancer(nn.Module):
    """Generate class scores and an objectness-conditioned residual."""

    def __init__(
        self,
        in_channels: int,
        text_embed_dim: int,
        score_embed_dim: int,
        channel_reduction: int,
        logit_scale_init: float,
        logit_scale_max: float,
        score_bias_init: float,
        alpha_init: float,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.channel_attention = _ChannelAttention(
            self.in_channels, channel_reduction
        )
        self.visual_projection = nn.Conv2d(
            self.in_channels,
            score_embed_dim,
            kernel_size=1,
            bias=False,
        )
        self.prompt_projection = nn.Sequential(
            nn.LayerNorm(text_embed_dim),
            nn.Linear(text_embed_dim, score_embed_dim, bias=False),
        )
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(float(logit_scale_init)))
        )
        self.logit_scale_max = math.log(float(logit_scale_max))
        self.score_bias = nn.Parameter(
            torch.tensor(float(score_bias_init))
        )
        self.output_projection = nn.Conv2d(
            score_embed_dim,
            self.in_channels,
            kernel_size=1,
            bias=False,
        )
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(
        self,
        feat: Tensor,
        context_prompts: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        visual_embed = self.visual_projection(
            self.channel_attention(feat)
        )
        visual_embed = F.normalize(visual_embed, p=2, dim=1)
        prompt_embed = F.normalize(
            self.prompt_projection(context_prompts), p=2, dim=-1
        )
        cosine_similarity = torch.einsum(
            "bchw,bkc->bkhw", visual_embed, prompt_embed
        )
        logit_scale = self.logit_scale.clamp(
            max=self.logit_scale_max
        ).exp()
        class_logits = (
            logit_scale.to(dtype=cosine_similarity.dtype)
            * cosine_similarity
            + self.score_bias.to(dtype=cosine_similarity.dtype)
        )
        object_logits = class_logits.max(dim=1, keepdim=True).values
        object_gate = torch.sigmoid(object_logits)
        guided = visual_embed * object_gate
        residual = self.output_projection(guided)
        alpha = self.alpha.to(dtype=residual.dtype)
        return feat + alpha * residual, class_logits


@MODELS.register_module()
class SCS2P(BaseModule):
    """SPAR-style self-prompt enhancement for aligned VIS/IR features."""

    def __init__(
        self,
        in_channels_list: Sequence[int],
        class_names: Sequence[str],
        clip_model_path: str = None,
        context_length: int = 7,
        context_init_std: float = 0.02,
        text_embed_dim: int = 512,
        visual_context_dim: int = 256,
        score_embed_dim: int = 128,
        pool_size: int = 4,
        num_heads: int = 8,
        channel_reduction: int = 16,
        context_scale_init: float = 1e-3,
        alpha_init: float = 1e-3,
        logit_scale_init: float = 10.0,
        logit_scale_max: float = 100.0,
        score_bias_init: float = -4.5951198501,
        prompt_focal_alpha: float = 0.25,
        prompt_focal_gamma: float = 2.0,
        prompt_loss_weight: float = 1.0,
        prompt_loss_level_weights: Sequence[float] = None,
        dropout: float = 0.0,
        init_cfg=None,
        text_encoder_type: str = "clip",
        text_model_path: str = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        if not in_channels_list:
            raise ValueError("in_channels_list must not be empty")
        if any(int(channels) <= 0 for channels in in_channels_list):
            raise ValueError("Every feature channel count must be positive")
        normalized_class_names = tuple(
            str(name).strip() for name in class_names
        )
        if not normalized_class_names or any(
            not name for name in normalized_class_names
        ):
            raise ValueError("class_names must not be empty")
        if len(set(normalized_class_names)) != len(normalized_class_names):
            raise ValueError("class_names must not contain duplicates")
        normalized_encoder_type = str(text_encoder_type).lower().strip()
        if text_model_path is None:
            text_model_path = clip_model_path
        elif clip_model_path is not None and (
            str(text_model_path) != str(clip_model_path)
        ):
            raise ValueError(
                "text_model_path and compatibility alias clip_model_path "
                "must not point to different locations"
            )
        if not text_model_path:
            raise ValueError("text_model_path must not be empty")
        if context_length <= 0 or context_init_std <= 0:
            raise ValueError(
                "context_length and context_init_std must be positive"
            )
        if text_embed_dim <= 0 or visual_context_dim <= 0:
            raise ValueError("Prompt embedding dimensions must be positive")
        if score_embed_dim <= 0 or pool_size <= 0:
            raise ValueError("score_embed_dim and pool_size must be positive")
        if num_heads <= 0 or visual_context_dim % num_heads != 0:
            raise ValueError(
                "visual_context_dim must be divisible by num_heads"
            )
        if channel_reduction <= 0:
            raise ValueError("channel_reduction must be positive")
        if alpha_init < 0:
            raise ValueError("alpha_init must be non-negative")
        if logit_scale_init <= 0 or logit_scale_max <= 0:
            raise ValueError(
                "logit_scale_init and logit_scale_max must be positive"
            )
        if logit_scale_init > logit_scale_max:
            raise ValueError(
                "logit_scale_init must not exceed logit_scale_max"
            )
        if not 0.0 <= prompt_focal_alpha <= 1.0:
            raise ValueError("prompt_focal_alpha must be in [0, 1]")
        if prompt_focal_gamma < 0:
            raise ValueError("prompt_focal_gamma must be non-negative")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if prompt_loss_weight < 0:
            raise ValueError("prompt_loss_weight must be non-negative")

        if prompt_loss_level_weights is None:
            prompt_loss_level_weights = (1.0,) * len(in_channels_list)
        if len(prompt_loss_level_weights) != len(in_channels_list):
            raise ValueError(
                "prompt_loss_level_weights must have one value per "
                "feature level"
            )
        if any(float(weight) < 0 for weight in prompt_loss_level_weights):
            raise ValueError(
                "prompt_loss_level_weights must be non-negative"
            )
        if sum(float(weight) for weight in prompt_loss_level_weights) <= 0:
            raise ValueError(
                "At least one prompt loss level weight must be positive"
            )

        self.in_channels_list = tuple(int(c) for c in in_channels_list)
        self.class_names = normalized_class_names
        self.num_classes = len(normalized_class_names)
        self.branch_count = 2
        self.pool_size = int(pool_size)
        self.text_embed_dim = int(text_embed_dim)
        self.visual_context_dim = int(visual_context_dim)
        self.prompt_focal_alpha = float(prompt_focal_alpha)
        self.prompt_focal_gamma = float(prompt_focal_gamma)
        self.prompt_loss_weight = float(prompt_loss_weight)
        self.prompt_loss_level_weights = tuple(
            float(weight) for weight in prompt_loss_level_weights
        )
        self.mask_eps = 1e-6

        self.prompt_encoder = _LearnablePromptTextEncoder(
            class_names=normalized_class_names,
            text_encoder_type=normalized_encoder_type,
            text_model_path=text_model_path,
            context_length=context_length,
            context_init_std=context_init_std,
            text_embed_dim=self.text_embed_dim,
        )

        self.visual_context_projections = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Conv2d(
                            channels,
                            self.visual_context_dim,
                            kernel_size=1,
                            bias=False,
                        )
                        for channels in self.in_channels_list
                    ]
                )
                for _ in range(self.branch_count)
            ]
        )
        self.modality_embeddings = nn.Parameter(
            torch.empty(self.branch_count, self.visual_context_dim)
        )
        self.level_embeddings = nn.Parameter(
            torch.empty(
                self.branch_count,
                len(self.in_channels_list),
                self.visual_context_dim,
            )
        )
        nn.init.normal_(self.modality_embeddings, std=0.02)
        nn.init.normal_(self.level_embeddings, std=0.02)

        self.prompt_queries = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.text_embed_dim),
                    nn.Linear(
                        self.text_embed_dim, self.visual_context_dim
                    ),
                )
                for _ in range(self.branch_count)
            ]
        )
        self.visual_keys = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.visual_context_dim),
                    nn.Linear(
                        self.visual_context_dim, self.visual_context_dim
                    ),
                )
                for _ in range(self.branch_count)
            ]
        )
        self.visual_values = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.visual_context_dim),
                    nn.Linear(
                        self.visual_context_dim, self.visual_context_dim
                    ),
                )
                for _ in range(self.branch_count)
            ]
        )
        self.image_prompt_attentions = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=self.visual_context_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                for _ in range(self.branch_count)
            ]
        )
        self.prompt_outputs = nn.ModuleList(
            [
                nn.Linear(
                    self.visual_context_dim, self.text_embed_dim
                )
                for _ in range(self.branch_count)
            ]
        )
        self.context_scales = nn.Parameter(
            torch.full(
                (self.branch_count,), float(context_scale_init)
            )
        )

        self.branch_level_enhancers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _PromptScoreEnhancer(
                            in_channels=channels,
                            text_embed_dim=self.text_embed_dim,
                            score_embed_dim=score_embed_dim,
                            channel_reduction=channel_reduction,
                            logit_scale_init=logit_scale_init,
                            logit_scale_max=logit_scale_max,
                            score_bias_init=score_bias_init,
                            alpha_init=alpha_init,
                        )
                        for channels in self.in_channels_list
                    ]
                )
                for _ in range(self.branch_count)
            ]
        )

    def _validate_features(
        self,
        feature_branches: Sequence[Sequence[Tensor]],
    ) -> None:
        if len(feature_branches) != self.branch_count:
            raise ValueError(
                f"Expected {self.branch_count} feature branches, got "
                f"{len(feature_branches)}"
            )
        if any(len(branch) == 0 for branch in feature_branches):
            raise ValueError("Feature branches must not be empty")
        batch_size = feature_branches[0][0].size(0)
        for branch_idx, branch in enumerate(feature_branches):
            if len(branch) != len(self.in_channels_list):
                raise ValueError(
                    f"Feature branch {branch_idx} has {len(branch)} levels, "
                    f"expected {len(self.in_channels_list)}"
                )
            for level_idx, (feat, expected_channels) in enumerate(
                zip(branch, self.in_channels_list)
            ):
                if feat.ndim != 4 or feat.size(1) != expected_channels:
                    raise ValueError(
                        f"Feature branch {branch_idx}, level {level_idx} "
                        f"must have shape [B, {expected_channels}, H, W], "
                        f"got {tuple(feat.shape)}"
                    )
                if feat.size(0) != batch_size:
                    raise ValueError(
                        "All feature levels and branches must share the "
                        "same batch size"
                    )

    def _build_visual_tokens(
        self,
        branch_idx: int,
        branch: Sequence[Tensor],
    ) -> Tensor:
        tokens = []
        for level_idx, feat in enumerate(branch):
            visual_map = self.visual_context_projections[
                branch_idx
            ][level_idx](feat)
            visual_map = F.adaptive_max_pool2d(
                visual_map, (self.pool_size, self.pool_size)
            )
            level_tokens = visual_map.flatten(2).transpose(1, 2)
            token_type = (
                self.modality_embeddings[branch_idx]
                + self.level_embeddings[branch_idx, level_idx]
            ).to(dtype=level_tokens.dtype)
            tokens.append(level_tokens + token_type.view(1, 1, -1))
        return torch.cat(tokens, dim=1)

    def _build_context_prompts(
        self,
        branch_idx: int,
        branch: Sequence[Tensor],
        base_prompts: Tensor,
    ) -> Tensor:
        visual_tokens = self._build_visual_tokens(branch_idx, branch)
        text_prompts = base_prompts.to(
            device=visual_tokens.device,
            dtype=visual_tokens.dtype,
        )
        text_prompts = text_prompts.unsqueeze(0).expand(
            visual_tokens.size(0), -1, -1
        )
        attended_prompts, _ = self.image_prompt_attentions[branch_idx](
            query=self.prompt_queries[branch_idx](text_prompts),
            key=self.visual_keys[branch_idx](visual_tokens),
            value=self.visual_values[branch_idx](visual_tokens),
            need_weights=False,
        )
        scale = self.context_scales[branch_idx].to(
            dtype=attended_prompts.dtype
        )
        return text_prompts + scale * self.prompt_outputs[branch_idx](
            attended_prompts
        )

    def _get_batch_input_shape(self, batch_data_samples) -> Tuple[int, int]:
        if not batch_data_samples:
            raise ValueError(
                "batch_data_samples are required for prompt supervision"
            )
        shape = batch_data_samples[0].metainfo.get(
            "batch_input_shape",
            batch_data_samples[0].metainfo.get("pad_shape"),
        )
        if shape is None:
            shape = batch_data_samples[0].metainfo.get("img_shape")
        if shape is None or len(shape) < 2:
            raise ValueError(
                "batch_input_shape, pad_shape, or img_shape is required "
                "to build prompt targets"
            )
        return int(shape[0]), int(shape[1])

    def _rasterize_polygon(
        self,
        target: Tensor,
        batch_idx: int,
        class_idx: int,
        polygon: Tensor,
        valid_height: int,
        valid_width: int,
    ) -> None:
        x_min = max(int(torch.floor(polygon[:, 0].min()).item()), 0)
        y_min = max(int(torch.floor(polygon[:, 1].min()).item()), 0)
        x_max = min(
            int(torch.ceil(polygon[:, 0].max()).item()), valid_width - 1
        )
        y_max = min(
            int(torch.ceil(polygon[:, 1].max()).item()), valid_height - 1
        )
        if x_max < x_min or y_max < y_min:
            return

        ys = torch.arange(
            y_min, y_max + 1, device=target.device, dtype=polygon.dtype
        )
        xs = torch.arange(
            x_min, x_max + 1, device=target.device, dtype=polygon.dtype
        )
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        points = torch.stack([grid_x + 0.5, grid_y + 0.5], dim=-1)

        next_polygon = torch.roll(polygon, shifts=-1, dims=0)
        edges = next_polygon - polygon
        relative = points.unsqueeze(0) - polygon.view(4, 1, 1, 2)
        cross = (
            edges[:, 0].view(4, 1, 1) * relative[..., 1]
            - edges[:, 1].view(4, 1, 1) * relative[..., 0]
        )
        inside = (cross >= -self.mask_eps).all(dim=0) | (
            cross <= self.mask_eps
        ).all(dim=0)

        region = target[
            batch_idx,
            class_idx,
            y_min : y_max + 1,
            x_min : x_max + 1,
        ]
        target[
            batch_idx,
            class_idx,
            y_min : y_max + 1,
            x_min : x_max + 1,
        ] = torch.maximum(region, inside.to(dtype=target.dtype))

        if not bool(inside.any()):
            center = polygon.mean(dim=0)
            center_x = int(torch.floor(center[0]).item())
            center_y = int(torch.floor(center[1]).item())
            if (
                0 <= center_x < valid_width
                and 0 <= center_y < valid_height
            ):
                target[batch_idx, class_idx, center_y, center_x] = 1.0

    def _build_class_targets(
        self,
        batch_data_samples,
        device: torch.device,
    ) -> Tuple[Tensor, Tensor]:
        batch_height, batch_width = self._get_batch_input_shape(
            batch_data_samples
        )
        target = torch.zeros(
            (
                len(batch_data_samples),
                self.num_classes,
                batch_height,
                batch_width,
            ),
            device=device,
            dtype=torch.float32,
        )
        valid_mask = torch.zeros(
            (len(batch_data_samples), 1, batch_height, batch_width),
            device=device,
            dtype=torch.float32,
        )

        for batch_idx, data_sample in enumerate(batch_data_samples):
            img_shape = data_sample.metainfo.get(
                "img_shape", (batch_height, batch_width)
            )
            valid_height = min(int(img_shape[0]), batch_height)
            valid_width = min(int(img_shape[1]), batch_width)
            valid_mask[
                batch_idx, :, :valid_height, :valid_width
            ] = 1.0

            gt_instances = getattr(data_sample, "gt_instances", None)
            if gt_instances is None:
                continue
            bboxes = gt_instances.get("bboxes", None)
            labels = gt_instances.get("labels", None)
            if bboxes is None or labels is None:
                continue
            if hasattr(bboxes, "tensor"):
                bboxes = bboxes.tensor
            bboxes = bboxes.to(device=device, dtype=torch.float32)
            labels = labels.to(device=device, dtype=torch.long)
            if bboxes.numel() == 0:
                continue
            if bboxes.size(0) != labels.numel():
                raise ValueError(
                    "Prompt target bboxes and labels have different sizes: "
                    f"{bboxes.size(0)} vs {labels.numel()}"
                )
            if bboxes.size(-1) == 5:
                polygons = rbox2qbox(bboxes).view(-1, 4, 2)
            elif bboxes.size(-1) == 8:
                polygons = bboxes.view(-1, 4, 2)
            else:
                raise ValueError(
                    "Prompt supervision expects 5D rotated boxes or 8D "
                    f"quadrilateral boxes, got {bboxes.size(-1)} values"
                )

            for polygon, label in zip(polygons, labels):
                class_idx = int(label.item())
                if not 0 <= class_idx < self.num_classes:
                    raise ValueError(
                        f"GT class index {class_idx} is outside the "
                        f"configured range [0, {self.num_classes})"
                    )
                self._rasterize_polygon(
                    target=target,
                    batch_idx=batch_idx,
                    class_idx=class_idx,
                    polygon=polygon,
                    valid_height=valid_height,
                    valid_width=valid_width,
                )
        return target, valid_mask

    def _branch_prompt_loss(
        self,
        logits_per_level: Sequence[Tensor],
        full_target: Tensor,
        full_valid_mask: Tensor,
    ) -> Tensor:
        if len(logits_per_level) != len(self.in_channels_list):
            raise ValueError(
                "Prompt logits must contain one tensor per feature level"
            )

        weighted_loss = full_target.new_zeros(())
        weight_sum = sum(self.prompt_loss_level_weights)
        for level_idx, (class_logits, level_weight) in enumerate(
            zip(logits_per_level, self.prompt_loss_level_weights)
        ):
            if class_logits.ndim != 4:
                raise ValueError(
                    f"Prompt logits at level {level_idx} must be 4D, got "
                    f"{tuple(class_logits.shape)}"
                )
            if class_logits.size(1) != self.num_classes:
                raise ValueError(
                    f"Prompt logits at level {level_idx} have "
                    f"{class_logits.size(1)} classes, expected "
                    f"{self.num_classes}"
                )
            target = F.adaptive_max_pool2d(
                full_target, class_logits.shape[-2:]
            )
            valid_mask = F.interpolate(
                full_valid_mask,
                size=class_logits.shape[-2:],
                mode="nearest",
            )
            logits_float = class_logits.float()
            probability = torch.sigmoid(logits_float)
            pt = target * probability + (1.0 - target) * (
                1.0 - probability
            )
            alpha_factor = (
                target * self.prompt_focal_alpha
                + (1.0 - target) * (1.0 - self.prompt_focal_alpha)
            )
            focal_weight = alpha_factor * (1.0 - pt).pow(
                self.prompt_focal_gamma
            )
            bce_loss = F.binary_cross_entropy_with_logits(
                logits_float, target, reduction="none"
            )
            loss_map = bce_loss * focal_weight
            denominator = (target * valid_mask).sum().clamp_min(1.0)
            level_loss = (loss_map * valid_mask).sum() / denominator
            weighted_loss = weighted_loss + level_loss * level_weight
        return weighted_loss / weight_sum

    def loss(
        self,
        prompt_info: Dict[str, Tuple[Tensor, ...]],
        batch_data_samples,
    ) -> Dict[str, Tensor]:
        required_keys = ("vis_logits", "ir_logits")
        missing = [key for key in required_keys if key not in prompt_info]
        if missing:
            raise KeyError(
                f"prompt_info is missing required keys: {missing}"
            )

        first_logits = prompt_info["vis_logits"][0]
        full_target, full_valid_mask = self._build_class_targets(
            batch_data_samples=batch_data_samples,
            device=first_logits.device,
        )
        vis_loss = self._branch_prompt_loss(
            prompt_info["vis_logits"], full_target, full_valid_mask
        )
        ir_loss = self._branch_prompt_loss(
            prompt_info["ir_logits"], full_target, full_valid_mask
        )
        branch_scale = 0.5 * self.prompt_loss_weight
        return {
            "loss_prompt_vis": vis_loss * branch_scale,
            "loss_prompt_ir": ir_loss * branch_scale,
        }

    def forward(
        self,
        feats_vis: Sequence[Tensor],
        feats_ir: Sequence[Tensor],
        return_prompt_info: bool = False,
    ):
        feature_branches = (tuple(feats_vis), tuple(feats_ir))
        self._validate_features(feature_branches)

        base_prompts = self.prompt_encoder()

        outputs = []
        branch_logits = []
        for branch_idx, branch in enumerate(feature_branches):
            context_prompts = self._build_context_prompts(
                branch_idx=branch_idx,
                branch=branch,
                base_prompts=base_prompts,
            )
            branch_outputs = []
            level_logits = []
            for level_idx, feat in enumerate(branch):
                guided_feat, class_logits = self.branch_level_enhancers[
                    branch_idx
                ][level_idx](
                    feat, context_prompts
                )
                branch_outputs.append(guided_feat)
                level_logits.append(class_logits)
            outputs.append(tuple(branch_outputs))
            branch_logits.append(tuple(level_logits))

        if return_prompt_info:
            prompt_info = {
                "vis_logits": branch_logits[0],
                "ir_logits": branch_logits[1],
            }
            return outputs[0], outputs[1], prompt_info
        return outputs[0], outputs[1]
