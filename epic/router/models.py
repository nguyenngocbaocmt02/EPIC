from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import nn

from transformers import AutoModel, AutoTokenizer


class MiniLMQuestionEncoder(nn.Module):

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        max_length: int = 512,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name)
        if not trainable:
            for param in self.transformer.parameters():
                param.requires_grad = False

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        first_param = next(self.parameters(), None)
        if first_param is not None:
            device = first_param.device
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if len(texts) == 0:
            hidden_size = self.transformer.config.hidden_size
            return torch.empty((0, hidden_size), device=device)
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        outputs = self.transformer(**encoded)
        hidden = outputs.last_hidden_state
        attention = encoded["attention_mask"].unsqueeze(-1)
        summed = torch.sum(hidden * attention, dim=1)
        counts = torch.clamp(attention.sum(dim=1), min=1e-9)
        return summed / counts


class QuestionProjector(nn.Module):
    def __init__(self, input_dim: int, projection_dim: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or max(256, projection_dim * 2)
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projected = self.net(features)
        return nn.functional.normalize(projected, dim=-1)


class RouterScoringModel(nn.Module):

    def __init__(
        self,
        question_encoder: MiniLMQuestionEncoder,
        projector: QuestionProjector,
        num_methods: int,
        *,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.question_encoder = question_encoder
        self.projector = projector
        self.temperature = nn.Parameter(torch.tensor(float(temperature)))
        self.method_embeddings = nn.Parameter(
            torch.randn(num_methods, projector.net[-1].out_features)
        )
        nn.init.xavier_uniform_(self.method_embeddings)

    def encode_questions(self, texts: Sequence[str]) -> torch.Tensor:
        features = self.question_encoder(texts)
        return self.projector(features)

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        question_embeddings = self.encode_questions(texts)
        return self.logits_from_embeddings(question_embeddings)

    def logits_from_embeddings(self, question_embeddings: torch.Tensor) -> torch.Tensor:
        question_embeddings = nn.functional.normalize(question_embeddings, dim=-1)
        method_embeddings = nn.functional.normalize(self.method_embeddings, dim=-1)
        temperature = torch.clamp(self.temperature, min=1e-3)
        return (question_embeddings @ method_embeddings.t()) / temperature

    def similarity_scores(self, question_embeddings: torch.Tensor) -> torch.Tensor:
        logits = self.logits_from_embeddings(question_embeddings)
        return torch.exp(logits)
