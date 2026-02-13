"""Custom model that combines transformer embeddings with engineered features."""

import torch
import torch.nn as nn
from transformers import AutoModel, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class TransformerWithFeatures(PreTrainedModel):
    """
    Transformer model that combines text embeddings with engineered features.

    Architecture:
    1. Text → Transformer → CLS token embedding
    2. Features → Linear layer
    3. Concatenate embeddings
    4. Classification head
    """

    def __init__(self, config, num_features: int = 0):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.num_features = num_features

        # Transformer encoder
        self.transformer = AutoModel.from_config(config)

        # Feature processing (if features are used)
        if num_features > 0:
            self.feature_projection = nn.Linear(num_features, 128)
            self.feature_dropout = nn.Dropout(0.1)
            classifier_input_dim = config.hidden_size + 128
        else:
            self.feature_projection = None
            classifier_input_dim = config.hidden_size

        # Classification head
        # DistilBERT uses 'dropout', BERT uses 'hidden_dropout_prob'
        dropout_prob = getattr(config, "hidden_dropout_prob", getattr(config, "dropout", 0.1))
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(classifier_input_dim, config.num_labels)

        # Initialize weights
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        features=None,
        labels=None,
        **kwargs
    ):
        # Get transformer outputs
        # DistilBERT doesn't support token_type_ids
        transformer_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None and hasattr(self.transformer.config, "type_vocab_size"):
            transformer_kwargs["token_type_ids"] = token_type_ids

        outputs = self.transformer(**transformer_kwargs)

        # Get CLS token embedding
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
        cls_embedding = self.dropout(cls_embedding)

        # Combine with features if provided
        if self.num_features > 0 and features is not None:
            # Project features
            feature_embedding = self.feature_projection(features)
            feature_embedding = self.feature_dropout(feature_embedding)

            # Concatenate
            combined = torch.cat([cls_embedding, feature_embedding], dim=1)
        else:
            combined = cls_embedding

        # Classify
        logits = self.classifier(combined)

        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def create_model(model_name: str, num_features: int = 0):
    """
    Create a model with optional feature integration.

    Args:
        model_name: Pretrained model name (e.g., "distilbert-base-uncased")
        num_features: Number of engineered features to include (0 = text only)

    Returns:
        Model instance
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_name, num_labels=2)

    if num_features > 0:
        config.num_features = num_features  # Persist so predict.py can auto-detect
        model = TransformerWithFeatures.from_pretrained(
            model_name,
            config=config,
            num_features=num_features,
            ignore_mismatched_sizes=True,
        )
    else:
        # Standard model without features
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
        )

    return model
