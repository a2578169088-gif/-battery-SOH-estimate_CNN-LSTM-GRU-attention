import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super(SelfAttention, self).__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale
        attn_weights = F.softmax(scores, dim=-1)

        context = torch.bmm(attn_weights, V)

        attn_weights_for_pooling = F.softmax(self.query(x).mean(dim=-1, keepdim=True), dim=1)
        pooled = torch.bmm(attn_weights_for_pooling.transpose(1, 2), context).squeeze(1)

        return pooled


class CNNBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        use_batchnorm: bool = True
    ):
        super(CNNBlock, self).__init__()

        layers = []
        layers.append(nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=kernel_size // 2
        ))

        if use_batchnorm:
            layers.append(nn.BatchNorm1d(out_channels))

        layers.append(nn.ReLU())

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNBiLSTMAttention(nn.Module):
    def __init__(self, config: Dict):
        super(CNNBiLSTMAttention, self).__init__()

        model_config = config['model']
        data_config = config['data']

        self.feature_dim = data_config['feature_dim']
        self.seq_len = data_config['seq_len']

        self.cnn_layers = model_config['cnn_layers']
        self.cnn_channels = model_config['cnn_channels']
        self.kernel_size = model_config['kernel_size']
        self.lstm_hidden = model_config['lstm_hidden']
        self.lstm_layers = model_config['lstm_layers']
        self.bidirectional = model_config.get('bidirectional', True)
        self.dropout = model_config['dropout']
        self.use_batchnorm = model_config['use_batchnorm']
        self.fc_hidden = model_config['fc_hidden']

        self.lstm_output_dim = self.lstm_hidden * 2 if self.bidirectional else self.lstm_hidden

        self.cnn_blocks = nn.ModuleList()
        in_channels = self.feature_dim
        for i in range(self.cnn_layers):
            self.cnn_blocks.append(CNNBlock(
                in_channels, self.cnn_channels, self.kernel_size, self.use_batchnorm
            ))
            in_channels = self.cnn_channels

        self.lstm = nn.LSTM(
            input_size=self.cnn_channels,
            hidden_size=self.lstm_hidden,
            num_layers=self.lstm_layers,
            batch_first=True,
            bidirectional=self.bidirectional
        )

        self.dropout_layer = nn.Dropout(self.dropout)

        self.attention = SelfAttention(self.lstm_output_dim)

        self.fc1 = nn.Linear(self.lstm_output_dim, self.fc_hidden)
        self.fc2 = nn.Linear(self.fc_hidden, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)

        for cnn_block in self.cnn_blocks:
            x = cnn_block(x)

        x = x.transpose(1, 2)

        lstm_out, _ = self.lstm(x)

        lstm_out = self.dropout_layer(lstm_out)

        attn_out = self.attention(lstm_out)

        out = F.relu(self.fc1(attn_out))
        out = self.dropout_layer(out)
        out = self.fc2(out)

        return out


def build_model(config: Dict) -> CNNBiLSTMAttention:
    model = CNNBiLSTMAttention(config)
    return model


if __name__ == '__main__':
    import json

    with open('config.json', 'r', encoding='utf-8') as f:
        config = json.load(f)

    model = build_model(config)

    total_params, trainable_params = sum(p.numel() for p in model.parameters()), \
                                      sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {total_params} (可训练: {trainable_params})")

    x = torch.randn(32, 256, 5)
    y = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
