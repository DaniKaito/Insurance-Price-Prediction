import torch.nn as nn

class insurancePredictionModel(nn.Module):
    def __init__(self, input_features):
        super().__init__()

        self.linear = nn.Linear(input_features, 1)
    
    def forward(self, x):
        x = self.linear(x)
        return x