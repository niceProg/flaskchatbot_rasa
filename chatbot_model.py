# chatbot_model.py
import torch
import torch.nn as nn

class ChatNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ChatNet, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x = [batch_size, seq_len=input_size] → perlu reshape ke 3D: (batch, seq_len, input_size)
        x = x.unsqueeze(1)  # Add sequence dim (now x.shape = [batch, 1, input_size])
        out, _ = self.rnn(x)
        out = out[:, -1, :]  # last timestep output
        out = self.fc(out)
        return out
