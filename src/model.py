import torch
import torch.nn as nn
from src.config import EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS, DROPOUT

class PoemRNN(nn.Module):
    def __init__(self, vocab_size):
        super(PoemRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM)
        self.lstm = nn.LSTM(
            input_size=EMBED_DIM,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT
        )
        self.fc = nn.Linear(HIDDEN_SIZE, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out)
        return out, hidden

    def init_hidden(self, batch_size, device):
        h0 = torch.zeros(NUM_LAYERS, batch_size, HIDDEN_SIZE).to(device)
        c0 = torch.zeros(NUM_LAYERS, batch_size, HIDDEN_SIZE).to(device)
        return (h0, c0)