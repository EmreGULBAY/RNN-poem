import torch
import random
import numpy as np
from src.config import SEED, DEVICE
from src.dataset import get_dataloaders
from src.model import PoemRNN
from src.train import train

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def generate(model, seed_text, char2idx, idx2char, length=400, temperature=0.8):
    model.eval()
    chars = [char2idx[ch] for ch in seed_text.lower() if ch in char2idx]
    input_tensor = torch.tensor(chars, dtype=torch.long).unsqueeze(0).to(DEVICE)
    hidden = model.init_hidden(1, DEVICE)
    generated = seed_text

    with torch.no_grad():
        output, hidden = model(input_tensor, hidden)
        for _ in range(length):
            last_logits = output[0, -1, :] / temperature
            probs = torch.softmax(last_logits, dim=0).cpu().numpy()
            next_idx = np.random.choice(len(probs), p=probs)
            generated += idx2char[next_idx]
            next_input = torch.tensor([[next_idx]], dtype=torch.long).to(DEVICE)
            output, hidden = model(next_input, hidden)

    return generated

if __name__ == "__main__":
    train_loader, val_loader, chars, char2idx, idx2char = get_dataloaders()
    vocab_size = len(chars)
    print(f"Vocab size: {vocab_size} | Device: {DEVICE}")

    model = PoemRNN(vocab_size=vocab_size).to(DEVICE)
    history = train(model, train_loader, val_loader)

    model.load_state_dict(torch.load("best_model.pth"))
    poem = generate(model, seed_text="the moon", char2idx=char2idx, idx2char=idx2char)
    print("\n--- Generated Poem ---\n")
    print(poem)