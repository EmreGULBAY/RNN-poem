import torch
import torch.nn as nn
import numpy as np
import random
from src.config import (SEED, DEVICE, EPOCHS, LEARNING_RATE, PATIENCE)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def train(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    best_val_loss = float('inf')
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    print(f"Starting training on {DEVICE} for up to {EPOCHS} epochs...\n")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            hidden = model.init_hidden(inputs.size(0), DEVICE)
            optimizer.zero_grad()
            output, _ = model(inputs, hidden)
            loss = criterion(output.view(-1, output.size(-1)), targets.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()
            train_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(f"  Epoch [{epoch+1}/{EPOCHS}] | Batch [{batch_idx+1}/{len(train_loader)}] | Batch Loss: {loss.item():.4f}")

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                hidden = model.init_hidden(inputs.size(0), DEVICE)
                output, _ = model(inputs, hidden)
                loss = criterion(output.view(-1, output.size(-1)), targets.view(-1))
                val_loss += loss.item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        scheduler.step(avg_val)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch [{epoch+1}/{EPOCHS}] COMPLETE | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f} | LR: {current_lr:.6f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            epochs_no_improve = 0
            torch.save(model.state_dict(), "best_model.pth")
            print(f"  >>> New best model saved (val loss: {avg_val:.4f})\n")
        else:
            epochs_no_improve += 1
            print(f"  >>> No improvement ({epochs_no_improve}/{PATIENCE})\n")
            if epochs_no_improve >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch+1}.")
                break

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    return history