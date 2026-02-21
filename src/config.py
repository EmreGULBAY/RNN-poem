import torch

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_PATH = "data/poetry_foundation_poems.csv"
POEM_COLUMN = "Poem"

SEQ_LENGTH = 100
STRIDE = 1
BATCH_SIZE = 128
TRAIN_SPLIT = 0.8

EMBED_DIM = 64
HIDDEN_SIZE = 512
NUM_LAYERS = 2
DROPOUT = 0.3

EPOCHS = 80
LEARNING_RATE = 0.001
PATIENCE = 8