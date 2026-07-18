import torch


def load_model(ckpt_path, device=None):
    from .model import GPTLightningModule

    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    print(f"Loading model from {ckpt_path} to {device}...")
    model = GPTLightningModule.load_from_checkpoint(ckpt_path)
    model.to(device)
    model.eval()
    model.freeze()
    return model


def encode(arr):
    return " ".join(f"{i:<2}" for i in arr)


def decode_tokens(tokens, itos):
    return [itos[i] for i in tokens]