import argparse, os, torch, numpy as np
from src.model import TinyAE

def synth(n=5000, d=16, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(0,1,(n,d)).astype('float32')
    return X

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/model.pt")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    X = synth()
    model = TinyAE()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    X = torch.tensor(X)
    for _ in range(100):
        opt.zero_grad()
        recon = model(X)
        loss = loss_fn(recon, X)
        loss.backward(); opt.step()
    torch.save(model.state_dict(), args.out)
    print(f"Saved model to {args.out}")
