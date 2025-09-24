from src.model import TinyAE
def test_model_shapes():
    import torch
    m = TinyAE()
    out = m(torch.randn(2,16))
    assert out.shape == (2,16)
