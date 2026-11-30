# AI-Architects Lab

Learning deep learning by building ideas from papers step by step.

## Transformer in PyTorch

An encoder-decoder Transformer based on [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017). The attention layers are written without `nn.Transformer` or `nn.MultiheadAttention`. Basic PyTorch layers such as `nn.Linear`, `nn.Embedding` and `nn.LayerNorm` are used.

## Notebooks

All notebooks are in the `Transformer/` folder. Read them in this order:

| Notebook | What it covers |
|---|---|
| `1_Embeddings.ipynb` | Token embeddings, scaled by the square root of the model size |
| `2_Positional_Encoding.ipynb` | Sinusoidal positional encoding |
| `3_Self_Attention.ipynb` | Scaled dot-product attention and masking in NumPy |
| `4_Multihead_Attention.ipynb` | Multi-head attention, padding and causal masks, attention plots |
| `5_FeedForward.ipynb` | Position-wise feed-forward network |
| `6_Transformer_Encoder.ipynb` | Encoder layer |
| `7_Transformer_Decoder.ipynb` | Decoder layer with self-attention and cross-attention |
| `Transformer.ipynb` | The full model in one notebook |

## A difference from the original paper

This code applies layer normalization **before** each sub-layer (pre-norm), with a final normalization after the stack. The original paper applies it after the residual connection (post-norm).

## Setup

You need Python 3.

```bash
git clone https://github.com/UzairNaeem3/AI-Architects_Lab.git
cd AI-Architects_Lab
pip install torch numpy matplotlib jupyter
cd Transformer
jupyter notebook
```

Start Jupyter inside `Transformer/`. The encoder and decoder notebooks load other notebooks with `%run`.

## Current status

- The code for the main Transformer parts is written.
- There is no training loop, dataset or evaluation yet.
- Package versions are not pinned.

## Known issues

- `Transformer.ipynb`: `create_masks` combines a Boolean mask with a float mask, so the full example can fail. The cross-attention mask also has the wrong shape.
- `7_Transformer_Decoder.ipynb`: the example self-attention mask is reversed.
- Some notebooks may not run from top to bottom yet.

## Next steps

- Fix the known issues
- Add tests for output shapes, causal masking and padding masking
- Train on a small task and report the results

## Reference

Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
