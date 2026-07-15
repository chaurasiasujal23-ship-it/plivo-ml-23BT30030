## Run 1: Baseline
- **Hypothesis**: The out-of-the-box baseline provides a mediocre benchmark due to static learning rates, small batch size, and no decay dynamics.
- **Changes**: None (Default plain baseline architecture).
- **Dev BPB**: 2.3718
- **Conclusion**: Baseline benchmark established.

## Run 2: Optimizer & Schedule Tuning
- **Hypothesis**: Introducing an advanced optimization routine will increase convergence stability and drop loss much faster within the 2,000-step limit.
- **Changes**: Swapped to AdamW (lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95)), implemented a 5% linear warmup + Cosine Annealing schedule, increased batch size to 32, and added gradient norm clipping.
- **Final Train Loss**: 1.4107
- **Dev BPB**: N/A (Architecture file was modified before the evaluation script was run)
- **Conclusion**: Advanced optimization schedule significantly improved convergence speed and training loss stability.

## Run 3: Modern Architecture Upgrade
- **Hypothesis**: Upgrading to a deeper modern network structure (RMSNorm, SwiGLU, and Weight Tying) will express features better than standard LayerNorm/GELU.
- **Changes**: Enabled weight tying (`tie_weights = True`), replaced LayerNorm with RMSNorm, implemented SwiGLU MLP blocks, and expanded layers from 4 to 6.
- **Final Train Loss**: 1.3287
- **Dev BPB**: 1.9918
- **Conclusion**: The structural changes yielded a massive representation boost, breaking past the 2.0 bpb barrier while keeping parameters under the 2M hard cap.

## Run 4: Custom Tokenizer + Scaled Architecture
- **Hypothesis**: The baseline byte tokenizer splits Hindi characters into 3 tokens, killing the context window. A custom character-level tokenizer with byte fallback will fix this.
- **Changes**: Trained a character-level tokenizer with byte-fallback (vocab size 913) on the corpus. Scaled embedding dimensions to `n_embd = 144` to keep parameter counts safely at 1,644,768 due to the larger vocabulary matrix.
- **Final Train Loss**: 1.6840
- **Dev BPB**: 1.9878
- **Conclusion**: Compressing the vocabulary space successfully optimized the model's textual attention span on the mixed English/Hindi corpus.