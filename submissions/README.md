# Submissions

- **[Linden-4B](https://huggingface.co/OrilinZ/Linden-4B/tree/5f9403c0e40b5dbd2ee7745cadf9b8821f862931)** (Text and Vision). Public v0.3 indices were 70.07 and 76.53885639616787. [Engine, predictions and settings](https://huggingface.co/datasets/OrilinZ/Linden-4B-Decision-Index-results/tree/ca8f98a9d0b99f9cb11c68d6e43c736cbf9b9366). Both panels used `linden_engine:Linden64K` on NVIDIA L20Z with two processes per GPU, shared state, 65,536 tokens, at most 1,638,400 pixels per image, temperature 1.0, BF16 backbone compute, FP32 heads and 128-query math SDPA.
