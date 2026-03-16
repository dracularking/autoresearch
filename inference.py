"""
Inference script for trained GPT model.
Usage: python inference.py --prompt "你的输入文本"
"""

import argparse
import torch
from prepare import Tokenizer, MAX_SEQ_LEN
from model import GPT, GPTConfig


def load_model(checkpoint_path="models/checkpoint.pt", device="cuda"):
    """Load trained model from checkpoint."""
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = GPTConfig(**checkpoint['config'])
    print(f"Model config: {config}")

    model = GPT(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Model loaded! Parameters: {checkpoint['num_params']:,}")
    print(f"Training val_bpb: {checkpoint['val_bpb']:.6f}")
    print(f"Training steps: {checkpoint['step']}")

    return model, config


def generate(model, tokenizer, prompt, max_new_tokens=100, temperature=1.0, top_k=40, device="cuda"):
    """Generate text from prompt."""
    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    if isinstance(input_ids[0], list):
        input_ids = input_ids[0]

    x = torch.tensor([input_ids], dtype=torch.long, device=device)

    print(f"\nPrompt: {prompt}")
    print(f"Input tokens: {input_ids}")
    print(f"Generating {max_new_tokens} new tokens...\n")
    print("=" * 50)

    # Generate
    with torch.no_grad():
        for i in range(max_new_tokens):
            # Truncate if too long
            if x.size(1) >= MAX_SEQ_LEN:
                x = x[:, -MAX_SEQ_LEN+1:]

            # Forward pass
            logits = model(x)
            logits = logits[:, -1, :]  # Last token

            # Apply temperature
            logits = logits / temperature

            # Top-k sampling
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')

            # Sample
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append
            x = torch.cat([x, next_token], dim=1)

            # Print generated token
            token_id = next_token.item()
            token_text = tokenizer.decode([token_id])
            print(token_text, end='', flush=True)

    print("\n" + "=" * 50)

    # Decode full output
    output_ids = x[0].tolist()
    full_text = tokenizer.decode(output_ids)

    return full_text


def main():
    parser = argparse.ArgumentParser(description="GPT Inference")
    parser.add_argument("--prompt", type=str, default="Hello world", help="Input prompt")
    parser.add_argument("--max-tokens", type=int, default=100, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling")
    parser.add_argument("--checkpoint", type=str, default="models/checkpoint.pt", help="Checkpoint path")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")

    # Load tokenizer
    tokenizer = Tokenizer.from_directory()
    print(f"Tokenizer vocab size: {tokenizer.get_vocab_size()}\n")

    # Load model
    model, config = load_model(args.checkpoint, device)

    # Generate
    full_text = generate(
        model, tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device
    )

    print(f"\nFull output:\n{full_text}")


if __name__ == "__main__":
    main()
