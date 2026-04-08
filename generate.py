import random
import math

def generate_text(model, stoi, itos, seed_text, max_len=100, temperature=0.8):
    context_len = model.context_len
    seed_tokens = [stoi.get(ch, 0) for ch in seed_text]
    if len(seed_tokens) < context_len:
        seed_tokens = [0] * (context_len - len(seed_tokens)) + seed_tokens
    tokens = seed_tokens[-context_len:]
    generated = list(seed_text)

    for _ in range(max_len):
        probs = model.forward(tokens)
        
        # 1. Clamp to prevent NaN/Inf from raw softmax
        safe_probs = [max(1e-9, min(p, 1.0)) for p in probs]
        
        # 2. Temperature scaling
        temp = max(temperature, 1e-7)
        scaled = [p ** (1.0 / temp) for p in safe_probs]
        
        # 3. Normalize safely
        total = sum(scaled)
        if total > 0 and math.isfinite(total):
            probs = [s / total for s in scaled]
        else:
            probs = [1.0 / len(scaled)] * len(scaled)
            
        # 4. Final safety check for Python 3.13+
        probs = [max(0.0, p) for p in probs]
        total = sum(probs)
        if total > 0:
            probs = [p / total for p in probs]
        else:
            probs = [1.0 / len(probs)] * len(probs)

        next_id = random.choices(range(len(probs)), weights=probs, k=1)[0]
        next_char = itos.get(next_id, '')
        generated.append(next_char)
        tokens.append(next_id)
        tokens = tokens[-context_len:]

        if next_char in '.\n' and len(generated) > len(seed_text) + 10:
            break

    return ''.join(generated)
