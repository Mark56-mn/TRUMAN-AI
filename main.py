import random, os, sys, time, json
import urllib.request, re
from model import TinyLM
from generate import generate_text

MODEL_FILE = 'truman_model.json'
VOCAB_FILE = 'truman_vocab.json'
CORPUS_FILE = 'corpus.txt'
MAX_CHARS = 100000
EPOCHS = 15
BATCH_SIZE = 5000  # Smaller batch = more stable
LR_START = 0.01    # Lower starting LR

def get_text():
    if not os.path.exists(CORPUS_FILE):
        print("Downloading corpus...")
        url = 'https://www.gutenberg.org/cache/epub/11/pg11.txt'
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                raw = r.read().decode('utf-8', errors='ignore')
            s = raw.find("*** START OF THE PROJECT GUTENBERG")
            e = raw.find("*** END OF THE PROJECT GUTENBERG")
            text = raw[s:e].strip().lower() if s != -1 and e != -1 else raw.lower()
            # Keep only letters, spaces, and basic punctuation
            text = re.sub(r'[^a-z .,!?\'\n]', '', text)
            text = re.sub(r'\n{3,}', '\n\n', text)
            with open(CORPUS_FILE, 'w', encoding='utf-8') as f:
                f.write(text)
            print(f"Saved {len(text)//1024} KB")
        except Exception as ex:
            print(f"Error: {ex}"); sys.exit(1)
    else:
        with open(CORPUS_FILE, 'r', encoding='utf-8') as f:
            text = f.read()
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
    return text

def build_vocab(text):
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos, len(chars)

def make_dataset(text, stoi, ctx):
    data = [stoi[ch] for ch in text if ch in stoi]
    return [(data[i:i+ctx], data[i+ctx]) for i in range(len(data)-ctx)]

def train():    text = get_text()
    stoi, itos, vs = build_vocab(text)
    ctx = 5
    full_ds = make_dataset(text, stoi, ctx)
    print(f"Building TRUMAN | Seqs: {len(full_ds)} | Vocab: {vs}")
    model = TinyLM(vs, ctx, embed_dim=16, hidden_dim=32, lr=LR_START)
    print("Training TRUMAN (Stable Mode)...")
    
    t_start = time.time()
    for ep in range(EPOCHS):
        batch = full_ds[:]
        random.shuffle(batch)
        batch = batch[:min(BATCH_SIZE, len(batch))]
        model.lr = LR_START * (0.95 ** ep)
        total_loss = 0.0
        for i, (x, y) in enumerate(batch):
            loss = model.train_step(x, y)
            if math.isnan(loss) or math.isinf(loss):
                print(f"\n⚠️  NaN detected at Ep {ep+1}. Stopping.")
                break
            total_loss += loss
            if i % 1000 == 0:
                elapsed = time.time() - t_start
                prog = (ep * len(batch) + i) / max(1, EPOCHS * len(batch))
                eta = (elapsed / max(prog, 0.001)) * (1 - prog)
                sys.stdout.write(f"\r  Ep {ep+1}/{EPOCHS} | {i+1}/{len(batch)} | Loss: {total_loss/max(i+1,1):.3f} | ETA: {eta:.0f}s")
                sys.stdout.flush()
        
        avg = total_loss / max(1, len(batch))
        print(f"\n  Done Ep {ep+1}/{EPOCHS} | Loss: {avg:.3f}")
        if avg < 1.0 and ep > 5: break

    model.save(MODEL_FILE, VOCAB_FILE, stoi)
    print("Training complete!")
    return model, stoi, itos

def chat(model, stoi, itos):
    print("\n" + "="*40)
    print("TRUMAN AI ONLINE")
    print("Type to continue. 'quit' to exit.")
    print("="*40)
    while True:
        try:
            prompt = input("\nYou: ").lower()
            if prompt.strip() in ['quit', 'exit', 'q']: break
            if not prompt.strip(): continue
            print("TRUMAN: ", end="", flush=True)
            resp = generate_text(model, stoi, itos, prompt, max_len=100, temperature=0.8)
            new = resp[len(prompt):] if resp.startswith(prompt) else resp
            print(new.strip())        except (EOFError, KeyboardInterrupt):
            print("\nShutting down."); break

def main():
    if os.path.exists(MODEL_FILE) and os.path.exists(VOCAB_FILE):
        print("Model found. Loading...")
        model, stoi = TinyLM.load(MODEL_FILE, VOCAB_FILE)
        itos = {v: k for k, v in stoi.items()}
        chat(model, stoi, itos)
    else:
        print("First run. Training TRUMAN...")
        model, stoi, itos = train()
        chat(model, stoi, itos)

if __name__ == "__main__":
    main()
