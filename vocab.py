import re

def build_vocab(text):
    # Simple word tokenization
    words = re.findall(r'[a-z]+|[.,!?;:\'\"]', text.lower())
    vocab = sorted(set(words))
    stoi = {w:i for i,w in enumerate(vocab)}
    itos = {i:w for w,i in stoi.items()}
    # Add unknown token
    if '<unk>' not in stoi:
        stoi['<unk>'] = len(stoi)
        itos[len(itos)] = '<unk>'
    return stoi, itos, len(stoi)

def make_dataset(text, stoi, context_len):
    words = re.findall(r'[a-z]+|[.,!?;:\'\"]', text.lower())
    data = [stoi.get(w, stoi['<unk>']) for w in words]
    X, y = [], []
    for i in range(len(data) - context_len):
        X.append(data[i:i+context_len])
        y.append(data[i+context_len])
    return X, y
