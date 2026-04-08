import math, json, random

def init_matrix(rows, cols, scale=0.1):
    return [[random.gauss(0, scale) for _ in range(cols)] for _ in range(rows)]

class TinyLM:
    def __init__(self, vocab_size, context_len, embed_dim, hidden_dim, lr=0.05):
        self.lr = lr; self.vocab_size = vocab_size; self.context_len = context_len
        self.hidden_dim = hidden_dim; self.embed_dim = embed_dim
        self.emb = init_matrix(vocab_size, embed_dim)
        self.w1 = init_matrix(embed_dim * context_len, hidden_dim)
        self.b1 = [0.0]*hidden_dim; self.w2 = init_matrix(hidden_dim, hidden_dim)
        self.b2 = [0.0]*hidden_dim; self.wout = init_matrix(hidden_dim, vocab_size)
        self.bout = [0.0]*vocab_size

    def _relu(self, x): return [max(0.0, v) for v in x]
    def _relu_grad(self, x): return [1.0 if v > 0 else 0.0 for v in x]
    def _softmax(self, logits):
        # Numerical stability for softmax
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps)
        if s == 0: return [1.0/len(logits)] * len(logits)
        return [e/s for e in exps]

    def forward(self, x_ids):
        flat_emb = []; [flat_emb.extend(self.emb[tid]) for tid in x_ids]
        h1_pre = [sum(flat_emb[i]*self.w1[i][j] for i in range(len(flat_emb)))+self.b1[j] for j in range(self.hidden_dim)]
        h1 = self._relu(h1_pre)
        h2_pre = [sum(h1[i]*self.w2[i][j] for i in range(self.hidden_dim))+self.b2[j] for j in range(self.hidden_dim)]
        h2 = self._relu(h2_pre)
        logits = [sum(h2[i]*self.wout[i][j] for i in range(self.hidden_dim))+self.bout[j] for j in range(self.vocab_size)]
        self.cache = {'x_ids':x_ids, 'flat_emb':flat_emb, 'h1_pre':h1_pre, 'h1':h1, 'h2_pre':h2_pre, 'h2':h2}
        return self._softmax(logits)

    def train_step(self, x_ids, target_id):
        probs = self.forward(x_ids)
        # Clamp prob to prevent log(0)
        p_target = max(probs[target_id], 1e-9)
        loss = -math.log(p_target)
        
        c = self.cache
        d_logits = list(probs); d_logits[target_id] -= 1.0
        
        # --- Backprop Output ---
        for i in range(self.hidden_dim):
            for j in range(self.vocab_size): self.wout[i][j] -= self.lr * c['h2'][i] * d_logits[j]
        for j in range(self.vocab_size): self.bout[j] -= self.lr * d_logits[j]
        
        # --- Backprop Hidden 2 ---
        d_h2 = [sum(d_logits[j]*self.wout[i][j] for j in range(self.vocab_size)) for i in range(self.hidden_dim)]
        d_h2_pre = [d*g for d,g in zip(d_h2, self._relu_grad(c['h2_pre']))]
        for i in range(self.hidden_dim):
            for j in range(self.hidden_dim): self.w2[i][j] -= self.lr * c['h1'][i] * d_h2_pre[j]
        for j in range(self.hidden_dim): self.b2[j] -= self.lr * d_h2_pre[j]
        
        # --- Backprop Hidden 1 ---
        d_h1 = [sum(d_h2_pre[j]*self.w2[i][j] for j in range(self.hidden_dim)) for i in range(self.hidden_dim)]
        d_h1_pre = [d*g for d,g in zip(d_h1, self._relu_grad(c['h1_pre']))]
        
        flat_emb = c['flat_emb']
        for i in range(len(flat_emb)):
            for j in range(self.hidden_dim): self.w1[i][j] -= self.lr * flat_emb[i] * d_h1_pre[j]
        for j in range(self.hidden_dim): self.b1[j] -= self.lr * d_h1_pre[j]
        
        # --- Backprop Embeddings ---
        d_flat_emb = [sum(d_h1_pre[j] * self.w1[i][j] for j in range(self.hidden_dim)) for i in range(len(flat_emb))]
        ed = self.embed_dim
        for idx, tid in enumerate(c['x_ids']):
            off = idx * ed
            for j in range(ed): 
                # Gradient Clipping: Prevent huge updates
                grad = d_flat_emb[off+j]
                if abs(grad) > 5.0: grad = 5.0 if grad > 0 else -5.0
                self.emb[tid][j] -= self.lr * grad
                
        return loss

    def save(self, model_path, vocab_path, stoi):
        state = {'lr':self.lr, 'vs':self.vocab_size, 'cl':self.context_len, 'hd':self.hidden_dim, 'ed':self.embed_dim, 'emb':self.emb, 'w1':self.w1, 'b1':self.b1, 'w2':self.w2, 'b2':self.b2, 'wout':self.wout, 'bout':self.bout}
        with open(model_path, 'w') as f: json.dump(state, f)
        with open(vocab_path, 'w') as f: json.dump(stoi, f)

    @classmethod
    def load(cls, model_path, vocab_path):
        with open(model_path, 'r') as f: s = json.load(f)
        with open(vocab_path, 'r') as f: stoi = json.load(f)
        m = cls(s['vs'], s['cl'], s['ed'], s['hd'], s['lr'])
        m.emb=s['emb']; m.w1=s['w1']; m.b1=s['b1']; m.w2=s['w2']; m.b2=s['b2']; m.wout=s['wout']; m.bout=s['bout']
        return m, stoi
