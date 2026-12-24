
from torch import optim
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from minbpe.minbpe import BasicTokenizer

Text = """Nobody said Jotaro Kujo was a nice guy. 
I beat the crap out of people, more than I have to. Some people are still in the hospital. 
I've had idiot teachers who like to talk big, so I taught them a lesson. And they never showed their face in class. 
If I go to a restrautant and the food is bad, I make it a policy to stiff them with the bill. 
But, even a bastard like me knows true evil when he sees it, true evil I those who use the weak to feed at their own gain. 
Especially an innocent woman. And that is what you have done isn't it. Now you stand gets to hide from the vitim, the law, and the consequences.
That's why, I'll judge you myself."""

t.manual_seed(42)

batch_size = 4
seq_len = 10
n_embed = 32
n_head = 4
block = 4
vocab_size = 1024
dropout = 0.2

tok = BasicTokenizer()
tok.load("Tok.model")

encoded = tok.encode(Text)

n = int(0.9*len(encoded))

t_encoded = t.tensor(encoded, dtype=t.long)

train = t_encoded[:n]
val = t_encoded[n:]

def get_batch(split):
    data = train if split == "train" else val
    ix = t.randint(len(data) - seq_len, (batch_size,))
    x = t.stack([data[i:i+seq_len] for i in ix])
    y = t.stack([data[i+1:i+seq_len+1] for i in ix])

    return x,y

xb, yb = get_batch("train")
f = t.tensor([0])

class Head(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.query_linear = nn.Linear(n_embed, n_heads, bias=True)
        self.key_linear = nn.Linear(n_embed, n_heads, bias=True)
        self.value_linear = nn.Linear(n_embed, n_heads, bias=True)
        self.register_buffer("trill", t.tril(t.ones(seq_len, seq_len)))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        query = self.query_linear(x) #(B,H,T,C)
        key = self.key_linear(x)
        value = self.value_linear(x)

        attention = query @ key.transpose(-2,-1) *C**-0.5
        wei = attention.masked_fill(self.trill[:T,:T] == 0, float("-inf"))
        soft = nn.Softmax(dim=-1)
        wei = soft(wei)
        wei = self.drop(wei)
        out = wei @ value

        return out

class Multihead(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embed)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = t.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.drop(out)

        return out


class FeedForward(nn.Module):
    def __init__(self,n_emd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_emd, 4* n_emd),
            nn.ReLU(),
            nn.Linear(4*n_emd, n_emd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_emd, n_head):
        super().__init__()
        head_size = n_emd // n_head
        self.sa = Multihead(n_head, head_size)
        self.ff = FeedForward(n_emd)
        self.ln1 = nn.LayerNorm(n_emd)
        self.ln2 = nn.LayerNorm(n_emd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

    
class Biamgram(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedd = nn.Embedding(vocab_size, n_embed)
        self.ln_head = nn.Linear(n_embed, vocab_size)
        self.postion = nn.Embedding(seq_len, n_embed)
        self.block = nn.Sequential(*[Block(n_embed, n_head=n_head) for _ in range(block)])
        self.ln = nn.LayerNorm(n_embed)
        self.lm = nn.Linear(n_embed, vocab_size)
        self.head = Head(n_embed)

    def forward(self,x,y=None):
        B, T = x.shape

        token_embed = self.embedd(x) #(B,T,C)
        pos_embed = self.postion(t.arange(T)) # (T,C)
        add  = token_embed + pos_embed
        add = self.block(add)
        add = self.ln(add)
        logits = self.ln_head(add) #(B,T,Vocab_size)
        

        if y is None:
            return logits
        else:
            B, T, C = logits.shape

            logits = logits.view(B*T,C)
            targets = y.view(B*T)
            loss = F.cross_entropy(logits, targets)
            return logits, loss

    def generate(self, idx, max_token=50):
        for _ in range(max_token):
            idx_c = idx[:, -seq_len:]

            logits = self(idx_c)
            logits = logits[:, -1, :]
            prob = F.softmax(logits, dim=-1)

            id_next = t.multinomial(prob, num_samples=1)
            idx = t.cat((idx, id_next), dim=1)

        return idx

m = Biamgram()

optimizer = optim.AdamW(m.parameters(), lr=1e-3)

for i in range(2000):
    x, y = get_batch("train")

    logits, loss = m.forward(x,y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(f'The loss is {loss}')


text = "The word is "
text_enc = tok.encode(text)
ix = t.tensor(text_enc).unsqueeze(0)

print(tok.decode(m.generate(ix)[0].tolist()))




