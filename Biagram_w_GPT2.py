import torch
from GPT_2 import GPT, Crossentropy, Softmax
from My_adamw import AdamW
from minbpe.minbpe import BasicTokenizer
#from Data_extraction import text_seq

batch_size = 4
n_emds = 32
n_heads = 4
blocks = 4
seq_len = 10
vocab_size = 1024

Test_text = """Nobody said Jotaro Kujo was a nice guy. 
I beat the crap out of people, more than I have to. Some people are still in the hospital. 
I've had idiot teachers who like to talk big, so I taught them a lesson. And they never showed their face in class. 
If I go to a restrautant and the food is bad, I make it a policy to stiff them with the bill. 
But, even a bastard like me knows true evil when he sees it, true evil I those who use the weak to feed at their own gain. 
Especially an innocent woman. And that is what you have done isn't it. Now you stand gets to hide from the vitim, the law, and the consequences.
That's why, I'll judge you myself."""

tokenizer = BasicTokenizer()
tokenizer.load("Tok.model")
encoded = tokenizer.encode(Test_text)

n = int(0.9*len(encoded))

t_encoded = torch.tensor(encoded, dtype=torch.long)

train = t_encoded[:n]
val = t_encoded[n:]

def get_batch(split):
    data = train if split == "train" else val
    ix = torch.randint(len(data) - seq_len, (batch_size,))
    x = torch.stack([data[i:i+seq_len] for i in ix])
    y = torch.stack([data[i+1:i+seq_len+1] for i in ix])

    return x,y

model = GPT(vocab_size, blocks, n_emds, n_heads, seq_len)

loss_function = Crossentropy()

s = Softmax()

def generate(model,idx, max_token=50):
    for _ in range(max_token):
        idx_co = idx[:, -seq_len:]
        logits = model.forward(idx_co)
        logits = logits[:,-1,:]
        prob = s.forward(logits,-1)

        idx_next = torch.multinomial(prob, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)

    return idx

optimzer = AdamW(model)
for i in range(2000):
    x, y = get_batch("train")

    logits = model.forward(x)
    loss = loss_function.forward(logits, y)
    grad = loss_function.backaward()
    model.backward(grad)
    optimzer.step()
    optimzer.zero()

print(f'The loss is {loss}')
text = "The word is "
enc = tokenizer.encode(text)
idx = torch.tensor(enc).unsqueeze(0)
print(tokenizer.decode(generate(model, idx)[0].tolist()))