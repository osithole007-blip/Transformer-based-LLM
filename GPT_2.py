import torch

n_emds = 32
vocab_size = 64
n_heads = 4
blocks = 6
seq_len = 8

torch.manual_seed(42)

class Dropout:
    def __init__(self, p=0.2, training=False):
        self.p = p
        self.training = training 

    def forward(self,x):
        if self.training == False:
            return x
        
        mask = torch.zeros_like(x).bernoulli_(1 - self.p)
        return x * mask / (1 - self.p)      

    def backward(self,grad):
        grad_mask = torch.zeros_like(grad).bernoulli_(1 - self.p)
        if self.training == False:
            return grad
        return grad * grad_mask
      
class Relu:
    def __init__(self):
        self.inputs = None

    def forward(self,inputs):
        self.inputs = inputs
        max_inputs = torch.maximum(torch.tensor(0), inputs)
        return max_inputs

    def backward(self,grad):
        return torch.maximum(torch.tensor(0),torch.sign(self.inputs)) * grad

class Embedding:
    def __init__(self, vocab_size, n_emd):
        self.embedding = torch.randn(vocab_size,n_emd)*0.02
        self.grad = torch.zeros_like(self.embedding)
        self.inputs = None

    def forward(self,x):
        self.inputs = x
        return self.embedding[self.inputs]

    def backward(self,grad):
        grad_embedd = torch.zeros_like(self.embedding)
        grad_embedd = grad_embedd.index_put_((self.inputs,),grad, accumulate=True)
        self.grad += grad_embedd
        return self.grad

class Learned:
    def __init__(self, seq_len, n_emd, vocab_size):
        self.seq_len = seq_len
        self.n_emd = n_emd
        self.token = Embedding(vocab_size,n_emd)
        self.L_embedding = Embedding(seq_len,n_emd)

        self.grad_token = None
        self.grad_L = None

    def forward(self,x):
        _,T = x.shape
        postion = self.L_embedding.forward(torch.arange(T))
        inputs = self.token.forward(x)
        return inputs + postion

    def backward(self, grad):
        self.grad_token = self.token.backward(grad)
        self.grad_L = self.L_embedding.backward(grad.sum(dim=0))

    def gradients(self):
        return [self.grad_L, self.grad_token]

class Softmax:
    def __init__(self):
        self.softmax = None
    def forward(self,x, dim):
        max_x = x.max(dim=dim, keepdim=True).values
        e = x - max_x 
        softmax = torch.exp(e) / torch.sum(torch.exp(e), dim=dim, keepdim=True)
        self.softmax = softmax

        return softmax

    def backward(self, grad):
        dl_da = grad * self.softmax
        grad = self.softmax * (grad - dl_da.sum(dim=-1, keepdim=True))
        return grad
   
class Crossentropy:
    def __init__(self):
        self.lse = None
        self.logits_flat = None
        self.labels_flat = None
        self.b = None
        self.t = None
        self.c = None

    def forward(self,logits, labels):
        assert len(logits.shape) == 3
        B,T,C = logits.shape

        logits_flat = logits.reshape(B*T,C)
        labels_flat = labels.reshape(B*T) 

        max_logits = torch.max(logits_flat, dim=-1, keepdim=True).values
        diff = logits_flat - max_logits

        lse = max_logits + torch.log(torch.sum(torch.exp(diff), dim=-1, keepdim=True))
        correct_logits =  logits_flat[torch.arange(B*T), labels_flat].unsqueeze(1)

        self.lse = lse
        self.labels_flat = labels_flat
        self.logits_flat = logits_flat
        self.b = B
        self.t = T
        self.c = C

        prob = correct_logits - lse

        result = -prob.mean()
        return result
    
    def backaward(self):
        s = Softmax().forward(self.logits_flat, -1)
        N = self.b * self.t
        one_hot = torch.zeros_like(self.logits_flat)
        one_hot[torch.arange(N), self.labels_flat] = 1

        gradient = (s - one_hot)/ N

        return gradient.reshape(self.b, self.t, self.c)

class Linear:
    def __init__(self, n_emb, vocab_size, include_bias=True):
        self.weights = torch.randn(n_emb,vocab_size) *0.02
        self.bias = torch.zeros(1, vocab_size) *0.02
        self.grad_w = torch.zeros_like(self.weights)
        self.grad_b = torch.zeros_like(self.bias)
        self.inputs = None
        self.include_bias = include_bias

    def forward(self,x):
        self.inputs = x
        if self.include_bias == True:
            return x @ self.weights + self.bias
        else:
            return  x @ self.weights

    def backward(self,grad):
        input_flat = self.inputs.reshape(-1, self.inputs.shape[-1])
        grad_flat = grad.reshape(-1, grad.shape[-1])

        grad_w =  input_flat.T @ grad_flat
        grad_input = grad @ self.weights.T

        self.grad_w += grad_w

        if self.include_bias == True:
            grad_bias = grad_flat.sum(dim=0, keepdim=True)
            self.grad_b += grad_bias
        
        return grad_input

    def parameters(self):
        if self.include_bias == True:
            return [self.weights, self.bias]
        else:
            return [self.weights]
    
    def gradients(self):
        if self.include_bias == True:
            return  [self.grad_w, self.grad_b]
        else:
            return [self.grad_w]

class LayerNorm:
    def __init__(self, n_emd):
        self.n_emd = n_emd
        self.gain = torch.ones(1, n_emd)
        self.bias = torch.zeros(1, n_emd)

        self.grad_gain = None
        self.grad_bias = None

        self.mean = None
        self.mu = None
        self.var = None
        self.std = None
        self.out = None

    def forward(self, x):
        esp = 1e-5
        mean = torch.mean(x, dim=-1, keepdim=True)
        mu = x - mean
        var = torch.mean(mu.square(), dim=-1, keepdim=True)
        std = (var + esp)**0.5
        out = self.gain *(mu/std) + self.bias

        self.mu = mu
        self.mean = mean
        self.var = var
        self.std = std
        self.out = out

        return out

    def backward(self,grad):
       
        x = self.mu / self.std
        hat = grad*x

        self.grad_bias = grad.sum(dim=(0,1), keepdim=True).squeeze(0)
        self.grad_gain = (hat).sum(dim=(0,1), keepdim=True).squeeze(0)

        dxhat = grad * self.gain

        dx = (self.std)**-1 * (dxhat - dxhat.mean(dim=-1, keepdim=True) - 
                               x* (dxhat*x).mean(dim=-1, keepdim=True))

        return dx

    def parameters(self):
        return [self.gain, self.bias]

    def gradients(self):
        return [self.grad_gain, self.grad_bias]
    
class Multihead:
    def __init__(self, n_emd, n_heads):
        self.head_size = n_emd // n_heads
        self.heads = n_heads

        self.grad_weight = torch.zeros(n_emds,n_emds)

        self.query_linear = Linear(n_emd,n_emd)
        self.keys_linear = Linear(n_emd,n_emd)
        self.value_linear = Linear(n_emd,n_emd)

        self.proj = Linear(n_emd, n_emd)
        self.soft = Softmax()
        self.drop = Dropout(training=True)

        self.query = None
        self.keys = None
        self.value = None
        self.attention = None

        self.dl_value = None
        self.dl_query = None
        self.dl_key = None

    def forward(self,x):
        query = self.query_linear.forward(x)
        keys = self.keys_linear.forward(x)
        value = self.value_linear.forward(x)

        B,T,C = x.shape
        query = torch.reshape(query, (B, T, self.heads, self.head_size))
        keys = torch.reshape(keys, (B, T, self.heads, self.head_size))
        value = torch.reshape(value, (B, T, self.heads, self.head_size))

        query = query.transpose(1,2)
        keys = keys.transpose(1,2)
        value = value.transpose(1,2)  

        attention = query @ keys.transpose(3,2)
        attention = attention / (keys.shape[-1])**0.5

        tril = torch.tril(torch.ones(T,T))

        attention = attention.masked_fill(tril == 0, float("-inf") )
        attention = self.soft.forward(attention, dim=-1)
        attention = self.drop.forward(attention)
    
        final = attention @ value

        final = final.transpose(2,1)
        final = torch.reshape(final, (B,T, C))
        final = self.proj.forward(final)
        final = self.drop.forward(final)

        self.query =  query
        self.keys = keys
        self.value = value
        self.attention = attention

        return final

    def backward(self,grad):
        B,T,C = grad.shape

        grad = self.drop.backward(grad)
        grad = self.proj.backward(grad)
        grad = torch.reshape(grad, (B,T, self.heads, self.head_size))
        grad = grad.transpose(1,2)

        d_value = torch.transpose(self.attention,3,2) @ grad

        d_attention = grad @ torch.transpose(self.value, 3,2)
        dattention_scores = self.drop.backward(d_attention)
        dattention_scores = self.soft.backward(d_attention) * (self.keys.shape[-1])**-0.5

        dkeys = dattention_scores.transpose(3,2) @ self.query
        dquery = dattention_scores @ self.keys

        dl_value = d_value.transpose(2,1)
        dl_query = dquery.transpose(2,1)
        dl_keys = dkeys.transpose(2,1)

        dl_value = torch.reshape(dl_value, (B,T,C))
        dl_query = torch.reshape(dl_query, (B,T,C))
        dl_keys = torch.reshape(dl_keys, (B,T,C))

        dl_keys = self.keys_linear.backward(dl_keys)
        dl_query = self.query_linear.backward(dl_query)
        dl_value = self.value_linear.backward(dl_value)

        grad_in = dl_value + dl_query + dl_keys

        self.dl_value = dl_value
        self.dl_key = dl_keys
        self.dl_query = dl_query

        return grad_in

    def parameters(self):
        return (self.query_linear.parameters() + self.keys_linear.parameters() + self.value_linear.parameters() + self.proj.parameters())

    def gradients(self):
        return (self.query_linear.gradients() + self.keys_linear.gradients() + self.value_linear.gradients() + self.proj.gradients())
    
class Feedforward:
    def __init__(self, n_emds):
        self.linear1 = Linear(n_emds, 4*n_emds)
        self.activation = Relu()
        self.linear2 = Linear(4*n_emds, n_emds)
        self.drop = Dropout(training=True)

    def forward(self,inputs):
        x = self.linear1.forward(inputs)
        x = self.activation.forward(x)
        x = self.drop.forward(x)
        x = self.linear2.forward(x)

        return x

    def backward(self,grad):
        out = self.linear2.backward(grad)
        out = self.drop.backward(out)
        out = self.activation.backward(out)
        out = self.linear1.backward(out)
        return out

    def parameters(self):
        return self.linear1.parameters() + self.linear2.parameters()

    def gradients(self):
        return self.linear1.gradients() + self.linear2.gradients() 

    def named(self):
        return [(type(p).__name__, p) for p in [self.linear1, self.drop, self.activation, self.linear2]]
    
class Transformerblock:
    def __init__(self, n_emds, n_heads, ln_pos = "pre"):
        self.ln = ln_pos

        self.multi = Multihead(n_emds, n_heads)
        self.layer = LayerNorm(n_emds)

        self.ffn = Feedforward(n_emds)
        self.layer2 = LayerNorm(n_emds)

    def forward(self,x):
        if self.ln == "pre":
            out = x + self.multi.forward(self.layer.forward(x))

            out = out + self.ffn.forward(self.layer2.forward(out))

        elif self.ln == "pos":
            out = x + self.multi.forward(x)
            out = self.layer.forward(out)

            out = out + self.ffn.forward(out)
            out = self.layer2.forward(out)

        return out
        
    def backward(self,grad):
        if self.ln == "pre":
            grad_out = grad + self.layer2.backward(self.ffn.backward(grad))
            grad_out = grad_out + self.layer.backward(self.multi.backward(grad_out))

        elif self.ln == "pos":
            grad_out = self.layer2.backward(grad)
            grad_out = grad_out + self.ffn.backward(grad_out)

            grad_out = self.layer.backward(grad_out)
            grad_out = grad_out + self.multi.backward(grad_out)

        return grad_out

    def parameters(self):
        return (self.multi.parameters() + self.ffn.parameters() + self.layer.parameters() + self.layer2.parameters())

    def gradients(self):
        return (self.multi.gradients() + self.ffn.gradients() + self.layer.gradients() + self.layer2.gradients())

    def named(self):
        return [(type(p).__name__, p) for p in [self.multi, self.layer, self.layer2]] + self.ffn.named()
    
class GPT:
    def __init__(self, vocab_size, blocks, n_emds, n_heads, seq_len, bias=False, ln_pos="pre"):
        self.vocab_size = vocab_size

        self.positional = Learned(seq_len,n_emds,vocab_size)
        self.decoder = [Transformerblock(n_emds,n_heads,ln_pos) for _ in range(blocks)]
        self.final_layer = LayerNorm(n_emds)
        self.final_linear = Linear(n_emds, vocab_size, bias)

    def forward(self,x):
        out_decoder = self.positional.forward(x)

        for decoder in self.decoder:
            out_decoder = decoder.forward(out_decoder)

        out_decoder = self.final_layer.forward(out_decoder)
        out_decoder = self.final_linear.forward(out_decoder)

        return out_decoder

    def backward(self,grad):
        grad_out = self.final_linear.backward(grad)
        grad_out = self.final_layer.backward(grad_out)

        for decoder_reversed in reversed(self.decoder):
            grad_out = decoder_reversed.backward(grad_out)

        grad_out = self.positional.backward(grad_out)
        return grad_out

    def parameters(self):
        param = list()
        param = [
            self.positional.L_embedding.embedding,
            self.positional.token.embedding
        ]
        for decoder in self.decoder:
            param += decoder.parameters()

        return self.final_layer.parameters() + self.final_linear.parameters() + param

    def named_modules(self):
        return [(type(p).__name__, p) for p in [self.positional, self.final_layer, self.final_linear]] + self.decoder[0].named()

    def gradients(self):
        grad = self.positional.gradients()

        for decoder in self.decoder:
            grad += decoder.gradients()

        return self.final_layer.gradients() + self.final_linear.gradients() +  grad

batch_size = 4
n_emds = 32
n_heads = 4
blocks = 4
seq_len = 10
vocab_size = 1024

model = GPT(vocab_size, blocks, n_emds, n_heads, seq_len)

for i in model.parameters():
    print(i.shape)