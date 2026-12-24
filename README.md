# Transformer-based-LLM
## Introduction to transformers

A Transformer in machine learning is a neural network infrastructure used in various machine learning tasks, especially in natural language processing. It uses attention processes to identify the relationships between different tokens in a sequence, allowing it to capture more complex information more effectively.

For this investigation, Pytorch will be used to perform tensor operations and complex mathematical calculations involved in running the transformer model.
A GPT (Generative Pre-trained Transformer) is a language model that understands and generates human like text. It can predict the next token based on previous token.

For example, the sentence:

“Spider-Man is the”

The input text is then passed through a tokenizer, which is then converted into a series of token IDs. These IDs are then converted into a tensor. The initial shape of the tensor is (T, ) which is the sequence length. A batch dimension is then added to the tensor changing the shape of the tensor from (T,) to (B,T), where B represents the number of sequences in the batch.
The tensor is then passed into the GPT model, where it is converted into embeddings and positional embeddings of the tensor is added to it. This is then passed into the Transformer blocks to be processed.

### Forward and Backward pass
The forward pass takes a input tensor of token IDs and processes it through multiple layers within a model to produce logits (score for every token in the vocabulary for each position). The forward pass is used for training and prediction of tokens.

The backward pass uses the gradient produced by the loss function (cross entropy for transformers) to move backward within the model; using the chain rule to calculate the gradients for each layer’s parameters. An optimizer (AdamW here) is then used to update the parameter.


## Layers of transformer
The hyper-parameters used for this investigation are:
- Vocab_size – Number of unique tokens the tokenizer knows.
- n_emds – The size of the vector representing each token.
- n_heads – Number of heads in Multi attention layer
- blocks – Number of transformer blocks.
- seq_len – The maximum number of tokens the model can look at.

### Embedding Layer
The first layer of a transformer is the embedding layer. The embedding layer converts high-dimensional data into lower-dimensional numerical vectors that capture meaningful patterns. It helps the transformer process complex data more efficiently. They are a learnable numerical vector that are updated through the backward pass, which is backpropagation.

The parameters used:
- Vocab_size 
- N_emd
  
### Forward pass
The forward pass performs an embedding lookup; it takes an input tensor containing token IDs and they are used to retrieve their corresponding embedding vectors from the embedding matrix. The embedding matrix will have a shape of (vocab_size, n_emd). When the input tensor of size (B,T) is passed in as E[x], where E is embedding matrix and x is the input tensor, the resulting shape will be (B,T,C) – where C is the vocab_size. 

### Backward pass
When performing backward pass of a layer, the resulting shape must be equal to the shape of the forward pass. It distributes the gradients from the output back into the corresponding rows of the embedding matrix. This is done with scatter-add, where gradients are accumulated into the rows associated with each token ID.

## Positional embedding
The second layer is the positional embedding layer. Positional encoding describes the position of a token in a sequence. It tells the model where each token is in a sequence where each token is given a unique positional information.

The parameters used:
- Seq_len
- N_emd
- Vocab_size
  
### Forward pass
The positional embedding layer creates a learnable matrix using the seq_len and n_emd parameters. It then uses the input tensor and extracts its sequence length from the shape (B,T,C). T is then used to create positional indices from 0 to T-1 and uses them to retrieve the corresponding positional embeddings.

### Backward pass
Since positional embeddings uses the class Embedding, we must get the scatter-add of the gradients. But for the positional embeddings, they are shared across all sequence in a batch. Therefore, we must sum up all the gradients in the 0 dimension which is B (batch dimension).

## Linear layer
The linear layer is a learned matrix transformation. They allow the model to learn how to transform information, they also allow neural networks to learn which combination of features are useful for solving a problem.

The parameters used:
-	N_emd
-	Vocab_size
-	Include_bias – Determines whether bias is added to the learnable matrix or not

### Forward pass
Learnable weights are initially created using the parameters n_emd and vocab_size. Depending on whether bias is included, the formula will be x@W or x@W + B if bias is included.

### Backward pass
The inputs and current gradients are initially flatted so that we can calculate the gradients of the weight matrix and bias. Flattening the current gradient and input makes matrix multiplication possible and makes each gradient have the same shape as the parameter they belong to. 
The 3 gradients produced by the backward pass:
- The weight gradient
- The bias gradient if included
- The input gradient

## LayerNorm
The LayerNorm layer keeps the values inside the layer’s output stable during training. This prevents values from becoming excessively large or small, improving the overall performance of the neural network.

The parameters used:
- N_emd

### Forward pass
The mean of the inputs is calculated using the last dimension of inputs. The mean is then subtracted by the inputs to centre each token’s features around zero. This is so that each feature shares the same importance instead of larger values being favoured over smaller values. The variance and the standard deviation of the features are then calculated. The centred inputs (inputs – mean) are then divided by the standard deviation with epsilon added to ensure stability. The output is then multiplied by the gain and the bias which are the learnable parameters of the layerNorm.
 
This screenshot is from building an LLM from scratch with numpy by Green code code which shows the formula of the LayerNorm.

### Backward pass
The gradients of the bias and gain are first calculated by summing the dimensions of the current gradient batch and tensor length. They are then given an extra dimension to ensure the parameter and gradient shapes are equal. The input gradient is then calculated.

## Multi-head attention
This is the most important part of the transformer based LLM. Attention heads help transformers determine which words in a sequence are most relevant to each other. In multi-head attention, uses multiple attention heads running in parallel to capture different relationships in data, help the model understand the data more deeply. This layer uses 3 matrices to help capture the relationship of each word.
- The Query matrix holds a vector for each token describing what each token is looking for from other tokens in the sequences.
- The Key matrix contains learned representations of each token in a sequence. They act as a searchable index tag that queries compare against to determine the value of each token.
- The value matrix holds the actual information that gets retrieved and blended together after the query and key matrix decided how much attention each token receives. 
All 3 matrices are produced by applying a linear layer transformation to the input embeddings.

The parameters used:
- N_emd
- N_heads
  
### Forward pass
The 3 matrices: Query, Key, and Value, are created by passing the input token into each learnable linear representation of each matrix. They are then reshaped into a 4-dimensional matrix (B,T, heads, head_size).
 The 3 matrices are then transposed so that the T and the heads will switch places. This is for each head to perform its own matrix multiplication. The attention score is then calculated which is the matrix multiplication between the query and the transposed keys. 
The attention scores are then divided by the square root of the last element in the shape of the key matrix for numerical stability. The attention mask is then applied to the attention scores to ensure that the model does not look at future tokens to make predictions. Softmax is then applied to the attention scores to get the probability of each token. 
Then the final_output of the multi-head attention layer is the matrix multiplication between the attention and the value matrix. Before the output of the multi-head attention can be given, the final_output is transposed so that the shape can be (B,T,head,head_size), then it is reshaped to (B,T,C) and finally projected through a learnable linear representation.

### Backward pass
During the backward pass, the current gradient is backpropagated through the projected learnable linear representation, it is then reshaped to (B,T,heads,head_size). The current gradient is then matrix multiplied with the transpose of the attention scores. The value matrix is also transposed and matrix multiplied with the current matrix. The gradient attention scores are then backpropagated through softmax, then the scores are multiplied with the query matrix, then the key matrix. After transposing, reshaping back to (B,T,C), then being backpropagated through the linear matrices. The final gradient is the addition of the value, key, and query gradients. 

## ReLU
It is a activation function that outputs the input directly if it is positive or returns it to zero if it is negative. It helps the model learn complex patterns while reducing issues like vanishing gradient problem. 

### Forward pass
During the forward pass, the inputs get returned if they are positive or a zero gets returned if the inputs are negative. 

### Backward pass
During the backward pass, inputs that are: negative will become -1, positive will become 1, and 0 will stay the same. After that they will be multiplied with the current gradient.

## Feedforward
It is a sub-layer inside of a transformer block that processes each token vector after attention lets each token gather information from each other. This layer allows for LLM models to learn more complex patterns.

The parameters used:
- N_emds

### Forward pass
Each token’s input vectors are passed through the first liner layer, expanding dimension. They are then passed through a activation forward pass (ReLU), which introduces non-linearity to the data. They are finally passed through the second linear layer returning them back to their original dimension.

### Backward pass
The current gradients are passed through the backward pass of the second linear layer. They are passed through the backward pass of the activation function. They are finally passed through the backpropagation of the first linear layer.

## Transformer Block
The transformer block focuses on understanding relationships within data to process information more effectively. It uses multi-head attention to capture relationships between input tokens, LayerNorm to ensure numerical stability, and feedforward to allow the model to process complex relationships.
Residual connections are also used to help preserve information and make training deeper networks easier.
Residual connections are needed as they help:
-	Prevent losing information
-	Ensures original information is still available 
-	Improve gradient flow

### Forward pass
Before the input tokens can be processed, an if condition determines whether LayerNorm should be applied before the sub-layer (attention or feedforward) or after the sub-layer and residual addition.

### Backward pass
During the backward pass, an if condition is used to determine whether pre-LayerNorm or post-LayerNorm is being applied. This ensures that gradients are correctly backpropagated through LayerNorm in the correct order. 

## Softmax
Softmax is a math function that converts input tensors which are logits into a probability distribution, where each value represents the likelihood of a particular class. 

### Forward pass
The max values within the input tensors are first calculated. They are then subtracted from the input tensors to ensure numerical stability. The shifted logits are then exponentiated and divided by the sum of the exponent of the shifted logits.

### Backward pass
During backpropagation, the current gradients are multiplied with the softmax derivative using the chain rule. This calculates how each input logit contributed to the final loss.

## Cross entropy
Cross entropy is the loss function used to determine how wrong the model is. It helps train models to make more confident and accurate predictions by rewarding correct answers and penalizing wrong ones. If a model produces a lower loss, it suggests that the model is making more accurate predictions, while a higher loss suggests that the model is making more inaccurate predictions and performing poorly.

### Forward pass
First the logits and labels are flattened so that each token prediction can be treated as an independent classification problem. This allows cross entropy to calculate the prediction loss for every token position across the batch and sequence. This makes calculating the loss easier. The max logit values are then calculated then added to the logged sum of the exponentiation difference between the logits and max logits. The correct logits are then collected and subtracted from the lse (LogSumExp). The negative mean of the resulting subtraction is then calculated and returned. 

### Backward pass
The softmax of the logits flattened are first calculated.  They are then subtracted from the one hot encoded correct labels. The gradients are then divided by the total number of predations. The gradients are then reshaped to match the shape of the logits.

# References
- https://www.geeksforgeeks.org/machine-learning/what-is-cross-entropy-loss-function/
- https://www.geeksforgeeks.org/machine-learning/getting-started-with-transformers/
- https://youtu.be/3LWHYlmyqZ0
- https://youtu.be/kCc8FmEb1nY
- https://youtu.be/PaCmpygFfXo
- https://stackoverflow.com/questions/54109617/implementing-dropout-from-scratch

