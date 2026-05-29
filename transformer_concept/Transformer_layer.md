<h1>Detailed Encoder layer</h1><br>
<p align="center"> <img src="../flow/encoder_with_tensors.png" alt="detailed level argitecture" width="600"> </p><br>
<h2> Overview of Self-Attention layer</h2>
Imaging, If you want to find a relationship to predict a new word of sentence. what measurement will you use?
Self-Attention layer applied a embeded vector to create a new vector using calculation of scores method. <br> 
<b>How self-attention work? </b><br>
First, use a vectors from input which encoded to meaningful vectors using embeded method. <br>
Put that vectors it into positional encoding<br> 
<b>Why?</b><br>
Imaging, when you need to find a new prediction word such as "I want to ___ ", you need relative about position of each words that why we have positional encoding layer to find a relative position.<br>

<p align="center"> <img src="../flow/transformer_positional_encoding_example.png" alt="detailed level argitecture" width="600"> </p>

[How the positional encoding work?](../positional_concept/positional_encoding.py) <br>
First, create a random vector and using relative function include sine and cosine to simulate a position of vectors. If it a event position, we will use the cosine function to generate a addend. Alternatively, we will use the sine function if it a odd position. <br>
After we get relationship from positional layer, we will use it in self-Attention layer. 

Next, we will use a new vectors as an input to self-attention. In self-attention we will create 3 new random vectors. <br>
Q vector represent to search query used as reactant.<br>
K vector represent to a vector that will use it to pair with Q vector.<br>
V vector represent to a value of that string.<br>
<b>[For example (single head).](../self_attention_concept/single_self_attention.py)</b><br>
<b>"I want to have breakfast"</b><br>
<b>I</b> will be a <b>Q vector</b> and it will compare with <b>K vector</b><br>
K vector are represent probability of <b>want</b>, <b>to</b>, <b>have</b>, <b>breakfast</b> <br>
In this scenario we can have many pairs like<br>
I -> (0.7) want <br>
I -> (0.5) to <br>
I -> (0.2) have <br>
I -> (0.1) breakfast <br>
In formular, it will look like this <br>
New output (new V vector) = (0.7 * Value of want) + (0.5 * Value of to) + (0.2 * Value of have) + (0.1 * Value of breakfast) <br>
After we have a new V, we will input it to another layer. <br>
repeat the same process for another words. <br>
But single head isn't enough...
<p align="center"> <img src="../flow/transformer_attention_heads_z.png" alt="detailed level argitecture" width="600"> </p>

Imaging, you are a writing reviewer. your role isn't only check the rightful words but you need to check grammar, complex structures and appropriate words for each writing level same as attention-head. We need many head to do many tasks that we can miss. <br>
<b>[For example (multi-head)](../self_attention_concept/multihead_attention.py)</b> <br>
Head 1 role is to find appropriate word <br>
Head 2 role is to consider grammar correction. <br>
Head 3 role is to find suitable structure for writing level. <br>
The way to combine these 3 heads is concatnate vectors together and dot product with new random weight to get original vector shape<br>
<p align="center"> <img src="../flow/transformer_attention_heads_weight_matrix_o.png" alt="detailed level argitecture" width="600"> </p>
This is the end of self-attention layer.

**Note:** In reality, deep learning need to add the weights for any nescessory vectors because we need to assign different levels of importance for each vectors. <br>

---

Before we enter the feed forward layer, let's look at LayerNorm first. <br>
<p align="center"> <img src="../flow/encoder_with_tensors_add_norm_level.png" alt="detailed level argitecture" width="600" > </p>
you have been used an original vector in self-attention layer too much! Now, Z vector didn't represent anything about original vector. but we want it back to increase a signal of original vector.
As a result, new vector need to added by original vector that didn't entering a self-attention layer yet.

---

## Overview of Feed Forward Neural Network layer (FFNN)
Imaging, we create the new professors who doesn't understand anything of attention score.
These professors role is to understand pattern with their own perspective and send their understanding score as an output to another layer or another encoder. <br>
[In practice](./forward_layer.py), This layer will receive output from self-attention as an input then dot product with random filter to increase a size of vector to matrix and resize it to the same size as the input. Before we enter in a next layer, we need to increase signal from original vectors by added an original vector to output from FFNN layer.

<p align="center"> <img src="../flow/The_transformer_encoder_decoder_stack.png" alt="detailed level argitecture" width="600" > </p>

As we mention, we will repeat the same process on any encoders before use the last output as the input to decoder. Before we dive down into decoder, last encoder layer will create the K and V Vectos for decoders (continue on Decoder layer)<br>

<h1>Detailed Decoder layer</h1>

<p align="center"> <img src="../flow/Transformer_decoder.png" alt="detailed level argitecture" width="600" > </p>

We have 3 layer in decoder. <br>
First, Self-attention. It doing the same process as encoder but the difference is Masking. Imaging, if you want to predict the next word, you didn't want the model to know the future words. Instead, you want it to have ability to predict the next word using relationship from previous words. That why Masking is solution. we will hide future words and train it using relationship from previous words. <br>

Second, feed forward have the same process.

Third, The difference is Encoder-Decoder Attention. On this layer, when it received output from self-attention as the input, we will use it as Q vector and received the K and V Vectors from last encoder layer to calculate a score like normal self-attention layer.

<h1>How to turn numerical vectors in to a word?</h1>

<p align="center"> <img src="../flow/transformer_decoder_output_softmax.png" alt="detailed level argitecture" width="600" > </p>

Very easy, after we have the output from last decoder, put it into linear layer (Neural network that turn a vector to logits vector in vocab size)

Example <br>
If your model have learn 100,000 words, this layer will turn an output vector from decoder into logits of 100,000 and put a score into each index of words.
Next, we will use these scores on softmax function (function that convert any number into probability). Then, we will have propability for each words. If index of 5 have highest probability, the model will select that word as an output. in this case, it will show "am" as an output. <br>

# This is an overview of training.

<p align="center"> <img src="../flow/transformer_decoding_1.gif" alt="detailed level argitecture" width="600" > </p>

