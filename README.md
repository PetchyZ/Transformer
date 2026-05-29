# Transformer

<p> This project aim to create understandable LLM origin concept from source code in low-level to high-level architecture. </p>

<p align="center"> <img src=".\flow\01.png" alt="High level argitecture" width="600"> </p>

Now, let's look into Transformer block containing the decoder and encoder blocks.
<p align="center"> <img src=".\flow\02.png" alt="High level argitecture" width="600"> </p>
<p align="center"> <img src=".\flow\The_transformer_encoder_decoder_stack.png" alt="High level argitecture" width="600"> </p>

## What the purpose of the encoder and decoder? <br>
**The Encoder** is used to transform any input into mathematical values for computer understanding. <br>
**The Decoder** uses the output from encoder layer to create an ideal output for prediction. <br>
**For instance**, your input is a question and your output is an answer for your question.

## Now, Let's dive into Encoder
<p align="center"> <img src=".\flow\Transformer_encoder.png" alt="High level argitecture" width="600"> </p>
Each encoders contain 2 layers include Self-Attention and Feed Forward Neural Network (FFNN) <br>
<b>Self-Attention role</b> is to create a score for each input and transform into a vector.<br>
<b> FFNN layer </b> will create the random specializers to score any input vector into meaningful vectors for model. (for better detail please visit transformer_concept\forward_layer.py)

## What about Decoder ?
<p align="center"> <img src=".\flow\Transformer_decoder.png" alt="High level argitecture" width="600"> </p>
There was 3 layer in the decoder include feed forward, self-Attention and Encoder-Decoder Attention <br>
<b> The Encoder-Decoder Attention layer</b> utilizes the encoder output to capture relationship between input from the encoder output and answers from decoder input. 

<b> This is the big picture for each encoder and decoder layers. </b> For more details please visit [transformer_concept](./transformer_concept/Transformer_layer.md) for clearer knowledge about decoder and encoder. <br>
<b> If you want to know previous steps </b> before input anything into encoder please visit .\embedding_concept. <br>
<b> If you want to follow training steps please visit [inference.py](.\scripts\training.py) </br>
