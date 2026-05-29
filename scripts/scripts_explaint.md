# Project aim : create an English translation to Thai language


## Training Process

First, we need to have the dataset for training. We will use <b> [Helsinki-NLP Research Group Dataset](../dataset_preparation/tokenize_functions.py) </b> for this [implementation](./training.py). <br>

Next, seperated thai and english sentences into question and answer by tokenizer (In this example we will use our implemented tokenizer for English and Pythainlp for Thai). <br>

Declare [Training dataset](../dataset_preparation/batch_padding.py) from our tokens and raw dataset. Then load it to a torch model.

Declare a [Transformer](../transformer_concept/transformer_call.py) model using [Decoder](../transformer_concept/transformer_decoder.py) and [Encoder](../transformer_concept/transformer_encoder.py) concepts. 

Declare a loss function (in this example, we will use adam optimizer)

Start training process...
for each round of epoches, we will use a loop through training dataset.
We will seperate a target_input for decoder prediction and a trg_label for Loss function calculator.
Using a masking for decoder (src_mask used for padding, trg_mask used for prediction).
apply an optimizer to find the best weight for model
and repeat the ssasme process until we have the best result.


## Inference Process 
[Inference file..](./inference.py) <br>
Change model status into inference mode. <br>
Added sos and eos to input sentence. <br>
Change tokens datatype into tensor obj. <br>
Masking src padding. <br>
Disable gradient calculation. <br>
Send question into decoder. <br>
Delare a prediction sentence for output. <br>
Get each words from highest probability in log_probs and concatnate into prediction sentence. <br>
After we get expected result we will break from loop using end of sentence. <br>
Adjust and improve a sentence before sent it to any users. <br>



 


