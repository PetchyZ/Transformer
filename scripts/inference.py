import torch
from dataset_preparation.vocab import Vocabulary
from dataset_preparation.tokenize_functions import tokenize_en, tokenize_th, raw_datasets
from transformer_concept.masking import make_src_mask, make_trg_mask
from transformer_concept.transformer_call import Transformer

def translate(model, sentence, en_vocab, th_vocab, device, max_len=100):
    #change model status into inference mode (stop doing dropout calculation). 
    model.eval()

    #prepare english sentence
    tokens = [en_vocab.stoi['<sos>']] + en_vocab.numericalize(sentence, tokenize_en) + [en_vocab.stoi['<eos>']]
    src_tensor = torch.LongTensor(tokens).unsqueeze(0).to(device)
    src_mask = make_src_mask(src_tensor, en_vocab.stoi['<pad>'])

    #send Encoder to get context
    with torch.no_grad():
        enc_src = model.encoder(src_tensor, src_mask)


    trg_indices = [th_vocab.stoi['<sos>']]

    for i in range(max_len):
        trg_tensor = torch.LongTensor(trg_indices).unsqueeze(0).to(device)
        trg_mask = make_trg_mask(trg_tensor, th_vocab.stoi['<pad>'])

        #Use decoder to predict a next word
        #torch.no_grad = don't change the weight on the model (stop doing gradient calculation).
        with torch.no_grad():
            output = model.decoder(trg_tensor, enc_src, src_mask, trg_mask)

            #select high probability word
            prediction = output.argmax(2)[:, -1].item()
        
        #paste a prediction word to prediction sentence
        trg_indices.append(prediction)

        if prediction == th_vocab.stoi['<eos>']:
            break

    #change index number to thai word
    translated_words = [th_vocab.itos[i] for i in trg_indices]

    #remove special tokens before illustrate result output
    return "".join(translated_words).replace('<sos>','').replace('<eos>','').replace('<pad>', '')        

# --- Testing ---
train_data = raw_datasets["train"].select(range(10000))
en_sentences = [item['translation']['en'] for item in train_data]
th_sentences = [item['translation']['th'] for item in train_data]
th_vocab = Vocabulary(min_freq=1)
th_vocab.build_vocabulary(th_sentences, tokenize_th)
en_vocab = Vocabulary(min_freq=1)
en_vocab.build_vocabulary(en_sentences, tokenize_en)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Transformer(
    src_vocab_size=len(en_vocab), 
    trg_vocab_size=len(th_vocab), 
    d_model=512, 
    num_layers=6, 
    num_heads=8, 
    d_ff=2048, 
    max_len=256, 
    dropout=0.1
).to(device)



# 1. load the weights of model
checkpoint = torch.load("my_transformer.pth", weights_only=False)
model.load_state_dict(checkpoint['state_dict'])
en_vocab = checkpoint['en_vocab']
th_vocab = checkpoint['th_vocab']

# 2. testing translation
result = translate(model, "I love AI engineering", en_vocab, th_vocab, device)
print(f"ผลลัพธ์: {result}")