from dataset_preparation.batch_padding import collate_fn
from dataset_preparation.create_dataset import MyDataset
from torch.utils.data import DataLoader
from dataset_preparation.tokenize_functions import tokenize_en, tokenize_th, raw_datasets
from dataset_preparation.vocab import Vocabulary
from transformer_concept.transformer_call import Transformer
import torch 
import torch.nn as nn
import torch.optim as optim
from transformer_concept.masking import make_src_mask, make_trg_mask

#Seperate thai and english sentences into question and answer
train_data = raw_datasets["train"].select(range(10000))
en_sentences = [item['translation']['en'] for item in train_data]
th_sentences = [item['translation']['th'] for item in train_data]

#Using tokenizer functions to get tokens from any sentences
th_vocab = Vocabulary(min_freq=1)
th_vocab.build_vocabulary(th_sentences, tokenize_th)
en_vocab = Vocabulary(min_freq=1)
en_vocab.build_vocabulary(en_sentences, tokenize_en)

#Put raw dataset and vocabs to create training dataset
dataset = MyDataset(train_data, en_vocab, th_vocab) #We will get all of numerical position of words in dictionary.
loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn) #Data feeder function (his role is to apply our created dataset into our model.)  which we can change batch size (size of data for each training round), shuffle (random picking data) and collet_fn (function used to reshape each datas to the same size)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   #create an device for training.
print(f'Training with: {device}')

#setup hyperparameters
d_model = 512
num_layers = 6
num_heads = 8
d_ff = 2048
max_len = 256
dropout = 0.1

#Create Transformer model
model = Transformer(
    src_vocab_size=len(en_vocab),
    trg_vocab_size=len(th_vocab),
    d_model=d_model,
    num_layers=num_layers,
    num_heads=num_heads,
    d_ff=d_ff,
    max_len=max_len,
    dropout=dropout
).to(device)

#Loss function (exclude <pad>) (use it for improve weights of model)
pad_idx = en_vocab.stoi["<pad>"]
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

#Optimizer (Adam is popular for transformer)
optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)

#declare model staus to training mode
model.train() 

for epoch in range(10):
    epoch_loss = 0
    for i, (src, trg) in enumerate(loader):
        src, trg = src.to(device), trg.to(device)

        #declare Decoder variable
        trg_input = trg[:,:-1]

        #declare Answer variable
        trg_label = trg[:, 1:]

        #Create a mask
        src_mask = make_src_mask(src, pad_idx).to(device)
        trg_mask = make_trg_mask(trg_input, pad_idx).to(device)

        #Forward Pass
        output = model(src,trg_input, src_mask, trg_mask)

        loss = criterion(
            output.contiguous().view(-1, output.shape[-1]),
            trg_label.contiguous().view(-1)
        )

        #Backward Pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()

        if i%10 == 0:
            print(f"Batch {i} | Loss: {loss.item():.4f}")

checkpoint = {
    "state_dict": model.state_dict(),
    "en_vocab": en_vocab,
    "th_vocab": th_vocab
}

torch.save(checkpoint, "my_transformer.pth")
print(f"--- Epoch {epoch} completed! | Average Loss: {epoch_loss/len(loader):.4f}")