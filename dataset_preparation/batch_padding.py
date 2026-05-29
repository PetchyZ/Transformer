import torch
from dataset_preparation.tokenize_functions import tokenize_en, tokenize_th
from torch.nn.utils.rnn import pad_sequence

#DataLoader
def collate_fn(batch):
    #Batch, we will get it from __getitem__ in MyDataset when we call LoadData it will return each __getitem__ in the shape of batch size
    #In this implement we declare batch size to 32, meaning we will have 32 for each thai and english words.
    en_batch, th_batch = zip(*batch)
    # add <pad> (0) in every sentence for equalized sentence in each batch
    en_batch = pad_sequence(en_batch, padding_value=0, batch_first=True) #return as (batch_size, longest_sentence_size)
    th_batch = pad_sequence(th_batch, padding_value=0, batch_first=True)
    return en_batch, th_batch