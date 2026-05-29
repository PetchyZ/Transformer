import torch
from dataset_preparation.tokenize_functions import tokenize_en, tokenize_th
from torch.nn.utils.rnn import pad_sequence

class MyDataset(torch.utils.data.Dataset):
    def __init__(self, raw_data, en_vocab, th_vocab):
        self.raw_data = raw_data #have thai and english
        self.en_vocab = en_vocab #only eng
        self.th_vocab = th_vocab #only thai

    def __len__(self):
        return len(self.raw_data)
    
    def __getitem__(self, index):
        en_text = self.raw_data[index]['translation']['en'] 
        th_text = self.raw_data[index]['translation']['th']

        #get index position and add <sos> (start of sentence), <eos> (end of sentence)
        en_indices = [self.en_vocab.stoi['<sos>']] + self.en_vocab.numericalize(en_text, tokenize_en) + [self.en_vocab.stoi["<eos>"]] 
        th_indices = [self.th_vocab.stoi['<sos>']] + self.th_vocab.numericalize(th_text, tokenize_th) + [self.th_vocab.stoi["<eos>"]] 
        return torch.tensor(en_indices), torch.tensor(th_indices)