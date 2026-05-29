from collections import Counter
class Vocabulary:
    def __init__(self, min_freq=1):
        #booking space for special tokens
        self.itos = {0:"<pad>", 1:"<sos>", 2:"<eos>", 3:"<unk>"}
        self.stoi = {v:k for k,v in self.itos.items()}
        self.min_freq = min_freq

    def build_vocabulary(self, sentence_list, tokenize_fn):
        frequencies = Counter()
        idx = 4

        for sentence in sentence_list:
            for word in tokenize_fn(sentence):
                frequencies[word] += 1

                #Add new words to dict when it have high frequency
                if frequencies[word] == self.min_freq:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

    def numericalize(self, text, tokenize_fn):
        tokenized_text = tokenize_fn(text)
        #If we found unknow word in dict, mark it as <unk>
        return [self.stoi.get(token, self.stoi["<unk>"]) for token in tokenized_text]
    
    def __len__(self):
        return len(self.itos)
# th_sentences = ["ฉันรักแมว", "แมวกินป่ลา"]
# th_vocab = Vocabulary(min_freq=1)
# th_vocab.build_vocabulary(th_sentences, tokenize_th)

# print(f"Index ของน้องแมวคือ {th_vocab.stoi["แมว"]}")