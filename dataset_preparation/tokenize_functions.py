#Dataset frin Helsinki-NKO Research Group
from datasets import load_dataset
from pythainlp.tokenize import word_tokenize

def tokenize_en(text):
    return text.split()

def tokenize_th(text):
    return word_tokenize(text, engine = "newmm")

raw_datasets = load_dataset("opus100", "en-th")
#print(tokenize_th(raw_datasets["train"][0]['translation']['th']))
