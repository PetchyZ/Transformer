import tokenization
import embedding_layer
import linearProjection

if __name__ == "__main__":
    file_path = "E:/LLM/embedding_concept/sample.txt"
    with open(file_path, 'r') as file:
        contents = file.read()
    textAna_obj = tokenization.TextAnalyzer(contents)

    #test the tokenization functions
    print("This is amount of words: ", textAna_obj.word_count())
    print("This is amount of unique words: ", textAna_obj.unique_words())
    print("This is amount of common words: ", textAna_obj.most_common(5))

    #get the keys from any words.
    print("These were a key from the words: ", textAna_obj.get_word_indices())
    vocab = textAna_obj.get_word_indices()
    embedding_obj = embedding_layer.EmbeddingLayer(vocab_size=len(textAna_obj.get_word_indices()), embedding_dim=512) #n*512 dim
    word_id = vocab['transfer']
    vector_x = embedding_obj.forward(word_id)
    print(f"This is a vector of transfer: {vector_x}")

    #create q,k,v vectors seperated by each of the attention heads
    lp_obj = linearProjection.LinearProjection(embedding_dim=embedding_obj.weights.shape[1], head_dim=10)
    q_vector, k_vector, v_vector = lp_obj.project(vector_x)
    print("Query Vector", q_vector)
    print("Key Vector", k_vector)
    print("Value Vector", v_vector)