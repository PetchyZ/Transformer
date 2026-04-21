def word_frequency(text: str) -> dict:
    result = {}
    text = text.lower() + " "
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    sep = "!@#$%^&*()_+?., "
    word = ""
    for i in text:
        if i in alphabet:
            word = word + i
        elif i in sep and word != "":
            if word in result.keys():
                result[word] += 1
            else:
                result[word] = 1
            word = ""
    return result


#Input
text1 = "Hello world hello"
text2 = "Hello, world! HELLO world."
text3 = "Python   is   great. Python is powerful."
text4 = "AI, AI, AI!!! Is AI the future? Yes, AI is."
text5 = ""
text6 = "!!! ,,, ..."
text7 = "Don't stop believing. Don't stop!"
text8 = "Don't stop. I'm here."
print(word_frequency(text=text8))
