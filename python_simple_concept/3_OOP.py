class TextAnalyzer:
    def __init__(self,text):
        '''
        TextAnalyzer class is used to find insight of Text such as number of words, unique words or common amount of words searched by n

        word_count method is used for count any words that appeared in text.
        return amount of word (integer type)

        unique_words method is used to find any unique words from text
        return amount of unique word (integer type)

        most_common method is used to find any words that match with n number 
        return any words and amount of appearance (integer type)

        Edge cases like GPT.4 it will not include as the same word so be careful.
        '''
        self.result = {}
        self.text = text.lower() + " "
        self.word = ""
        for i in self.text:
            if i.isalnum() or i in "-'":
                self.word = self.word + i
            else:
                if self.word != "":
                    self.result[self.word] = self.result.get(self.word, 0) + 1
                self.word = ""
    
    def word_count(self) -> int:
        return sum(self.result.values())
    
    def unique_words(self) -> int:
        return len(self.result.keys())
    
    def most_common(self, n: int) -> dict:
        most_word = { key: value for key, value in self.result.items() if value == n }
        return most_word

text1 = "Hello world hello"
t1 = TextAnalyzer(text1)
print(t1.result, t1.text)
print(t1.word_count())
print(t1.unique_words())
print(t1.most_common(2))

#❌ 1. Docstring วางผิดที่
#ตอนนี้มึงใส่ docstring ใน __init__
#แต่เนื้อหามันอธิบายทั้ง class

#❌ 2. self.word ไม่ควรเป็น attribute
#word ใช้แค่ตอน tokenize
#มันเป็น temporary state
#ไม่ควรเก็บเป็น object attribute
#ควรเป็น local variable:

#❌ 3. most_common() design ยังผิด concept

#❌ 4. Type hint ขาดใน constructor


#สิ่งที่มึงได้จากโจทย์ 3 จริง ๆ
#State ควรอยู่ใน object แค่สิ่งที่จำเป็น
#Temporary variable ไม่ควรเป็น attribute
#Method ต้อง match behavior กับชื่อ
#OOP คือการลด repetition
#Private method (_tokenize) คือ abstraction