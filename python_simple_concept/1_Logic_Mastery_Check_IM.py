def word_frequency(text: str) -> dict:
    result = {}
    text = text.lower() + " "
    word = ""
    for i in text:
        if i.isalnum() or i in "-'":
            word = word + i
        else:
            if word != "":
                result[word] = result.get(word, 0) + 1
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
text9 = "GPT-4 GPT4 GPT-4.1 GPT4.1"
print(word_frequency(text=text9))

#What we learn
#ถ้า input เป็นไฟล์ text ขนาด 1GB
#แล้วถ้าเรียก: word_frequency(text)

#มันจะเกิดอะไรขึ้นกับ RAM?
#เริ่มนำข้อมูลเข้าไปเก็บที่แรมเนื่องจาก text file มีขนาด 1GB ทำให้ปริมาณ ram ที่ต้องใช้จะไม่ต่ำกว่า 1GB (ยังไม่รวมการเก็บตัวแปรอื่นๆตอนคำนวนอีก)
#เนื่องจากการใช้ for loop 1 ครั้งทำให้ Time complexity จะเป็น O(n)
#และ dictinary ที่ใช้จะโตตามคำใหม่ๆที่เพิ่มขึ้นมา
#หากขนาดรวมทั้งหมดมีมากกว่าขนาดของ ram จะทำให้เกิดอาการ crash ได้
