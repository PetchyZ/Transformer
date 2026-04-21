#สิ่งที่ต้องทำ

#เปลี่ยนชื่อ function ให้ meaningful
#เปลี่ยนชื่อตัวแปรให้ readable
#ใส่ type hint
    #Type hint คือการบอก type ที่ “ควรเป็น” เพื่อช่วย readability, static analysis, IDE และ maintainability ไม่ได้บังคับ runtime (ถ้าไม่ใช้ type checker)
#ใส่ docstring
    #triple quate ไว้ใช้อธิบาย function ว่าเป็น function เกี่ยวกับอะไรและรับ parameter ตัวไหนมาบ้าง
#ทำให้ pythonic ขึ้น
    #ใช้คุณสมบัติของ python ในการลดความซับซ้อนและเพิ่มประสิทธิภาพเช่น default function ของ objects

def alphabet_frequency(text :str) -> dict:
    """
    function for finding alphabet frequency

    parameters:
    text (str): a string variable contain any text from input
    
    """
    alphabets={}
    for chr in text:
        alphabets[chr] = alphabets.get(chr, 0) + 1
    return alphabets

print(alphabet_frequency("skyyyy"))


#improvements
    #docstring สามารถบอก return type, บอก behavior edge case ได้
    #chr เป็นชื่อ built-in function ตวรใช้ char แทน
    #หากต้องการนับ การใช้ Counter จะง่ายกว่ามาก