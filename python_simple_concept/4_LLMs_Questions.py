#✅ 4️⃣ Data Structure Fluency Test
#list vs tuple ต่างกันยังไง
    #list ต่างจาก tuple ตรงที่ list สามารถแก้ไขสมาชิกที่อยู่ด้านในได้ แต่ tuple ทำไม่ได้ (ทั้งคู่เรียงเป็น order)
    #ข้อดีของ tuple คือ ข้อมูลจะไม่สามารถเปลี่ยนแปลงได้ การเข้าถึงข้อมูลสามารถทำได้เร็วเนื่องจากขั้นตอนการ reference น้อยกว่าแต่ทั้งคู่เก็บ reference (address) ของ object เหมือนกัน
    #tuple ต่างจาก list เนื่องจาก list จำเป็นต้องคำนึงถึงกรณีที่มีการเปลี่ยนแปลงของสมาชิกด้านใน ทำให้ต้องมีขั้นตอน indirect เพิ่มเข้ามาเพื่อจะใช้ resize array ทำให้ไวกว่าเล็กน้อย
#Example
l = [1,2,3,4,'5']
l.append(6)
l.pop()
l.remove('5')
l.clear()
print(l)

t = (1,2,3,4,5)
print(t)

#set ใช้เมื่อไหร่
    #เมื่อต้องการเก็บสมาชิกที่ไม่ซ้ำและใช้ operations ต่าง ๆ ของ set และใช้ตรวจสอบการมีอยู่ของข้อมูล
s = set(['client01', 'client02', 'client03', 'client04'])
clients = ['client01', 'client02']
if clients[0] in s:
    print("We in")

#dict ทำงาน O(1) ยังไง
    #เพราะว่า dict เก็บข้อมูลในลักษณะของ Hash table โดยจะมี hash function เพื่อใช้ในการแปลงเป็น index ของ hash table ที่เก็บข้อมูลทำให้ทำงานได้เร็วมาก ซึ่งจะเกิด O(1) ก็ต่อเมื่อไม่เกิด collision
    #collusion การที่สมาชิกต่างกันเข้าไปเก็บที่ index ของ hash table เดียวกัน
table_size = 8
print(hash("apple"))
print(hash("apple") % 8) #index in hash table

#mutable vs immutable คืออะไร
    #mutable คือ data structure ที่แก้ไขได้ส่วน immutable คือ data structure ที่แก้ไขไม่ได้
    #เพิ่มเติม 
    #dict key ต้องเป็น hashable object
    #object จะ hashable ได้ต้อง immutable และมี hash ที่ไม่เปลี่ยน
    #tuple immutable → hash คงที่
    #list mutable → hash อาจเปลี่ยน
#mutable
l2 = [1,2,3,4]
d2 = {'star': 1, 'atmosphere': 2}
se2 = set([1,2,3,4])

#immutable
st2 = "abc" + "def" #สำหรับ str และ int จะทำการสร้าง address ใหม่เมื่อมี operation
in2 = 2 + 4
tu2 = (1,2,3,4)


#shallow vs deep copy ต่างกันยังไง
    #การ copy ชั้นบนของข้อมูลแต่ nested item ยัง shared กันอยู่
    #deep copy จะเป็นการสร้าง object ใหม่ขึ้นมาโดยที่จะถือว่าไม่มีส่วนเกี่ยวข้องกับข้อมูลเดิม เมื่อสร้างใหม่แล้วจะสร้าง Address ที่เก็บข้อมูลใหม่ด้วย
import copy
a = [[1,2],[3,4]]
b = copy.copy(a)
b[0][0] = 5
print(a)

a = [[1,2],[3,4]]
b = copy.deepcopy(a)
b[0][0] = 5
print(a)


#is vs ==
    #is ใช้สำหรับเช็คว่าเป็น object เดียวกันหรือไม่ (ลึกกว่า)
    #== ใช้สำหรับเช็คว่าค่าเหมือนกันหรือไม่