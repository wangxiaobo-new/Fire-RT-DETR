from collections import defaultdict
GLOBAL_CONFIG = defaultdict(dict)
import builtins
names = dir(builtins)          # 列出内置名字（字符串列表）
# 只列出内置的可调用对象（函数/类型/类）
builtins_callables = [n for n in names if callable(getattr(builtins, n))]
print('exists before?', 'foo' in GLOBAL_CONFIG)  # False
v = GLOBAL_CONFIG['foo']      # 访问会自动创建键 'foo'
fruits=['a','b','c','d']
a,b,*_=fruits
c=(1)
print("a,b,,*_,c=",a,b,*_,c)
print(v)                      # {}
print('exists after?', 'foo' in GLOBAL_CONFIG)   # True