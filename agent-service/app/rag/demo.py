li  = [1,1,1,2,3,4,5,6,76,77,77,8,8,9,0,0]
lis = []
for i in li:
    if i not in lis:
        lis.append(i)

print(lis)

from langgraph.types import RetryPolicy,CachePolicy,TimeoutPolicy