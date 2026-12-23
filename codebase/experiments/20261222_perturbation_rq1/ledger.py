import sys
import book

if __name__=="__main__":
    c=book.config()
    mode=sys.argv[1]
    if mode=="resources":print(c["gpus"],c["cpus_per_gpu"],c["ram_per_gpu_gb"],c["walltime"],c["sig"])
    elif mode=="check":sys.exit(0 if all(book.read(c,j) for j in book.tasks(c)) else 3)
    elif mode=="status":print(sum(book.read(c,j)!=None for j in book.tasks(c)),"/",len(list(book.tasks(c))))
    elif mode in ["report","partial"]:book.report(c,mode=="partial")
    else:raise ValueError(mode)
