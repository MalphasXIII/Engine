"""Read-only GGUF header inspector (own parser, no dependency). Works on truncated files holding only the header.
usage: python -I gguf_inspect.py [--kv] [--tensors] file.gguf ..."""
import struct, sys, re, collections
# type id -> (name, block elements, block bytes)
T={0:("F32",1,4),1:("F16",1,2),2:("Q4_0",32,18),8:("Q8_0",32,34),13:("Q5_K_S",256,176),14:("Q6_K",256,210),12:("Q4_K",256,144),
   16:("IQ2_XXS",256,66),17:("IQ2_XS",256,74),20:("IQ4_NL",32,18),24:("I8",1,1),26:("I32",1,4),27:("I64",1,8),24+0:("I8",1,1),
   29:("IQ1_M",256,56),30:("BF16",1,2),39:("MXFP4",32,17),41:("Q1_0",None,None),19:("IQ1_S",256,50),13+0:("Q5_K",256,176)}
FMT={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
class R:
    def __init__(s,b): s.b=b; s.o=0
    def u(s,f): v=struct.unpack_from("<"+f,s.b,s.o)[0]; s.o+=struct.calcsize("<"+f); return v
    def s(s): n=s.u("Q"); v=s.b[s.o:s.o+n]; s.o+=n; return v.decode("utf8","replace")
    def val(s,t):
        if t==8: return s.s()
        if t==9:
            et=s.u("I"); n=s.u("Q"); return [s.val(et) for _ in range(n)]
        return s.u(FMT[t])
def load(path,limit=1<<26):
    r=R(open(path,"rb").read(limit)); assert r.b[:4]==b"GGUF",path; r.o=4
    ver=r.u("I"); nt=r.u("Q"); nk=r.u("Q"); kv={}
    for _ in range(nk): k=r.s(); kv[k]=r.val(r.u("I"))
    ts=[]
    for _ in range(nt):
        n=r.s(); d=[r.u("Q") for _ in range(r.u("I"))]; t=r.u("I"); ts.append((n,d,t,r.u("Q")))
    al=kv.get("general.alignment",32); return ver,kv,ts,(r.o+al-1)//al*al
if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a=sys.argv[1:]; 
    for p in [x for x in a if not x.startswith("--")]:
        ver,kv,ts,data=load(p); print(f"== {p} v{ver} kv={len(kv)} tensors={len(ts)} data_offset={data}")
        if "--kv" in a:
            for k,v in kv.items():
                s=repr(v); print("  ",k,"=",(f"[{len(v)}] " if isinstance(v,list) else "")+s[:200])
        if "--tensors" in a:
            for i,(n,d,t,o) in enumerate(ts):
                nx=ts[i+1][3]-o if i+1<len(ts) else None; print("  ",n,d,T.get(t,(t,))[0],"off",o,"bytes",nx)
