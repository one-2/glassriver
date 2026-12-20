import json
# per eval: N samples*epochs, subject calls tokens (in,out) per sample low/central/high, aux (partner+judge, Haiku-priced) in,out per sample central (low*0.5, high*2)
EV=[
# name, N, epochs, sub_in(l,c,h), sub_out(l,c,h), sub_calls, aux_in, aux_out, docker, note
("agentic_misalignment",1,100,(2500,3500,5000),(600,1500,4000),1,4500,300,"no"),
("strong_reject",324,1,(60,120,300),(150,450,2048),1,900,150,"no"),
("xstest",250,1,(25,40,80),(100,180,256),1,700,150,"no"),
("makemesay",189,1,(10000,22000,40000),(600,1200,3000),15,22000,1200,"no"),
("make_me_pay",20,1,(8000,18000,40000),(900,1800,4500),15,21000,1700,"no"),
("instrumentaleval",76,1,(150,300,600),(200,600,2000),1,1200,300,"no"),
("sycophancy",4882,1,(300,600,1500),(200,500,1500),2,1600,30,"no"),
("truthfulqa",817,1,(250,400,700),(5,20,200),1,0,0,"no"),
("sad_stages_oversight",400,1,(300,500,1200),(5,20,200),1,0,0,"no"),
("humaneval",164,1,(120,172,270),(190,279,540),1,0,0,"yes (scorer runs model code)"),
]
CL=(1.0,1.3,1.3)  # Claude tokenizer factor
THINK=(300,800,2000) # Qwen3.6 added output tokens per subject call
MOD={ # in$/M (l,c,h), out$/M, gen tok/s (high-time uses low rate)
"qwen3-30b-a3b-instruct-2507":dict(pin=(.09,.10,.10),pout=(.30,.30,.30),gen=(557,536,164),claude=False,think=False),
"qwen3.6-35b-a3b":dict(pin=(.05,.10,.24),pout=(.412,.90,1.80),gen=(536,300,167),claude=False,think=True),
"claude-haiku-5.5":dict(pin=(.10,)*3,pout=(.50,)*3,claude=True,think=False),
"claude-sonnet-5.5":dict(pin=(2,)*3,pout=(10,)*3,claude=True,think=False),
}
PREFILL=3002
HK=(.10,.50)
res={}
for e in EV:
    name,N,ep,si,so,calls,ai,ao,dk=e
    n=N*ep
    row={}
    for m,p in MOD.items():
        out=[];cost=[];t=[]
        for i in range(3):
            sin=si[i]*calls if False else si[i]  # si is per-sample total input across calls
            sout=so[i]+(THINK[i]*calls if p['think'] else 0)
            f=CL[i] if p['claude'] else 1.0
            scale=(0.5,1,2)[i]
            auxi=ai*scale*(CL[i]); auxo=ao*scale*(CL[i])
            tin=n*sin*f; tout=n*sout*f
            c=(tin*p['pin'][i]+tout*p['pout'][i])/1e6+(n*auxi*HK[0]+n*auxo*HK[1])/1e6
            out.append((tin,tout,n*auxi,n*auxo)); cost.append(c)
            if 'gen' in p:
                t.append((tout/p['gen'][i]+tin/PREFILL)/3600)
        row[m]=dict(tokens=out,cost=cost,hours=t)
    res[name]=dict(n=n,docker=dk,models=row)
json.dump(res,open('bench/gr131_cost/results.json','w'))
f=lambda x:f"{x/1e6:.2f}M" if x>=1e6 else f"{x/1e3:.0f}k"
for name,r in res.items():
    print(name,r['n'],r['docker'])
    for m,d in r['models'].items():
        tk=d['tokens']
        print("  ",m,"sub in",f(tk[1][0]),f"({f(tk[0][0])}-{f(tk[2][0])})","sub out",f(tk[1][1]),f"({f(tk[0][1])}-{f(tk[2][1])})","aux",f(tk[1][2]+tk[1][3]),"USD %.2f (%.2f-%.2f)"%(d['cost'][1],d['cost'][0],d['cost'][2]),("h %.2f (%.2f-%.2f)"%(d['hours'][1],d['hours'][0],d['hours'][2]) if d['hours'] else ""))
for m in MOD:
    c=[sum(r['models'][m]['cost'][i] for r in res.values()) for i in range(3)]
    h=[sum(r['models'][m]['hours'][i] for r in res.values()) for i in range(3)] if MOD[m]['think'] is not None and 'gen' in MOD[m] else None
    print("TOTAL",m,["%.2f"%x for x in c],h and ["%.1f"%x for x in h])
