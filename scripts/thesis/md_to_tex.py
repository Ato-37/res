"""docs/thesis_draft_ja.md -> thesis/main.tex (kupaper template, \\senior). Usage: python3 scripts/thesis/md_to_tex.py
Header/abstract/thanks come from thesis/main_head.tex and thesis/main_tail.tex; the body is generated."""
import re, sys
SRC='docs/thesis_draft_ja.md'; OUT='thesis/main.tex'
SYM={'Δ':r'$\Delta$','β':r'$\beta$','τ':r'$\tau$','∂':r'$\partial$','∈':r'$\in$','≈':r'$\approx$','≥':r'$\geq$','≤':r'$\leq$',
 '→':r'$\rightarrow$','−':'-','×':r'$\times$','±':r'$\pm$','…':r'\ldots{}','·':r'$\cdot$','∩':r'$\cap$','∪':r'$\cup$','∆':r'$\Delta$','∼':r'$\sim$','⊂':r'$\subset$','⊃':r'$\supset$','≠':r'$\neq$','∑':r'$\sum$','⟨':r'$\langle$','⟩':r'$\rangle$','∥':r'$\|$','‖':r'$\|$','ε':r'$\epsilon$'}
def esc(t):
    # protect code spans / bold first
    parts=re.split(r'(`[^`]*`|\*\*[^*]+\*\*)',t); out=[]
    for p in parts:
        if p.startswith('`') and p.endswith('`') and len(p)>1: out.append(r'\texttt{'+raw(p[1:-1])+'}')
        elif p.startswith('**') and p.endswith('**') and len(p)>4: out.append(r'\textbf{'+raw(p[2:-2])+'}')
        else: out.append(raw(p))
    return ''.join(out)
def raw(s):
    s=s.replace('\\',r'\textbackslash{}')
    for c in '&%#_{}': s=s.replace(c,'\\'+c)
    s=s.replace('^',r'\^{}').replace('~',r'\~{}').replace('$',r'\$')
    for k,v in SYM.items(): s=s.replace(k,v)
    return s
L=open(SRC,encoding='utf-8').read().split('\n')
body=[];i=0;inul=False
def closeul():
    global inul
    if inul: body.append(r'\end{itemize}'); inul=False
skip=False;first=False
while i<len(L):
    l=L[i]
    if l.startswith('# ') or l.startswith('題目案') or l.startswith('想定読者'): i+=1; continue
    if l.startswith('|'):
        closeul(); rows=[]
        while i<len(L) and L[i].startswith('|'):
            if not re.match(r'^\|[-:| ]+\|$',L[i]): rows.append([c.strip() for c in L[i].strip('|').split('|')])
            i+=1
        n=len(rows[0]); body.append(r'\begin{table}[htbp]\centering\small'); body.append(r'\begin{tabular}{'+'l'*n+'}\\toprule')
        for r,row in enumerate(rows):
            body.append(' & '.join(esc(c) for c in row)+r' \\'+('\\midrule' if r==0 else ''))
        body.append(r'\bottomrule\end{tabular}\end{table}'); continue
    m=re.match(r'^(#{2,4}) (.*)',l)
    if m:
        closeul(); lv=len(m.group(1)); t=m.group(2)
        if lv==2:
            if t.startswith('参考文献') or t.startswith('付録'): skip=True
            else: skip=False
            if not skip:
                body.append(r'\chapter{'+esc(re.sub(r'^\d+ ','',t))+'}')
                if not first: body.append(r'\pagenumbering{arabic}'); first=True
        elif not skip:
            body.append((r'\section{' if lv==3 else r'\subsection{')+esc(re.sub(r'^\d+(\.\d+)* ','',t))+'}')
    elif skip: pass
    elif l.startswith('- '):
        if not inul: body.append(r'\begin{itemize}'); inul=True
        body.append(r'\item '+esc(l[2:]))
    elif l.strip()=='' : closeul(); body.append('')
    else: closeul(); body.append(esc(l)+'\n')
    i+=1
closeul()
head=open('thesis/main_head.tex',encoding='utf-8').read(); tail=open('thesis/main_tail.tex',encoding='utf-8').read()
open(OUT,'w',encoding='utf-8').write(head+'\n'.join(body)+'\n'+tail)
print('wrote',OUT,len(body),'lines')
