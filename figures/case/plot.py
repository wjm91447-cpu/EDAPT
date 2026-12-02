"""Plot Figure 8 (cadets_investigation_path) from the frozen CADETS event selection and seed-0 scores.
Run this script from the project root. Pass --visio for editable Windows Visio output.
"""
import json
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, FancyBboxPatch

out = Path(__file__).resolve().parent
data = out/'data'
with (data / "case_scores.csv").open(encoding="utf-8-sig") as f:
    scores = {r["entity"]: r for r in csv.DictReader(f)}
with (data / "case_time_groups.csv").open(encoding="utf-8-sig") as f:
    times = {r["group"]: r for r in csv.DictReader(f)}
records=json.loads((data/'selected_records.json').read_text(encoding='utf-8'))
records['edge_spec'] = set(map(tuple,records['edge_spec']))
entity = {r[0]: r for r in records["spec"]}
W,H=7.14,2.05
ink="#24384A"; steel="#466881"; light="#EDF3F7"; red="#934D3A"; gray="#5E6B70"
plt.rcParams.update({"font.family":"Times New Roman","pdf.fonttype":42,"svg.fonttype":"none"})
fig=plt.figure(figsize=(W,H),facecolor="white")
ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(0,H),aspect="equal");ax.axis("off")
visio="--visio" in sys.argv
if visio:
    import win32com.client
    app=win32com.client.DispatchEx("Visio.InvisibleApp")
    app.AlertResponse=7
    doc=app.Documents.Add("")
    page=doc.Pages.Item(1)
    page.Name="CADETS investigation"
    page.PageSheet.CellsU("PageWidth").FormulaU=f"{W} in"
    page.PageSheet.CellsU("PageHeight").FormulaU=f"{H} in"
def rgb(c):
    return 'RGB('+','.join(str(int(c[i:i+2],16)) for i in (1,3,5))+')'
def vset(shape, values):
    for cell,val in values.items(): shape.CellsU(cell).FormulaU=str(val)
def label(x,y,s,size=8.8,color=ink,bold=False,italic=False):
    ax.text(x,y,s,ha="center",va="center",fontsize=size,color=color,
            fontweight="bold" if bold else "normal",fontstyle="italic" if italic else "normal")
    if visio:
        t=page.DrawRectangle(x-.92,y-.09,x+.92,y+.09)
        t.Text=s
        vset(t,{"FillPattern":0,"LinePattern":0,"Char.Size":f"{size} pt","Char.Color":rgb(color),
                "Char.Font":doc.Fonts.Item("Times New Roman").ID,"Char.Style":int(bold)+2*int(italic),
                "Para.HorzAlign":1,"VerticalAlign":1,"TopMargin":0,"BottomMargin":0,"LeftMargin":0,"RightMargin":0})
def arrow(start,end,emphasis):
    c=ink if emphasis else gray
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",shrinkA=0,shrinkB=0,mutation_scale=9,
                                 linewidth=1.05,color=c,capstyle="round"))
    if visio:
        s=page.DrawLine(*start,*end)
        vset(s,{"LineColor":rgb(c),"LineWeight":"1.05 pt","EndArrow":13,"EndArrowSize":1})
def node(key,x,y):
    alias,_,name,kind,_=entity[key]
    row=scores.get(key)
    alert=row and float(row['score'])>=4.647
    face,edge=("#FBF2ED",red) if alert else (light,steel) if row else ("#F4F4F0",gray)
    a,b=.89,.265
    if kind=="network":
        pts=[(x-a+.14,y-b),(x+a-.14,y-b),(x+a,y),(x+a-.14,y+b),(x-a+.14,y+b),(x-a,y)]
        ax.add_patch(Polygon(pts,facecolor=face,edgecolor=edge,lw=1.05))
        if visio:
            s=page.DrawPolyline([v for pt in pts+[pts[0]] for v in pt],0)
    else:
        r=.085 if kind in ("file","pipe") else 0
        ax.add_patch(FancyBboxPatch((x-a,y-b),2*a,2*b,boxstyle=f"round,pad=0,rounding_size={r}",fc=face,ec=edge,lw=1.05))
        if visio:
            s=page.DrawRectangle(x-a,y-b,x+a,y+b)
            if r: s.CellsU("Rounding").FormulaU=f"{r} in"
    if visio: vset(s,{"FillPattern":1,"FillForegnd":rgb(face),"LineColor":rgb(edge),"LineWeight":"1.05 pt"})
    title=name or {"pipe":"Unnamed pipe","network":"Network object"}[kind]
    label(x,y+.102,alias+"  "+title,9.4,bold=True)
    if row:
        label(x,y-.105,f"Score {row['score']}  ·  rank {row['rank']}",8.2,edge)
    else:
        label(x,y-.105,"Interprocess communication",8.1,gray)
# Edge endpoints lie on the node perimeter. Each label is offset from its edge.
edges=[
 ("F2","P1","READ","E2",(1.95,1.66),(2.675,1.66),2.31,1.78,"read"),
 ("N1","P1","RECVFROM","E2",(1.82,.77),(2.68,1.46),2.09,1.20,"recvfrom"),
 ("P1","P2","FORK","E3",(4.465,1.66),(5.19,1.66),4.83,1.78,"fork"),
 ("P2","O0","WRITE","E3",(6.08,1.39),(6.08,.865),6.33,1.12,"write"),
 ("O0","P1","READ","E3",(5.28,.855),(4.46,1.46),4.98,1.24,"read"),
 ("P1","N2","WRITE","E4",(3.57,1.39),(3.57,.865),3.83,1.16,"write")]
for src,dst,rel,group,start,end,lx,ly,txt in edges:
    assert (src,dst,rel,group) in records["edge_spec"]
    arrow(start,end,src=="P1")
    label(lx,ly,txt,8.65,italic=True)
for k,x,y in [("F2",1.055,1.66),("N1",1.055,.597),("P1",3.57,1.66),("N2",3.57,.597),("P2",6.085,1.66),("O0",6.085,.597)]:
    node(k,x,y)
label(3.57,.191,times['E4']['start_utc']+" UTC",8.2,gray)
if visio:
    doc.SaveAs(str(out / "cadets_investigation_path.vsdx"));doc.Close();app.Quit()
out=out/'art';out.mkdir(exist_ok=True)
for ext in ("pdf","svg","png"):
    fig.savefig(out/f"cadets_investigation_path.{ext}",dpi=400,metadata={"Creator":"EDAPT"} if ext=="pdf" else None)
plt.close(fig)

