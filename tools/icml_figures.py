"""Generate deterministic local SVG figures for the ICML audit report."""
from __future__ import annotations
import csv, html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, TEAL, BLUE, ORANGE, GREY, GRID = "#15324A", "#007C73", "#2B62B5", "#C45C26", "#5E7485", "#D9E4EA"
TASKS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic", "PEMS03", "PEMS08"]

def text(x, y, value, size=16, color=NAVY, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" font-family="Arial,DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(value))}</text>'
def rect(x, y, w, h, fill="white", stroke=GRID, radius=8):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}"/>'
def line(x1, y1, x2, y2, color=GRID, width=2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
def arrow(x1, y1, x2, y2, color=TEAL):
    return line(x1, y1, x2, y2, color, 3) + f'<path d="M{x2-10},{y2-6} L{x2},{y2} L{x2-10},{y2+6}" fill="none" stroke="{color}" stroke-width="3"/>'
def svg(name, width, height, body, title):
    out = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img"><title>{html.escape(title)}</title><rect width="100%" height="100%" fill="white"/>{body}</svg>'
    path = FIG / name
    path.write_text(out, encoding="utf-8")
    return path

def architecture():
    b = text(56,54,"EVOWORLD UNIFIED WORLD STATE",19,TEAL,700)+text(56,100,"One causal state transition for dynamics, memory and trust",32,NAVY,700)+text(1440,57,"Frozen Lean-equivalent facade",16,GREY,600,"end")+line(56,126,1440,126)
    b += rect(56,205,240,110,"#F7FAFC")+text(176,246,"Real observation",21,NAVY,700,"middle")+text(176,280,"x_t",27,TEAL,700,"middle")+text(176,302,"one row at a time",14,GREY,400,"middle")+arrow(296,260,360,260)
    b += rect(360,160,520,300,"#EEF6FB","#B8D2E1",14)+text(390,201,"Unified state W_t",25,NAVY,700)
    for i,(sym,desc) in enumerate([("X_t","recent 96 true observations"),("Z_t","true history before t−97"),("J_t","candidate trajectories"),("E_t","matured level/shape errors"),("Π_t","trust and selection coefficients")]):
        y=245+i*37;b+=text(400,y,sym,18,TEAL,700)+text(470,y,desc,16,GREY)
    b += text(390,437,"W_{t+1} = T_Θ(W_t, x_t)",18,BLUE,700)+arrow(880,260,950,260)
    b += rect(950,184,230,150,"#FFF7EE","#E9C7A7",14)+text(1065,224,"Candidate",21,NAVY,700,"middle")+text(1065,256,"state rollout",16,GREY,400,"middle")+text(1065,284,"long-history refs",16,GREY,400,"middle")
    b += arrow(1065,334,1065,395,ORANGE)+rect(950,395,230,118,"#F0FAF7","#B6DED4",14)+text(1065,433,"Matured feedback",20,NAVY,700,"middle")+text(1065,465,"update E_t and Π_t",16,GREY,400,"middle")
    b += arrow(1180,260,1265,260)+rect(1265,190,175,140,"#F7FAFC",GRID,14)+text(1352,229,"Orthogonal",19,NAVY,700,"middle")+text(1352,258,"level / shape",19,NAVY,700,"middle")+text(1352,294,"P, Q projections",14,GREY,400,"middle")+arrow(1352,330,1352,404)
    b += rect(1180,404,260,110,"#EAF5F2","#A8D4C8",14)+text(1310,445,"Forecast y_hat",24,NAVY,700,"middle")+text(1310,478,"original units",15,GREY,400,"middle")
    b += rect(56,560,1384,60,"#F5F8FA","#F5F8FA",8)+text(78,598,"Causal rule",17,TEAL,700)+text(200,598,"only matured true errors update trust; predictions are never written back as observations",16,GREY)
    return svg("icml_architecture.svg",1500,660,b,"EvoWorld Unified World State architecture")

def training_inference():
    b=text(56,54,"TRAINING AND INFERENCE PROTOCOL",19,TEAL,700)+text(56,100,"What is learned offline and what changes online",32,NAVY,700)+line(56,126,1440,126)+text(56,170,"Offline training and selection",21,BLUE,700)+text(820,170,"Online causal inference",21,TEAL,700)
    left=[("Train prefix","standardization, seasonal basis","and long-memory filters"),("Recent window","96 true steps → state rollout","trajectory candidates"),("Validation","select epoch and frozen","readout using validation only"),("Freeze","weights, calibration and","selection rule are immutable")]
    right=[("Start","consume a real prefix","issue first forecast"),("Update","consume one new real row","advance state and memory"),("Mature","wait until target block","becomes observable"),("Readout","P level + Q shape","return original units")]
    for i,(title,a,c) in enumerate(left):
        y=215+i*94;b+=rect(56,y,580,68,"#EEF4FB","#BFD1E8",10)+text(78,y+27,title,18,NAVY,700)+text(225,y+24,a,15,GREY)+text(225,y+45,c,15,GREY)
        if i<3:b+=arrow(346,y+68,346,y+94,BLUE)
    for i,(title,a,c) in enumerate(right):
        y=215+i*94;b+=rect(820,y,580,68,"#F0FAF7","#B8DED4",10)+text(842,y+27,title,18,NAVY,700)+text(990,y+24,a,15,GREY)+text(990,y+45,c,15,GREY)
        if i<3:b+=arrow(1110,y+68,1110,y+94,TEAL)
    b+=arrow(636,310,790,310,ORANGE)+text(713,291,"frozen artifacts",14,ORANGE,600,"middle")+rect(56,630,1344,70,"#FFF8EE","#F0D2AE",10)+text(78,672,"Leakage boundary",17,ORANGE,700)+text(230,672,"current prediction sees x[t−96:t−1]; long branch begins at t−97; feedback uses only blocks with observed truth",16,GREY)
    return svg("training_inference.svg",1500,740,b,"EvoWorld training and inference flow")

def read_task_means():
    values={}
    with (ROOT/"reports"/"comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["H"]=="Avg":values[row["task"]]={"mse":float(row["MSE"]),"mae":float(row["MAE"]),"level":float(row["level12"]),"wave":float(row["wave12"])}
    return values

def overall():
    b=text(56,54,"NINE-DATASET SUMMARY",19,TEAL,700)+text(56,100,"Frozen evaluation metrics",32,NAVY,700)+text(1440,57,"equal weight across nine tasks",16,GREY,600,"end")+line(56,126,1440,126)
    for i,(name,value,color) in enumerate([("MSE",.24661071696544973,BLUE),("MAE",.2838143605266989,TEAL),("Level-12",.1598097255853633,ORANGE),("Wave-12",.08680099138008636,"#6A4FB3")]):
        y=195+i*92;b+=text(62,y+34,name,22,NAVY,700)+rect(290,y,890,46,"#F4F7F9","#F4F7F9",8);bw=value/.31*890;b+=rect(290,y,bw,46,color,color,8)+text(290+bw+14,y+31,f"{value:.6f}",22,NAVY,700)
    b+=rect(62,610,1315,74,"#FFF8EE","#F0D2AE",10)+text(84,641,"Interpretation",17,ORANGE,700)+text(224,641,"descriptive frozen averages only; no confidence intervals or seed variance are included",16,GREY)+text(224,667,"the plot therefore does not support significance or universal SOTA claims",16,GREY)
    return svg("overall_performance.svg",1500,740,b,"EvoWorld nine-dataset summary")

def per_task():
    vals=read_task_means();b=text(56,54,"PER-TASK PERFORMANCE",19,TEAL,700)+text(56,100,"MSE and MAE for each dataset",32,NAVY,700)+text(1440,57,"lower is better",16,GREY,600,"end")+line(56,126,1440,126)
    for ci,(title,key,color) in enumerate([("MSE","mse",BLUE),("MAE","mae",TEAL)]):
        x=56+ci*700;b+=text(x,178,title,22,NAVY,700);cx,cy,cw,ch=x+130,205,485,390;maxv=max(vals[t][key] for t in TASKS)*1.10
        for tick in range(5):
            v=maxv*tick/4;yy=cy+ch-ch*v/maxv;b+=line(cx,yy,cx+cw,yy,GRID,1)+text(cx-10,yy+5,f"{v:.2f}",12,GREY,400,"end")
        step=cw/len(TASKS)
        for i,task in enumerate(TASKS):
            v=vals[task][key];bh=ch*v/maxv;xx=cx+i*step+(step-35)/2;yy=cy+ch-bh;b+=rect(xx,yy,35,bh,color,color,4)+text(xx+17.5,cy+ch+25,task,12,NAVY,600,"middle")+text(xx+17.5,yy-8,f"{v:.3f}",11,NAVY,600,"middle")
    b+=rect(56,650,1384,48,"#F5F8FA","#F5F8FA",8)+text(76,681,"Source",15,TEAL,700)+text(145,681,"reports/comparison.csv, task-level Avg rows; values are descriptive and have no uncertainty bars",15,GREY)
    return svg("per_task_performance.svg",1500,730,b,"EvoWorld per-task performance")

if __name__=="__main__":
    print("\n".join(str(p) for p in [architecture(),training_inference(),overall(),per_task()]))
