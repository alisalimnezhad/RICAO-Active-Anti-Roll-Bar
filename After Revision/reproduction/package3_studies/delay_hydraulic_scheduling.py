from __future__ import annotations
import csv, importlib.util, itertools, json, math, os, sys, time
from pathlib import Path
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_3a"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc
HERE = Path(__file__).resolve().parent
AFTER, WORKSPACE = HERE.parents[1], HERE.parents[3]
OUT, FIGURES = AFTER / "outputs" / "package3", AFTER / "figures"
OUT.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
S2A_PATH = HERE.parent / "package2_studies" / "plant_payload_sensitivity.py"
spec = importlib.util.spec_from_file_location("step3a_v14_helpers", S2A_PATH)
if spec is None or spec.loader is None: raise RuntimeError("cannot load V14 plant helpers")
S2A = importlib.util.module_from_spec(spec); sys.modules[spec.name] = S2A; spec.loader.exec_module(S2A)
V14, BASE, P = S2A.V14, S2A.BASE, S2A.PARAM
NOMINAL_GAIN, RESERVE_FIR = V14.nominal_assets()
I0, H, AMP = float(BASE.I0), float(BASE.H), float(BASE.AMP)
DELAY_ROOT = WORKSPACE / "Github_RICAO" / "certified_aarb_v5_rear_audit"
if str(DELAY_ROOT) not in sys.path: sys.path.insert(0, str(DELAY_ROOT))
delay_spec = importlib.util.spec_from_file_location("step3a_delayed_study", DELAY_ROOT / "delay_study.py")
if delay_spec is None or delay_spec.loader is None: raise RuntimeError("cannot load archived delayed lifted model")
DELAY = importlib.util.module_from_spec(delay_spec); sys.modules[delay_spec.name] = DELAY; delay_spec.loader.exec_module(DELAY)
DELAY_DESIGN = json.loads((WORKSPACE / "certified_aarb_v9_delay_aware" / "outputs" / "design.json").read_text())
DELAY_GAIN = np.asarray(DELAY_DESIGN["feedback_gain"], float)
DELAY_FIR = np.asarray(DELAY_DESIGN["coefficients"], float).reshape(2, 6)
SPEEDS = np.array([50.0, 70.0, 75.0])
SCHED_GAINS = [V14.ParametricStudy(speed_kmh=float(v), phases=5).K.copy() for v in SPEEDS]
BALANCED_FIRS = {float(v): np.asarray(json.loads((WORKSPACE / "certified_aarb_v3" / "outputs" / f"bank_scheduled_{str(v).replace('.', 'p')}.json").read_text())["coefficients"], float) for v in SPEEDS}
WITNESS_ROWS = json.loads((AFTER / "outputs" / "package2" / "narrow_amplitude_witnesses.json").read_text())["rows"]
WITNESS = np.asarray(WITNESS_ROWS[1]["witness_normalized_knots"], float)
if len(WITNESS) != 200: raise RuntimeError("expected 200-knot 2-degree witness")
HYD_FIELDS = ("Kv", "tau", "Kx", "bulk", "Vt", "area")
HYD_LABELS = ("K_v", "tau_v", "K_x", "beta_e", "V_t", "A_p")
HYD_BASE = {k: float(getattr(P, k)) for k in HYD_FIELDS}
ZERO = np.zeros(12); SEED = 20261209

def plain(x):
    if isinstance(x, np.ndarray): return [plain(y) for y in x.tolist()]
    if isinstance(x, (np.floating, np.integer, np.bool_)): return plain(x.item())
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [plain(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x): return None
    return x

def save_json(name, data): (OUT / name).write_text(json.dumps(plain(data), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
def save_csv(name, rows):
    if not rows: (OUT / name).write_text("\n", encoding="utf-8"); return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for row in rows: w.writerow({k: json.dumps(plain(row.get(k)), separators=(",", ":")) if isinstance(row.get(k), (list, tuple, dict, np.ndarray)) else plain(row.get(k)) for k in fields})
def nfmt(x): return "--" if x is None or not np.isfinite(float(x)) else f"{float(x):.6g}"

DISPLAY_LABELS = {
    "critical_witness": "Critical witness",
    "reference_trace_4s": "Reference trace (4 s)",
    "fixed_5pct_reserve": r"Fixed 5\% reserve",
    "hydraulic_robust": "Conservative hydraulic",
    "rear_protected_scheduled": "Rear-protected scheduled",
    "balanced_scheduled": "Balanced scheduled",
    "fixed_rear_protected": "Fixed rear-protected",
}
def tex(name, headers, rows, keys):
    row_end = " " + chr(92) * 2
    lines = [r"\begin{tabular}{l" + "r" * (len(headers)-1) + "}", r"\toprule", " & ".join(headers) + row_end, r"\midrule"]
    for row in rows:
        cells = []
        for key in keys:
            value = row.get(key)
            if isinstance(value, (bool, np.bool_)):
                cells.append("yes" if value else "no")
            elif value is None or isinstance(value, (float, int, np.floating, np.integer)):
                cells.append(nfmt(value))
            else:
                cells.append(DISPLAY_LABELS.get(str(value), str(value).replace("_", chr(92) + "_")))
        lines.append(" & ".join(cells) + row_end)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
def ov_payload(mu=0.0, hp=None): return V14.distributed_payload_overrides(float(mu), float(P.h if hp is None else hp))
def make_study(v, gain, overrides=None, phases=9, label=None): return V14.ParametricStudy(speed_kmh=float(v), overrides=dict(overrides or {}), feedback_gain=np.asarray(gain, float), phases=int(phases), label=label)
def eval_full(s, f, phases=21):
    if s.rho_closed >= 1.0: return {"stable": False, "rho": float(s.rho_closed)}
    e=s.evaluate(np.asarray(f,float).reshape(-1), phases=int(phases)); u=np.asarray(e["continuous_upper"],float)
    return {"stable":True,"rho":float(s.rho_closed),"U_front":float(u[0]),"U_rear":float(u[1]),"front_current_mA":float(u[2]*I0*1000),"rear_current_mA":float(u[3]*I0*1000),"peak_current_mA":float(max(u[2:4])*I0*1000),"max_utilization":float(np.max(u[2:])),"limiting_output":s.names[int(np.argmax(u[2:]))+2],"phase_count":int(phases),"raw":e}
def eval_ltr_only(s, fir, phases=9):
    if s.rho_closed >= 1.0: return {"stable": False, "rho": float(s.rho_closed)}
    phase_times=np.linspace(0.0,s.h,int(phases)); maps=s.maps(phase_times); g=s.combine_maps(maps,np.asarray(fir,float).reshape(-1))
    upper=np.zeros((int(phases),2)); primal=np.zeros_like(upper)
    for q in range(int(phases)):
        for output in range(2):
            u,_,pr,_=s.support(g[q,output],return_witness=True);upper[q,output]=u;primal[q,output]=pr
    correction,_,_=s._intersample_correction(np.asarray(fir,float).reshape(-1),s.h/(int(phases)-1))
    cont=np.max(upper,axis=0)+correction[:2]
    return {"stable":True,"rho":float(s.rho_closed),"U_front":float(cont[0]),"U_rear":float(cont[1]),"phase_primal":primal,"phase_upper":upper}

def margin_pct(baseline, proposed):
    if not baseline.get("stable") or not proposed.get("stable"): return None, None
    lower=float(np.max(baseline["raw"]["phase_primal"][:,1])); m=lower-proposed["raw"]["continuous_upper"][1]
    return m,100*m/lower if lower>0 else None
def hyd_overrides(factors): return {k: HYD_BASE[k]*float(v) for k,v in zip(HYD_FIELDS,factors)}
def interp(v, vals): return V14.v4.interpolate_schedule(float(v), SPEEDS, vals)

def task_delay():
    print("Step 3-A: delay mismatch sweep", flush=True)
    loads=[(0.,float(P.h),"nominal"),(.10,float(P.h),"payload-mid"),(.10,1.80,"payload-high")]
    plants=[{"speed":v,"mu":mu,"hp":hp,"label":f"{v:g}-{tag}","overrides":ov_payload(mu,hp)} for v in (50.,70.,75.) for mu,hp,tag in loads]
    rows=[]; summaries=[]
    for tau_ms in (0.,2.5,5.,7.5,10.):
        for pnt in plants:
            s=DELAY.DelayedParametricStudy(speed_kmh=pnt["speed"], overrides=pnt["overrides"], feedback_gain=DELAY_GAIN, phases=9, delay_s=tau_ms/1000., label=pnt["label"])
            row={"delay_ms":tau_ms,"speed_kmh":pnt["speed"],"mass_fraction":pnt["mu"],"payload_height_m":pnt["hp"],"plant":pnt["label"],"rho":float(s.rho_closed),"stable":bool(s.rho_closed<1)}
            if row["stable"]:
                e=eval_full(s,DELAY_FIR,21); row.update({k:v for k,v in e.items() if k!="raw"})
                b=eval_full(DELAY.DelayedParametricStudy(speed_kmh=pnt["speed"],overrides=pnt["overrides"],feedback_gain=DELAY_GAIN,phases=9,delay_s=tau_ms/1000.),ZERO,21)
                low=float(np.max(b["raw"]["phase_primal"][:,1])); row["rear_margin_percent"]=100*(low-row["U_rear"])/low if low>0 else None
            else: row.update({"U_front":None,"U_rear":None,"max_utilization":None,"peak_current_mA":None,"rear_margin_percent":None})
            rows.append(row); print(f" delay={tau_ms:g} plant={pnt['label']} rho={s.rho_closed:.6f}",flush=True)
        group=[r for r in rows if r["delay_ms"]==tau_ms]; st=[r for r in group if r["stable"]]
        summaries.append({"delay_ms":tau_ms,"plant_count":len(group),"stable_count":len(st),"rho_min":min(r["rho"] for r in group),"rho_max":max(r["rho"] for r in group),"worst_U_front":max((r["U_front"] for r in st),default=None),"worst_U_rear":max((r["U_rear"] for r in st),default=None),"max_utilization":max((r["max_utilization"] for r in st),default=None),"peak_current_mA":max((r["peak_current_mA"] for r in st),default=None),"min_rear_margin_percent":min((r["rear_margin_percent"] for r in st if r["rear_margin_percent"] is not None),default=None)})
    save_json("delay_static_sweep.json",{"protocol":{"delay_aware_gain_FIR":"archived alpha=0.180 5-ms design held fixed","nine_model_skeleton":True,"unstable_LP_skipped":True,"phase_count":21},"summary":summaries,"rows":rows});save_csv("delay_static_sweep.csv",rows)
    tex("delay_static_sweep.tex",["Delay (ms)","Stable","Min $\\rho$","Max $\\rho$","Worst $U_F$","Worst $U_R$","Utilization","Current (mA)"],summaries,["delay_ms","stable_count","rho_min","rho_max","worst_U_front","worst_U_rear","max_utilization","peak_current_mA"])
    return summaries

def history_interp(times, vals, t): return 0.0 if t<0 else float(np.interp(t,times,vals))
def sim_delay_jitter(s,bounds,seed,kind):
    dt=.001; n=4000; times=np.arange(n+1)*dt
    if kind=="critical_witness":
        knots=np.r_[0.,WITNESS]; kt=np.arange(len(knots))*H; steering=np.interp(times,kt,knots,left=0.,right=0.)*AMP
    else:
        raw=np.loadtxt(WORKSPACE/"validation"/"data"/"steering.csv",delimiter=",",skiprows=1); steering=np.interp(times,raw[:,0],raw[:,1],left=0.,right=float(raw[-1,1]))
    normalized=steering/AMP; xhist=np.zeros((n+1,10)); rng=np.random.default_rng(seed); d=rng.uniform(bounds[0],bounds[1],200)/1000.
    a,b,g0,g1=BASE.foh_zoh_lift(s.A,s.B,s.D,dt,dt); currents=[]; ys=[]
    for k in range(200):
        ix=k*20; td=k*H-d[k]
        xd=np.array([history_interp(times[:ix+1],xhist[:ix+1,j],td) for j in range(10)])
        feed=np.zeros(2)
        for tap in range(6): feed+=DELAY_FIR[:,tap]*history_interp(times,normalized,td-tap*H)
        u=-DELAY_GAIN@xd+I0*feed; currents.append(u)
        for j in range(20):
            z=ix+j; xhist[z+1]=a@xhist[z]+b@u+g0*steering[z]+g1*steering[z+1]
            ys.append(s.C@xhist[z+1]+s.Du@u+s.Ddelta*steering[z+1])
    y=np.asarray(ys); c=np.asarray(currents); nl=np.max(np.abs(y[:,2:]))
    return {"jitter_ms":list(map(float,bounds)),"seed":int(seed),"steering_case":kind,"peak_front_LTR":float(np.max(np.abs(y[:,0]))),"peak_rear_LTR":float(np.max(np.abs(y[:,1]))),"front_current_mA":float(np.max(np.abs(c[:,0]))*1000),"rear_current_mA":float(np.max(np.abs(c[:,1]))*1000),"peak_current_mA":float(np.max(np.abs(c))*1000),"max_utilization":float(nl),"bounded":bool(np.isfinite(xhist).all()),"feasible":bool(nl<=1+1e-8),"max_state":float(np.max(np.abs(xhist))),"latency_samples_ms":d*1000}
def task_jitter():
    print("Step 3-A: deterministic jitter trajectory replay",flush=True); rows=[]
    for label,v,ov,seed in (("70-nominal",70.,ov_payload(),2026120910),("75-high-payload",75.,ov_payload(.10,1.8),2026120920)):
        p=make_study(v,DELAY_GAIN,ov,5,label); 
        for j,bounds in enumerate(((3.,7.),(0.,10.))):
            for q,kind in enumerate(("critical_witness","reference_trace_4s")):
                r=sim_delay_jitter(p,bounds,seed+j*10+q,kind);r.update({"plant":label,"speed_kmh":v,"payload_fraction":.1 if v==75 else 0.});rows.append(r)
                print(f" jitter {label} {bounds} {kind} rear={r['peak_rear_LTR']:.5f} current={r['peak_current_mA']:.3f}",flush=True)
    save_json("delay_jitter_trajectories.json",{"protocol":{"fixed_nominal_delay_ms":5,"online_delay_measurement":False,"jitter_model":"seeded iid uniform per 20-ms update","integration":"exact 1-ms FOH/ZOH steps","reference_trace":"unscaled; outside steering polytope"},"rows":rows});save_csv("delay_jitter_trajectories.csv",rows)
    tex("delay_jitter_trajectories.tex",["Plant","Range (ms)","Steering","$R_F$","$R_R$","$I_{max}$ mA","Max utilization","Finite","Feasible"],rows,["plant","jitter_ms","steering_case","peak_front_LTR","peak_rear_LTR","peak_current_mA","max_utilization","bounded","feasible"])
    return rows

def task_hydraulic():
    print("Step 3-A: hydraulic corner stability and support screening",flush=True)
    corners=list(itertools.product((-1.,1.),repeat=6)); records=[]; bank=[]
    for idx,signs in enumerate(corners):
        fac=1+.05*np.asarray(signs);ov=hyd_overrides(fac);s=make_study(70.,NOMINAL_GAIN,ov,5,f"corner-{idx}");r={"corner_id":idx,"signs":list(signs),"factors":fac.tolist(),"rho_nominal_gain":float(s.rho_closed),"stable_nominal_gain":bool(s.rho_closed<1)}
        if s.rho_closed<1:
            e=eval_full(s,RESERVE_FIR,5);r.update({"fixed_U_front":e["U_front"],"fixed_U_rear":e["U_rear"],"fixed_max_utilization":e["max_utilization"],"fixed_current_mA":e["peak_current_mA"]})
        else:r.update({"fixed_U_front":None,"fixed_U_rear":None,"fixed_max_utilization":None,"fixed_current_mA":None})
        records.append(r);bank.append((signs,fac,ov,s,r))
        if (idx+1)%16==0: print(f"  joint +/-5% corners {idx+1}/64",flush=True)
    alpha_grid=np.round(np.arange(1.,0.,-.05),2);checks=[]
    for a in alpha_grid:
        rr=[np.max(np.abs(np.linalg.eigvals(s.ad-s.bd_phys@(a*NOMINAL_GAIN)))) for _,_,_,s,_ in bank]
        checks.append({"alpha":float(a),"stable_count":int(np.sum(np.asarray(rr)<1)),"rho_max":float(max(rr))})
    poss=[r["alpha"] for r in checks if r["stable_count"]==64]
    if not poss: raise RuntimeError("gain search found no common stable scale for +/-5% corners")
    alpha=max(poss)
    stable=sorted((r for r in records if r["stable_nominal_gain"]),key=lambda r:r["rho_nominal_gain"],reverse=True)
    util=sorted((r for r in records if r["fixed_max_utilization"] is not None),key=lambda r:r["fixed_max_utilization"],reverse=True)
    ids={0}|{r["corner_id"] for r in stable[:4]}|{r["corner_id"] for r in util[:4]}
    selected=[z for z in bank if z[4]["corner_id"] in ids]
    studies=[make_study(70.,alpha*NOMINAL_GAIN,ov,5,f"robust-{r['corner_id']}") for _,_,ov,_,r in selected]
    caps=np.full((len(studies),16),.93);caps[:,:2]=np.inf;caps[:,2:4]=.93
    result=V14.v4.RobustDesigner(studies,objective_outputs=(0,1),caps=caps).synthesize([ZERO,RESERVE_FIR.reshape(-1)],tolerance=3e-5,max_iterations=100,verbose=True)
    rfir=np.asarray(result.f).reshape(2,6); compar=[]
    nominal=make_study(70.,NOMINAL_GAIN,{},5,"nominal-LQR");nomfix=eval_full(nominal,RESERVE_FIR,41);base_nom=eval_full(nominal,ZERO,41)
    fmargin,fpercent=margin_pct(base_nom,nomfix);nomfix["rear_margin_absolute"]=fmargin;nomfix["rear_margin_percent"]=fpercent
    nomrob=make_study(70.,alpha*NOMINAL_GAIN,{},5,"nominal-robust");robe=eval_full(nomrob,rfir,41); rmargin,rpct=margin_pct(base_nom,robe);robe["rear_margin_percent"]=rpct
    for name,gain,fir in (("fixed_5pct_reserve",NOMINAL_GAIN,RESERVE_FIR.reshape(-1)),("hydraulic_robust",alpha*NOMINAL_GAIN,rfir.reshape(-1))):
        for _,fac,ov,_,r in selected:
            s=make_study(70.,gain,ov,5,name);e=eval_full(s,fir,21);b=make_study(70.,NOMINAL_GAIN,ov,5,"matched-LQR");be=eval_full(b,ZERO,21);low=float(np.max(be["raw"]["phase_primal"][:,1])) if be["stable"] else None
            e.update({"controller":name,"corner_id":r["corner_id"],"rear_baseline_lower":low,"rear_margin_percent":100*(low-e["U_rear"])/low if e["stable"] and low else None,"factors":fac.tolist()});compar.append(e)
    sampler=qmc.Sobol(d=6,scramble=True,seed=SEED);units=sampler.random_base2(m=7);sob=[]
    for i,u in enumerate(units):
        fac=.95+.10*u;ov=hyd_overrides(fac);b=make_study(70.,NOMINAL_GAIN,ov,5,f"sobol-baseline-{i}");be=eval_full(b,ZERO,9);low=float(np.max(be["raw"]["phase_primal"][:,1])) if be["stable"] else None
        for name,gain,fir in (("fixed_5pct_reserve",NOMINAL_GAIN,RESERVE_FIR.reshape(-1)),("hydraulic_robust",alpha*NOMINAL_GAIN,rfir.reshape(-1))):
            s=make_study(70.,gain,ov,5,f"sobol-{name}-{i}");e=eval_full(s,fir,9);rp=bool(e["stable"] and low is not None and e["U_rear"]<=low);feas=bool(e["stable"] and e["max_utilization"]<=1+2e-8);e.update({"sample":i,"controller":name,"factors":fac.tolist(),"rear_pass":rp,"feasible":feas,"full_pass":rp and feas});sob.append(e)
        if (i+1)%32==0:print(f"  hydraulic Sobol {i+1}/128",flush=True)
    sobsum=[]
    for name in ("fixed_5pct_reserve","hydraulic_robust"):
        ss=[r for r in sob if r["controller"]==name];st=[r for r in ss if r["stable"]]
        sobsum.append({"controller":name,"count":len(ss),"stable":sum(r["stable"] for r in ss),"feasible":sum(r["feasible"] for r in ss),"rear_pass":sum(r["rear_pass"] for r in ss),"full_pass":sum(r["full_pass"] for r in ss),"rho_max":max(r["rho"] for r in ss),"util_max_stable":max((r["max_utilization"] for r in st),default=None)})
    checks10=[]
    mats=[]
    for signs in corners:
        s=make_study(70.,NOMINAL_GAIN,hyd_overrides(1+.1*np.asarray(signs)),5);mats.append((s.ad,s.bd_phys))
    for a in alpha_grid:
        rr=[np.max(np.abs(np.linalg.eigvals(ad-bd@(a*NOMINAL_GAIN)))) for ad,bd in mats];checks10.append({"alpha":float(a),"stable_count":int(np.sum(np.asarray(rr)<1)),"rho_max":float(max(rr))})
    stab10=[r["alpha"] for r in checks10 if r["stable_count"]==64]
    for row in compar: row.pop("raw",None)
    for row in sob: row.pop("raw",None)
    data={"protocol":{"parameters":list(HYD_LABELS),"joint_corner_vertices":64,"pm5_support_screen_phases":5,"design_selected_corner_ids":sorted(ids),"design_guards":0.93,"sobol_count":128,"sobol_seed":SEED,"sobol_phases":9,"interpretation":"finite screens, not a continuum certificate"},"alpha_pm5":checks,"selected_alpha":alpha,"corner_screen":records,"selected_corner_comparison":compar,"nominal":{"fixed_5pct":{k:v for k,v in nomfix.items() if k!="raw"},"hydraulic_robust":{k:v for k,v in robe.items() if k!="raw"},"design_gamma":float(result.gamma),"iterations":len(result.history),"scenario_count":len(result.scenarios),"fir_coefficients":rfir.tolist()},"sobol_summary":sobsum,"sobol_rows":sob,"alpha_pm10":checks10,"maximum_stable_alpha_pm10":max(stab10) if stab10 else None,"pm10_requires_derating_below_pm5_alpha":not any(r["alpha"]==alpha and r["stable_count"]==64 for r in checks10)}
    save_json("hydraulic_robustness.json",data);save_csv("hydraulic_corner_screen.csv",records);save_csv("hydraulic_corner_comparison.csv",compar);save_csv("hydraulic_sobol_128.csv",sob);tex("hydraulic_nominal_tradeoff.tex",["Design","$U_F$","$U_R$","Rear margin (\\%)","Max util.","Current (mA)"],[{"name":"Fixed 5\\% reserve",**nomfix},{"name":f"Robust $\\alpha = {alpha:.2f}$",**robe}],["name","U_front","U_rear","rear_margin_percent","max_utilization","peak_current_mA"]);tex("hydraulic_sobol_summary.tex",["Controller","Stable","Feasible","Rear pass","Full pass","Max $\\rho$","Max util."],sobsum,["controller","stable","feasible","rear_pass","full_pass","rho_max","util_max_stable"])
    return data,rfir

def schedule_values(name,firs):
    if name=="rear_protected_scheduled": return SCHED_GAINS,firs
    if name=="balanced_scheduled": return SCHED_GAINS,[BALANCED_FIRS[float(v)] for v in SPEEDS]
    return [NOMINAL_GAIN]*3,[RESERVE_FIR.reshape(-1)]*3
def ctrl_at(name,v,firs):
    kg,fg=schedule_values(name,firs)
    return (NOMINAL_GAIN.copy(),RESERVE_FIR.reshape(-1).copy()) if name=="fixed_rear_protected" else (interp(v,kg),interp(v,fg))
def point_rows():
    ans=[]
    for v in np.linspace(50,75,6):
        ans.append((float(v),0.,float(P.h)))
        for mu in (.05,.10):
            for hp in (float(P.h),1.475,1.8):ans.append((float(v),mu,hp))
    return ans
def schedule_eval(v,mu,hp,name,firs,phases=9):
    gain,fir=ctrl_at(name,v,firs); ov=ov_payload(mu,hp);s=make_study(v,gain,ov,5,f"{name}-{v:g}-{mu:g}-{hp:g}");e=eval_ltr_only(s,fir,phases)
    bgain=interp(v,SCHED_GAINS);b=make_study(v,bgain,ov,5,"scheduled-LQR-base");be=eval_ltr_only(b,ZERO,phases);low=float(np.max(be["phase_primal"][:,1])) if be["stable"] else None
    mp=100*(low-e["U_rear"])/low if e["stable"] and low else None
    e.update({"controller":name,"speed_kmh":v,"mass_fraction":mu,"payload_height_m":hp,"baseline_rear_lower":low,"rear_margin_percent":mp,"rear_pass":bool(mp is not None and mp>0)})
    return e
def synth_schedule():
    print("Step 3-A: independent rear-reserve FIR synthesis at speed nodes",flush=True)
    partial=OUT/"rear_schedule_nodes_partial.json"
    nodes=json.loads(partial.read_text()) if partial.exists() else []
    firs=[np.asarray(r["coefficients"],float) for r in nodes]
    for idx,v in enumerate(SPEEDS):
        if any(abs(float(r["speed_kmh"])-float(v))<1e-10 for r in nodes): continue
        s=make_study(v,SCHED_GAINS[idx],{},5,f"rear-node-{v:g}");b=eval_full(s,ZERO,9);lower=float(np.max(b["raw"]["phase_primal"][:,1]));cap=max(0.,.95*lower-float(b["raw"]["interpolation_correction"][1])-1e-5)
        caps=np.full((1,16),.94);caps[:,:2]=np.inf;caps[:,2:4]=.94;caps[0,1]=cap
        res=V14.v4.RobustDesigner([s],objective_outputs=(0,),caps=caps).synthesize([ZERO,RESERVE_FIR.reshape(-1)],tolerance=3e-5,max_iterations=100,verbose=True)
        f=np.asarray(res.f).reshape(-1);e=eval_full(s,f,41);row={"speed_kmh":float(v),"rear_baseline_lower":lower,"rear_cap":cap,"U_front":e["U_front"],"U_rear":e["U_rear"],"max_utilization":e["max_utilization"],"peak_current_mA":e["peak_current_mA"],"rear_margin_percent":100*(lower-e["U_rear"])/lower,"gamma":float(res.gamma),"iterations":len(res.history),"coefficients":f.tolist()};nodes.append(row);firs.append(f);partial.write_text(json.dumps(plain(nodes),indent=2)+"\n",encoding="utf-8");print(f" node {v:g} U_F={e['U_front']:.6f} U_R={e['U_rear']:.6f}",flush=True)
    order=np.argsort([r["speed_kmh"] for r in nodes]);nodes=[nodes[i] for i in order];firs=[np.asarray(nodes[i]["coefficients"],float) for i in range(len(nodes))]
    return nodes,firs
def task_schedule(firs):
    print("Step 3-A: 42 structured plants and dense speed grid",flush=True)
    nodes=json.loads((OUT/"rear_schedule_nodes_partial.json").read_text())
    rows=[]
    for i,(v,mu,hp) in enumerate(point_rows(),1):
        for name in ("rear_protected_scheduled","balanced_scheduled","fixed_rear_protected"): rows.append(schedule_eval(v,mu,hp,name,firs,9))
        if i%7==0:print(f"  structured {i}/42",flush=True)
    summ=[]
    for name in ("rear_protected_scheduled","balanced_scheduled","fixed_rear_protected"):
        sub=[r for r in rows if r["controller"]==name];st=[r for r in sub if r["stable"]]
        summ.append({"controller":name,"count":len(sub),"stable":sum(r["stable"] for r in sub),"rear_pass":sum(r["rear_pass"] for r in sub),"rear_pass_rate_percent":100*sum(r["rear_pass"] for r in sub)/len(sub),"worst_front":max(r["U_front"] for r in st),"worst_rear":max(r["U_rear"] for r in st),"worst_axle":max(max(r["U_front"],r["U_rear"]) for r in st),"rho_max":max(r["rho"] for r in sub)})
    dense=[]
    for v in np.arange(50.,76.):
        for mu,hp,load in ((0.,float(P.h),"nominal"),(.1,1.8,"high-payload")):
            for name in ("rear_protected_scheduled","balanced_scheduled","fixed_rear_protected"):
                r=schedule_eval(float(v),mu,hp,name,firs,9);r["load_case"]=load;dense.append(r)
        if int(v)%5==0:print(f"  dense speed {v:g} km/h",flush=True)
    ds=[]
    for name in ("rear_protected_scheduled","balanced_scheduled","fixed_rear_protected"):
        for load in ("nominal","high-payload"):
            sub=sorted((r for r in dense if r["controller"]==name and r["load_case"]==load),key=lambda r:r["speed_kmh"]);uf=np.array([r["U_front"] for r in sub]);ur=np.array([r["U_rear"] for r in sub]);
            ds.append({"controller":name,"load_case":load,"rho_max":max(r["rho"] for r in sub),"max_step_UF":float(np.max(np.abs(np.diff(uf)))),"max_step_UR":float(np.max(np.abs(np.diff(ur)))),"max_slope_UF_per_kmh":float(np.max(np.abs(np.diff(uf)))),"max_slope_UR_per_kmh":float(np.max(np.abs(np.diff(ur)))),"worst_UF":float(np.max(uf)),"worst_UR":float(np.max(ur)),"rear_pass_count":sum(r["rear_pass"] for r in sub)})
    data={"protocol":{"nodes_kmh":SPEEDS.tolist(),"node_gains_and_firs":"linearly interpolated","node_rear_guard":"95% of sampled-LQR feasible rear witness","structured_count":42,"dense_grid_kmh":list(range(50,76)),"dense_phase_count":9,"continuum_proof":False},"node_designs":nodes,"structured_summary":summ,"structured_rows":rows,"dense_summary":ds,"dense_rows":dense,"archived_balanced_reference_worst_axle":.049,"archived_fixed_rear_protected_reference_worst_axle":.059}
    save_json("rear_protected_speed_schedule.json",data);save_csv("rear_protected_speed_schedule_42.csv",rows);save_csv("speed_schedule_dense_grid.csv",dense)
    tex("speed_schedule_42_summary.tex",["Controller","Stable","Rear pass","Rate (\\%)","Worst $U_F$","Worst $U_R$","Worst axle","Max $\\rho$"],summ,["controller","stable","rear_pass","rear_pass_rate_percent","worst_front","worst_rear","worst_axle","rho_max"])
    tex("speed_schedule_dense_summary.tex",["Controller","Load","Max $\\rho$","Step $U_F$","Step $U_R$","Worst $U_F$","Worst $U_R$"],ds,["controller","load_case","rho_max","max_step_UF","max_step_UR","worst_UF","worst_UR"])
    return summ,ds,dense

def simulate_speed(profile,payload,name,bias,seed,firs):
    dt=.001;updates=200;substeps=20;nodes=SPEEDS.copy();plants=[make_study(v,SCHED_GAINS[i],payload,5) for i,v in enumerate(nodes)];As=[s.A for s in plants];Bs=[s.B for s in plants];Ds=[s.D for s in plants];Cs=[s.C for s in plants];actual=np.linspace(50,75,updates+1) if profile=="acceleration" else np.linspace(75,50,updates+1);rng=np.random.default_rng(seed);noise=rng.uniform(-2,2,updates);meas=np.clip(actual[:-1]+bias+noise,50,75);knots=np.r_[0.,WITNESS];x=np.zeros(10);ys=[];us=[];kg=[];fg=[]
    for k in range(updates):
        v=float(actual[k]);vh=float(meas[k]);gain,fir=ctrl_at(name,vh,firs);feed=np.zeros(2)
        for tap in range(6):
            j=k-tap
            if 0<=j<len(knots):feed+=fir.reshape(2,6)[:,tap]*knots[j]
        u=-gain@x+I0*feed;us.append(u);kg.append(gain);fg.append(fir)
        A=interp(v,As);B=interp(v,Bs);D=interp(v,Ds);C=interp(v,Cs);ad,bd,g0,g1=BASE.foh_zoh_lift(A,B,D,dt,dt)
        d0=AMP*knots[k];d1=AMP*(knots[k+1] if k+1<len(knots) else 0.)
        for j in range(substeps):
            a=d0+(d1-d0)*j/substeps;b=d0+(d1-d0)*(j+1)/substeps;x=ad@x+bd@u+g0*a+g1*b;ys.append(C@x+plants[0].Du@u+plants[0].Ddelta*b)
    y=np.asarray(ys);u=np.asarray(us);kg=np.asarray(kg);fg=np.asarray(fg);return {"profile":profile,"controller":name,"payload":"high" if payload else "nominal","bias_kmh":bias,"seed":seed,"speed_error_kmh":(meas-actual[:-1]).tolist(),"acceleration_m_s2":(25/3.6/4)*(1 if profile=="acceleration" else -1),"peak_front_LTR":float(np.max(np.abs(y[:,0]))),"peak_rear_LTR":float(np.max(np.abs(y[:,1]))),"peak_current_mA":float(np.max(np.abs(u))*1000),"max_utilization":float(np.max(np.abs(y[:,2:]))),"bounded":bool(np.isfinite(y).all() and np.isfinite(x).all() and np.isfinite(u).all()),"feasible":bool(np.max(np.abs(y[:,2:]))<=1+1e-8),"max_gain_step_norm":float(np.max(np.linalg.norm(np.diff(kg,axis=0).reshape(199,-1),axis=1))),"max_fir_step_norm":float(np.max(np.linalg.norm(np.diff(fg,axis=0).reshape(199,-1),axis=1)))}
def task_timevary(firs):
    print("Step 3-A: time-varying speed trajectories",flush=True);rows=[];seed=2026121000
    for tag,payload in (("nominal",{}),("high",ov_payload(.1,1.8))):
        for prof in ("acceleration","braking"):
            for bias in (-3.,3.):
                for name in ("rear_protected_scheduled","balanced_scheduled"):
                    r=simulate_speed(prof,payload,name,bias,seed,firs);r["payload_case"]=tag;rows.append(r);seed+=1;print(f" {prof}/{tag}/{name}/{bias:+g}: {r['peak_front_LTR']:.5f}/{r['peak_rear_LTR']:.5f}",flush=True)
    for row in rows:
        err=np.asarray(row["speed_error_kmh"],float)
        row["mean_speed_error_kmh"]=float(np.mean(err))
        row["rms_speed_error_kmh"]=float(np.sqrt(np.mean(err**2)))
        row["max_abs_speed_error_kmh"]=float(np.max(np.abs(err)))
    save_json("speed_time_varying_trajectories.json",{"protocol":{"profiles":"50-to-75 and 75-to-50 km/h linearly over 4 s","longitudinal_acceleration_m_s2":25/3.6/4,"measurement_error":"fixed +/-3 km/h bias plus seeded uniform +/-2 km/h noise","steering":"archived 2-degree witness","integration":"frozen speed per 20-ms control interval, exact 1-ms FOH/ZOH substeps","scope":"trajectory replay, not a time-varying plant certificate"},"rows":rows});save_csv("speed_time_varying_trajectories.csv",rows)
    tex("speed_time_varying_trajectories.tex",["Profile","Payload","Controller","Bias","$R_F$","$R_R$","Current mA","Utilization","Finite","Feasible"],rows,["profile","payload_case","controller","bias_kmh","peak_front_LTR","peak_rear_LTR","peak_current_mA","max_utilization","bounded","feasible"]);return rows

def figure(delay,hyd,sched,jitter):
    plt.rcParams.update({"font.size":9,"axes.labelsize":9,"axes.titlesize":10,"legend.fontsize":8,"pdf.fonttype":42,"ps.fonttype":42});fig,ax=plt.subplots(1,3,figsize=(13.5,4.6),constrained_layout=True)
    delay_positions=np.arange(len(delay)); jitter_cases=[r for r in jitter if r["steering_case"]=="critical_witness"]
    positions=np.arange(len(delay),len(delay)+len(jitter_cases)); ax[0].plot(delay_positions,[r["rho_max"] for r in delay],"ko-",label=r"max $\rho$")
    ax[0].axhline(1.,color=".4",linestyle=":",linewidth=1); ax[0].set_ylabel("Spectral radius"); ax[0].set_title("(a) Delay stability and jitter response"); ax[0].grid(True,axis="y",color=".85")
    ax0b=ax[0].twinx(); ax0b.bar(positions,[r["peak_rear_LTR"] for r in jitter_cases],width=.55,color=".72",edgecolor="black",hatch="xx",label="jitter rear peak"); ax0b.set_ylabel("Jitter witness rear LTR peak")
    labels=[f"{r['delay_ms']:g}" for r in delay]+[f"{int(r['speed_kmh'])} {r['jitter_ms'][0]:g}–{r['jitter_ms'][1]:g}" for r in jitter_cases]
    ax[0].set_xticks(np.r_[delay_positions,positions],labels,rotation=45,ha="right",fontsize=8);ax[0].set_xlabel("Fixed delay (ms); jitter bars: speed and range")
    h1,l1=ax[0].get_legend_handles_labels();h2,l2=ax0b.get_legend_handles_labels();ax[0].legend(h1+h2,l1+l2,frameon=False,loc="upper left")
    nom=hyd["nominal"];a=[nom["fixed_5pct"],nom["hydraulic_robust"]];x=np.arange(2);ax[1].bar(x-.17,[r["U_front"] for r in a],.34,facecolor="white",edgecolor="black",hatch="///",label=r"$U_F$");ax[1].bar(x+.17,[r["U_rear"] for r in a],.34,color=".55",edgecolor="black",label=r"$U_R$");ax[1].set_xticks(x,["Fixed 5%",f"Robust $\\alpha={hyd['selected_alpha']:.2f}$"],rotation=12);ax[1].set_ylabel("Nominal LTR upper estimate");ax[1].set_title("(b) Hydraulic redesign");ax[1].legend(frameon=False);ax[1].grid(axis="y",color=".88")
    for name,style in (("rear_protected_scheduled",("k","-","o")),("balanced_scheduled",(".35","--","s")),("fixed_rear_protected",(".6",":","^"))):
        sub=sorted((r for r in sched["dense_rows"] if r["controller"]==name and r["load_case"]=="nominal"),key=lambda r:r["speed_kmh"]);ax[2].plot([r["speed_kmh"] for r in sub],[r["U_front"] for r in sub],color=style[0],linestyle=style[1],marker=style[2],markevery=5,label=name.replace("_"," "))
    ax[2].set_xlabel("Speed (km/h)");ax[2].set_ylabel(r"Front LTR upper estimate $U_F$");ax[2].set_title("(c) Dense static speed grid");ax[2].grid(True,color=".88");ax[2].legend(frameon=False)
    fig.savefig(FIGURES/"package3_delay_hydraulic_scheduling.png",dpi=600,bbox_inches="tight");fig.savefig(FIGURES/"package3_delay_hydraulic_scheduling.pdf",bbox_inches="tight");plt.close(fig)
def summary_md(delay,jitter,hyd,sched,dense,tv,nodes,elapsed):
    d5=next(r for r in delay if r["delay_ms"]==5);d10=next(r for r in delay if r["delay_ms"]==10);sob={r["controller"]:r for r in hyd["sobol_summary"]};sc={r["controller"]:r for r in sched};lines=["# Step 3-A executed summary","","Only delay/jitter, hydraulic robustness and speed scheduling were run. Results below were generated by the new driver and archived model/controller inputs.","","## Delay and jitter",f"- Matched 5-ms point: {d5['stable_count']}/{d5['plant_count']} skeleton plants stable; max rho {d5['rho_max']:.6f}; worst front/rear bounds {d5['worst_U_front']:.6f}/{d5['worst_U_rear']:.6f}; peak current {d5['peak_current_mA']:.3f} mA and max utilization {d5['max_utilization']:.6f}.",f"- At 7.5 ms all {next(r for r in delay if r['delay_ms']==7.5)['stable_count']}/9 remain stable but max utilization reaches {next(r for r in delay if r['delay_ms']==7.5)['max_utilization']:.3f}; at 10-ms actual latency only {d10['stable_count']}/{d10['plant_count']} remain stable (max rho {d10['rho_max']:.6f}). The design assumes a fixed nominal 5-ms delay and no online delay estimate.",f"- Seeded jitter trajectories finite: {sum(r['bounded'] for r in jitter)}/{len(jitter)}; constraint-feasible: {sum(r['feasible'] for r in jitter)}/{len(jitter)}; unscaled reference-trace replays are outside the declared steering family.","","## Hydraulic robustness",f"- Checked all 64 joint +/-5% hydraulic corners for stability and coarse 5-phase fixed-reserve support; the robust exchange-LP bank uses {len(hyd['protocol']['design_selected_corner_ids'])} selected corners at alpha={hyd['selected_alpha']:.2f} with 0.93 guards.",f"- Nominal fixed bounds: {hyd['nominal']['fixed_5pct']['U_front']:.6f}/{hyd['nominal']['fixed_5pct']['U_rear']:.6f}, peak current {hyd['nominal']['fixed_5pct']['peak_current_mA']:.3f} mA, rear margin {hyd['nominal']['fixed_5pct']['rear_margin_percent']:.3f}%; robust bounds {hyd['nominal']['hydraulic_robust']['U_front']:.6f}/{hyd['nominal']['hydraulic_robust']['U_rear']:.6f}, peak current {hyd['nominal']['hydraulic_robust']['peak_current_mA']:.3f} mA, rear margin {hyd['nominal']['hydraulic_robust']['rear_margin_percent']:.3f}%.",f"- 128 hydraulic-only Sobol full passes: fixed {sob['fixed_5pct_reserve']['full_pass']}/128, robust {sob['hydraulic_robust']['full_pass']}/128. These are deterministic samples, not probabilities or continuum enclosures.",f"- Selected 7-corner support bank: robust stable {hyd['selected_bank_summary'][1]['stable_count']}/7, max rho {hyd['selected_bank_summary'][1]['rho_max']:.6f}, max utilization {hyd['selected_bank_summary'][1]['max_utilization']:.6f}, rear passes {hyd['selected_bank_summary'][1]['rear_pass_count']}/7. Largest alpha stable on all 64 +/-10% corners: {hyd['maximum_stable_alpha_pm10']}; the selected +/-5% alpha needs further derating for that finite +/-10% vertex check.","","## Speed scheduling",f"- Rear-protected node designs at 50/70/75 km/h are saved in JSON with coefficients. On the 42 structured points: protected worst axle/pass {sc['rear_protected_scheduled']['worst_axle']:.6f}/{sc['rear_protected_scheduled']['rear_pass']}/42; balanced {sc['balanced_scheduled']['worst_axle']:.6f}/{sc['balanced_scheduled']['rear_pass']}/42; fixed reserve {sc['fixed_rear_protected']['worst_axle']:.6f}/{sc['fixed_rear_protected']['rear_pass']}/42.",f"- Dense 1-km/h grids report maximum rho {max(r['rho_max'] for r in dense):.6f}; rear-protected scheduled step changes stay below {max(r['max_step_UF'] for r in dense if r['controller']=='rear_protected_scheduled'):.6g} front and {max(r['max_step_UR'] for r in dense if r['controller']=='rear_protected_scheduled'):.6g} rear per km/h. Time-varying replays are finite in {sum(r['bounded'] for r in tv)}/{len(tv)} and feasible in {sum(r['feasible'] for r in tv)}/{len(tv)} with continuous gain/FIR interpolation and no node switching; these remain trajectories, not formal time-varying bounds.","","## Artifact scope", "- Tables, JSON, CSV, summary figure, and study script are persisted under `outputs/package3/` and `figures/`.","- Package 1/2 studies were not rerun. Step 3-B observer/noise and expanded nonlinear studies remain out of scope.",f"- Final cache/finalization invocation: {elapsed:.1f} s; earlier sequential commands performed the study computations.",""]
    (OUT/"Step3A_Summary.md").write_text("\n".join(lines),encoding="utf-8")
def longtable_file(name, caption, label, headers, rows, keys):
    row_end=" "+chr(92)*2
    aligns="r"*len(headers)
    lines=[rf"\begin{{longtable}}{{{aligns}}}",rf"\caption{{{caption}}}\label{{{label}}}"+row_end,r"\toprule"," & ".join(headers)+row_end,r"\midrule",r"\endfirsthead",r"\toprule"," & ".join(headers)+row_end,r"\midrule",r"\endhead",r"\midrule",r"\multicolumn{"+str(len(headers))+r"}{r}{Continued on next page}"+row_end,r"\endfoot",r"\bottomrule",r"\endlastfoot"]
    for row in rows:
        cells=[]
        for key in keys:
            value=row.get(key)
            if isinstance(value,(bool,np.bool_)): cells.append("yes" if value else "no")
            elif value is None: cells.append("--")
            elif isinstance(value,(float,int,np.floating,np.integer)): cells.append(f"{float(value):.5g}")
            else: cells.append(DISPLAY_LABELS.get(str(value),str(value).replace("_",chr(92)+"_")))
        lines.append(" & ".join(cells)+row_end)
    lines.append(r"\end{longtable}")
    (OUT/name).write_text("\n".join(lines)+"\n",encoding="utf-8")

def supplementary_tables(hyd,schedule_data,tv):
    hyd["nominal"]["gain_matrix"]=(float(hyd["selected_alpha"])*NOMINAL_GAIN).tolist()
    save_json("hydraulic_robustness.json",hyd)
    corner_rows=[]
    for row in hyd["corner_screen"]:
        entry={"corner":row["corner_id"],"K_v_pct":100*(row["factors"][0]-1),"tau_pct":100*(row["factors"][1]-1),"K_x_pct":100*(row["factors"][2]-1),"bulk_pct":100*(row["factors"][3]-1),"V_t_pct":100*(row["factors"][4]-1),"A_p_pct":100*(row["factors"][5]-1),"rho":row["rho_nominal_gain"],"stable":row["stable_nominal_gain"],"fixed_utilization":row.get("fixed_max_utilization")}
        corner_rows.append(entry)
    longtable_file("hydraulic_corner_screen.tex",r"All 64 joint hydraulic parameter vertices at $\pm5\%$. Support quantities in the final column use the fixed 5\% reserve controller and a five-phase screen; unstable loops skip support LPs.","tab:step3a-hydraulic-corners",["ID",r"$K_v$ \%",r"$\tau_v$ \%",r"$K_x$ \%",r"$\beta_e$ \%",r"$V_t$ \%",r"$A_p$ \%",r"$\rho$","Stable","Fixed max util."],corner_rows,["corner","K_v_pct","tau_pct","K_x_pct","bulk_pct","V_t_pct","A_p_pct","rho","stable","fixed_utilization"])
    longtable_file("hydraulic_selected_corner_comparison.tex","Selected hydraulic design-bank comparison for both controllers; this finite subset is not a full-box certificate.","tab:step3a-selected-corners",["Controller","Corner",r"$\rho$",r"$U_F$",r"$U_R$","Max util.",r"Rear margin (\%)",r"$I_{max}$ mA"],hyd["selected_corner_comparison"],["controller","corner_id","rho","U_front","U_rear","max_utilization","rear_margin_percent","peak_current_mA"])
    gain_rows=[]
    for axle,gainrow in zip(("front","rear"),hyd["nominal"]["gain_matrix"]):
        gain_rows.append({"controller":"hydraulic robust","axle":axle,**{f"K{j}":value for j,value in enumerate(gainrow)}})
    fir=hyd["nominal"]["fir_coefficients"]
    fir_rows=[{"controller":"hydraulic robust","axle":axle,**{f"f{j}":value for j,value in enumerate(values)}} for axle,values in zip(("front","rear"),fir)]
    for node in schedule_data["node_designs"]:
        coeff=np.asarray(node["coefficients"],float).reshape(2,6)
        for axle,values in zip(("front","rear"),coeff):
            fir_rows.append({"controller":f"rear schedule {node['speed_kmh']:g} km/h","axle":axle,**{f"f{j}":value for j,value in enumerate(values)}})
    tex("hydraulic_gain_coefficients.tex",["Axle"]+[f"$K_{j}$" for j in range(10)],gain_rows,["axle"]+[f"K{j}" for j in range(10)])
    tex("hydraulic_fir_coefficients.tex",["Controller","Axle"]+[f"$f_{j}$" for j in range(6)],fir_rows,["controller","axle"]+[f"f{j}" for j in range(6)])
    error_rows=[]
    for row in tv:
        err=np.asarray(row["speed_error_kmh"],float)
        error_rows.append({"profile":row["profile"],"payload":row["payload_case"],"controller":row["controller"],"bias":row["bias_kmh"],"mean_error":float(np.mean(err)),"rms_error":float(np.sqrt(np.mean(err**2))),"max_abs_error":float(np.max(np.abs(err))),"peak_front":row["peak_front_LTR"],"peak_rear":row["peak_rear_LTR"],"peak_current":row["peak_current_mA"],"feasible":row["feasible"]})
    longtable_file("speed_scheduling_error_summary.tex","Time-varying speed and scheduling-measurement-error replay summary. The error sequence is archived in JSON for every 20-ms update.","tab:step3a-scheduling-error",["Profile","Payload","Controller","Bias","Mean error","RMS error","Max $|e_v|$","$R_F$","$R_R$","$I_{max}$ mA","Feasible"],error_rows,["profile","payload","controller","bias","mean_error","rms_error","max_abs_error","peak_front","peak_rear","peak_current","feasible"])
    save_csv("speed_scheduling_error_summary.csv",error_rows)
    schedule_data["node_gains"]={str(float(v)):np.asarray(gain).tolist() for v,gain in zip(SPEEDS,SCHED_GAINS)}
    schedule_gain_rows=[]
    for speed,gain in sorted(schedule_data["node_gains"].items(),key=lambda item:float(item[0])):
        for axle,gainrow in zip(("front","rear"),gain):
            schedule_gain_rows.append({"speed_kmh":float(speed),"axle":axle,**{f"K{j}":value for j,value in enumerate(gainrow)}})
    longtable_file("speed_schedule_gain_coefficients.tex","Feedback gains at the three rear-protected scheduling nodes.","tab:step3a-schedule-gains",["Speed km/h","Axle"]+[f"$K_{j}$" for j in range(10)],schedule_gain_rows,["speed_kmh","axle"]+[f"K{j}" for j in range(10)])
    save_csv("speed_schedule_gain_coefficients.csv",schedule_gain_rows)
    structured_rows=[]
    for row in schedule_data["structured_rows"]:
        structured_rows.append({"controller":row["controller"],"speed_kmh":row["speed_kmh"],"payload_percent":100*row["mass_fraction"],"rho":row["rho"],"U_front":row["U_front"],"U_rear":row["U_rear"],"rear_margin_percent":row["rear_margin_percent"],"rear_pass":row["rear_pass"]})
    longtable_file("rear_protected_speed_schedule_42.tex","Pointwise rear-protected, balanced and fixed-policy results for the 42-plant structured bank.","tab:step3a-schedule-42",["Controller","Speed",r"Payload \%",r"$\rho$",r"$U_F$",r"$U_R$",r"Rear margin \%","Pass"],structured_rows,["controller","speed_kmh","payload_percent","rho","U_front","U_rear","rear_margin_percent","rear_pass"])
    save_csv("rear_protected_speed_schedule_42_summary.csv",structured_rows)
    save_csv("hydraulic_gain_coefficients.csv",gain_rows)
    save_csv("hydraulic_fir_coefficients.csv",fir_rows)
    save_json("rear_protected_speed_schedule.json",schedule_data)

def main():
    start=time.time()
    delay_file=OUT/"delay_static_sweep.json"
    if delay_file.exists():
        delay=json.loads(delay_file.read_text())["summary"]
        print("Reusing completed constant-delay checkpoint",flush=True)
    else: delay=task_delay()
    jitter_file=OUT/"delay_jitter_trajectories.json"
    if jitter_file.exists():
        jitter=json.loads(jitter_file.read_text())["rows"]
        print("Reusing completed jitter checkpoint",flush=True)
    else: jitter=task_jitter()
    hyd_file=OUT/"hydraulic_robustness.json"
    if hyd_file.exists():
        hyd=json.loads(hyd_file.read_text())
        rfir=np.asarray(hyd["nominal"]["fir_coefficients"],float)
        for group_name in ("sobol_rows","selected_corner_comparison"):
            for row in hyd.get(group_name,[]): row.pop("raw",None)
        save_json("hydraulic_robustness.json",hyd)
        save_csv("hydraulic_corner_comparison.csv",hyd.get("selected_corner_comparison",[]))
        save_csv("hydraulic_sobol_128.csv",hyd.get("sobol_rows",[]))
        print("Reusing and compacting completed hydraulic checkpoint",flush=True)
    else: hyd,rfir=task_hydraulic()
    selected_summary=[]
    for controller in ("fixed_5pct_reserve","hydraulic_robust"):
        subset=[r for r in hyd.get("selected_corner_comparison",[]) if r["controller"]==controller]
        stable=[r for r in subset if r["stable"]]
        selected_summary.append({"controller":controller,"corner_count":len(subset),"stable_count":sum(r["stable"] for r in subset),"rho_max":max((r["rho"] for r in subset),default=None),"worst_U_front":max((r["U_front"] for r in stable),default=None),"worst_U_rear":max((r["U_rear"] for r in stable),default=None),"max_utilization":max((r["max_utilization"] for r in stable),default=None),"rear_pass_count":sum(r.get("rear_margin_percent") is not None and r["rear_margin_percent"]>0 for r in subset)})
    hyd["selected_bank_summary"]=selected_summary
    save_json("hydraulic_robustness.json",hyd)
    tex("hydraulic_nominal_tradeoff.tex",["Design","$U_F$","$U_R$","Rear margin (\\%)","Max util.","Current (mA)"],[{"name":r"Fixed 5\% reserve",**hyd["nominal"]["fixed_5pct"]},{"name":rf"Robust $\alpha = {hyd['selected_alpha']:.2f}$",**hyd["nominal"]["hydraulic_robust"]}],["name","U_front","U_rear","rear_margin_percent","max_utilization","peak_current_mA"])
    tex("hydraulic_selected_corner_summary.tex",["Controller","Stable","Max $\\rho$","Worst $U_F$","Worst $U_R$","Max util.","Rear pass"],selected_summary,["controller","stable_count","rho_max","worst_U_front","worst_U_rear","max_utilization","rear_pass_count"])
    tex("delay_static_sweep.tex",["Delay (ms)","Stable","Min $\\rho$","Max $\\rho$","Worst $U_F$","Worst $U_R$","Utilization","Current (mA)"],delay,["delay_ms","stable_count","rho_min","rho_max","worst_U_front","worst_U_rear","max_utilization","peak_current_mA"])
    tex("delay_jitter_trajectories.tex",["Plant","Range (ms)","Steering","$R_F$","$R_R$","$I_{max}$ mA","Max utilization","Feasible"],jitter,["plant","jitter_ms","steering_case","peak_front_LTR","peak_rear_LTR","peak_current_mA","max_utilization","feasible"])
    nodes,nodef=synth_schedule()
    schedule_file=OUT/"rear_protected_speed_schedule.json"
    if schedule_file.exists():
        schedule_data=json.loads(schedule_file.read_text())
        sched=schedule_data["structured_summary"]
        dense=schedule_data["dense_summary"]
        dense_rows=schedule_data["dense_rows"]
        print("Reusing completed structured/dense schedule checkpoint",flush=True)
    else:
        sched,dense,dense_rows=task_schedule(nodef)
        schedule_data=json.loads(schedule_file.read_text())
    time_file=OUT/"speed_time_varying_trajectories.json"
    if time_file.exists():
        tv=json.loads(time_file.read_text())["rows"]
        print("Reusing completed time-varying trajectory checkpoint",flush=True)
    else: tv=task_timevary(nodef)
    supplementary_tables(hyd,schedule_data,tv)
    tex("speed_time_varying_trajectories.tex",["Profile","Payload","Controller","Bias","$R_F$","$R_R$","Current mA","Utilization","Finite","Feasible"],tv,["profile","payload_case","controller","bias_kmh","peak_front_LTR","peak_rear_LTR","peak_current_mA","max_utilization","bounded","feasible"])
    figure(delay,hyd,schedule_data,jitter)
    summary_md(delay,jitter,hyd,sched,dense,tv,nodes,time.time()-start)
    print(f"Step 3-A complete in {time.time()-start:.1f} s",flush=True)
if __name__=="__main__":main()