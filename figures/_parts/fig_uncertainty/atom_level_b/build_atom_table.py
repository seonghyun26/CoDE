import sys,numpy as np,pandas as pd,gemmi
from pathlib import Path
R=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(R/'figures/_parts/fig_uncertainty'));import uncertainty_descriptors as ud
S=R/'dataset/data/pdbbind/structures/pbpp-2020'
pids=pd.read_csv(R/'figures/fig-uncertainty/representation/oof-predictions.csv').pid
rows=[]
for pid in pids:
    st=gemmi.read_structure(f'{S}/{pid}/{pid}_pocket.pdb');st.remove_hydrogens()
    lig=ud.ligand_coords(f'{S}/{pid}/{pid}_ligand.sdf');cen=lig.mean(0)
    for ch in st[0]:
        for r in ch:
            for a in r:
                p=np.array([a.pos.x,a.pos.y,a.pos.z]);d=np.sqrt(((lig-p)**2).sum(1))
                rows.append((pid,ch.name,r.seqid.num,r.seqid.icode,r.name,r.het_flag,a.name,a.altloc,a.element.name,a.b_iso,*p,d.min(),(1/np.maximum(d,2)**2).sum(),*(p-cen)))
df=pd.DataFrame(rows,columns='pid chain resnum icode resname het atom altloc element b x y z dmin w_invd2 rx ry rz'.split())
df.to_pickle('atoms2.pkl');print(df.shape,df.altloc.value_counts().head(3).to_dict(),df.element.value_counts().head(8).to_dict(),df.het.value_counts().to_dict())
inbox=(df[['rx','ry','rz']].abs()<8).all(1);print('in 16A box frac',inbox.mean().round(3))
