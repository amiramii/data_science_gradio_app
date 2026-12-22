"""Upload saved experiments to W&B (no retraining).  Usage: python src/wandb_tracking.py"""
import os, pandas as pd, wandb
from common import *
env=ROOT/'.env'
if env.exists():
    for line in env.read_text().splitlines():
        if line.startswith('WANDB_API_KEY=') and line.split('=',1)[1].strip():
            os.environ['WANDB_API_KEY']=line.split('=',1)[1].strip()
if not os.getenv('WANDB_API_KEY'): raise SystemExit('Add your key to Member1/.env first.')
PROJECT='paris2024-member1-athletes'
def start(name,group,config):
    return wandb.init(project=PROJECT,name=name,group=group,config={'seed':42,'data':'paris2024-v1',**config})
for tag in ['athlete','team']:
    for i,row in enumerate(pd.read_csv(METRICS/f'{tag}_clustering.csv').to_dict('records')):
        r=start(f"{tag}-{row['algorithm']}-{i}",f'{tag}-clustering',{'model':row['algorithm'],'params':row['params']}); r.summary.update(row); r.finish()
r=start('final-artifacts','artifacts',{})
import plotly.express as px
for tag in ['athlete','team']:
    d=pd.read_csv(METRICS/f'{tag}_clusters.csv'); r.log({f'{tag}_pca':px.scatter(d,x='pc1',y='pc2',color=d.cluster.astype(str))})
for name,kind,folder in [('cleaned-data','dataset',CLEAN),('reports','evaluation',METRICS)]:
    art=wandb.Artifact(name,type=kind); art.add_dir(str(folder)); r.log_artifact(art)
r.finish()
