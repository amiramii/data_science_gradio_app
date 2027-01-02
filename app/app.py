"""Member 1 dashboard. Reads saved files only."""
import sys, base64
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
import gradio as gr, plotly.express as px
import medals_tab
import global_tab
import schedule_tab
import results_tab
import predict_tab
import country_model_tab
import medal_model_tab

read=lambda p:pd.read_csv(p,low_memory=False)
A=read(CLEAN/'athletes_cleaned.csv'); T=read(CLEAN/'teams_cleaned.csv')
DATA={'Athletes':A,'Teams':T,'Coaches':read(CLEAN/'coaches_cleaned.csv'),'Technical officials':read(CLEAN/'technical_officials_cleaned.csv')}
C={t:read(METRICS/f'{t}_clusters.csv').astype({'cluster':str}) for t in ['athlete','team']}
NAVY='#10264a'; BLUE=['#0b63b6','#5bb3e8','#10264a','#2a8c82','#7d8fe0']

def style(f):
    return f.update_layout(template='plotly_white',colorway=BLUE,font_color=NAVY,paper_bgcolor='white',margin=dict(l=40,r=20,t=50,b=40))
def bar(s,title):
    return style(px.bar(x=s.index,y=s.values,title=title,labels={'x':'','y':'Count'},color_discrete_sequence=BLUE))

def browse(name,query):
    d=DATA[name]
    if query:
        hit=d.astype(str).apply(lambda s:s.str.contains(query,case=False,regex=False)).any(axis=1); d=d[hit]
    return f'{len(d):,} records (first 300 shown)',d.head(300)

ABOUT={'KMeans':'Splits rows into k groups, each around an average point. Simple and fast; works best on compact groups of similar size.',
 'Agglomerative':'Starts with every row on its own and merges the closest groups step by step. The linkage setting defines "closest".',
 'DBSCAN':'Builds groups from dense areas. It does not need k, and marks isolated rows as noise (cluster -1).'}

def explain(tag):
    r=read(METRICS/f'{tag}_clustering.csv'); ok=r[r.smallest>=.03]
    best=(ok if len(ok) else r).silhouette.idxmax()
    text=''
    for name,about in ABOUT.items():
        rows=r[r.algorithm==name]
        if rows.empty:
            text+=f'### {name}\n{about}\n\nNo setting met the rules (2 to 8 groups, under 10% noise).\n\n'; continue
        b=r.loc[best] if r.algorithm[best]==name else rows.loc[rows.silhouette.idxmax()]
        chosen=' (chosen)' if r.algorithm[best]==name else ''
        text+=f'### {name}{chosen}\n{about}\n\nSetting shown: {b.params}. {int(b.clusters)} groups, silhouette {b.silhouette:.2f}, Davies-Bouldin {b.davies_bouldin:.2f}.\n\n'
    return text+'Silhouette: higher is better. Davies-Bouldin: lower is better. The chosen model has the best silhouette among settings whose smallest group holds at least 3% of rows (if any do).'

def clusters(tag,group,country):
    d=C[tag]
    if group!='All': d=d[d.cluster==group]
    if country!='All': d=d[d.country==country]
    cols=[c for c in ['age','height','is_female','team_size','female_share','mean_age','coach_count'] if c in d]
    summary=d.groupby('cluster')[cols].mean().round(2).assign(size=d.cluster.value_counts()).reset_index()
    summary=summary.rename(columns={'is_female':'share of women','female_share':'share of women'}).rename(columns=lambda c:c.replace('_',' '))
    fig=style(px.scatter(d,x='pc1',y='pc2',color='cluster',title='Groups in two dimensions (PCA)',color_discrete_sequence=BLUE,hover_name='name' if tag=='athlete' else 'team'))
    return fig,bar(d.cluster.value_counts().sort_index(),'Group sizes'),summary,d.drop(columns=['pc1','pc2']).head(300)

HERE=Path(__file__).parent
hero=base64.b64encode((HERE/'assets/hero.jpg').read_bytes()).decode()
CSS=(HERE/'styles.css').read_text()
# Always open in light mode, even if the computer uses dark mode.
HEAD='<script>const u=new URL(location);if(u.searchParams.get("__theme")!=="light"){u.searchParams.set("__theme","light");location.replace(u)}</script>'

with gr.Blocks(title='Paris 2024: athletes and teams') as demo:
    gr.HTML(f'<div id="hero"><div><h1>Paris 2024<br>athletes and teams</h1><p>Who competed, how teams are built, and which profiles they form.</p></div><img src="data:image/jpeg;base64,{hero}" alt="Paris 2024 flag and Eiffel Tower"></div>')
    with gr.Tab('Overview and information'):
        stats={'Athletes':len(A),'Men':(A.gender=='Male').sum(),'Women':(A.gender=='Female').sum(),'Countries':A.country_code.nunique(),'Disciplines':A.main_discipline.nunique(),'Teams':len(T)}
        gr.HTML('<div class="stats">'+''.join(f'<div><b>{v:,}</b>{k}</div>' for k,v in stats.items())+'</div>')
        with gr.Row():
            gr.Plot(bar(A.country.value_counts().head(10),'Top countries'),show_label=False)
            gr.Plot(bar(A.main_discipline.value_counts().head(10),'Largest disciplines'),show_label=False)
        gr.Markdown('## All information')
        which=gr.Radio(list(DATA),value='Athletes',label='Dataset'); query=gr.Textbox(label='Search any column, then press Enter')
        count=gr.Markdown(); full=gr.Dataframe(wrap=False,max_height=450)
        io=([which,query],[count,full]); which.change(browse,*io); query.submit(browse,*io); demo.load(browse,*io)
    for tag,title in [('athlete','Athlete clusters'),('team','Team composition')]:
        with gr.Tab(title):
            d=C[tag]
            if tag=='team':
                with gr.Row():
                    gr.Plot(style(px.histogram(T,x='team_size',title='Team size',color_discrete_sequence=BLUE)),show_label=False)
                    gr.Plot(bar(T.team_gender.value_counts(),'Team gender'),show_label=False)
            with gr.Row():
                grp=gr.Dropdown(['All']+sorted(d.cluster.unique()),value='All',label='Group'); ctry=gr.Dropdown(['All']+sorted(d.country.dropna().unique()),value='All',label='Country')
            with gr.Row(): a1=gr.Plot(show_label=False); a2=gr.Plot(show_label=False)
            gr.Markdown('## Average profile of each group'); summary=gr.Dataframe(); rows=gr.Dataframe(label='Members',max_height=350)
            io=([gr.State(tag),grp,ctry],[a1,a2,summary,rows]); grp.change(clusters,*io); ctry.change(clusters,*io); demo.load(clusters,*io)
    with gr.Tab('Competition Arena & Schedule'):
        schedule_tab.build()
    with gr.Tab('Results Explorer'):
        results_tab.build()
    with gr.Tab('Global analysis'):
        global_tab.build()
    with gr.Tab('Medal prediction'):
        predict_tab.build()
    with gr.Tab('Medals'):
        medals_tab.build()
    with gr.Tab('Country Medal Predictor'):
        country_model_tab.build()
    with gr.Tab('Medal Likelihood'):
        medal_model_tab.build()
    with gr.Tab('Models explained'):
        gr.Markdown('Clustering finds groups without known answers, so there is no accuracy score.')
        for tag,title in [('athlete','Athlete models (age, height, gender)'),('team','Team models (size, share of women, mean age, coaches)')]:
            gr.Markdown(f'## {title}\n\n'+explain(tag))
            gr.Dataframe(read(METRICS/f'{tag}_clustering.csv').round(3),label='All settings tried',max_height=350)
        gr.Markdown(
            '## Supervised models (new datasets)\n\n'
            '### Country medal-count regressor (Model A)\n'
            'Predicts total medals for each of the 206 participating NOCs from pre-competition delegation features '
            '(athletes, teams, coaches and entered events). Extra Trees on log1p target; repeated 5-fold CV R² about 0.73, '
            'out-of-fold R² about 0.79. No medal-derived features are used. See `notebooks/18_country_medal_model.ipynb` '
            'and the **Country Medal Predictor** tab.\n\n'
            '### Participant-event medal likelihood (Model B)\n'
            'Binary model for 8,520 Person and Team entries (medal vs no medal) using pre-competition participation context '
            'and planned schedule features only; event-grouped 5-fold CV (ROC-AUC about 0.75, PR-AUC about 0.32 against a '
            '12.25% positive rate). Schedule features add only a small gain over the baseline. Post-event progression, rounds '
            'and rest-day tables are excluded. See `notebooks/19_schedule_medal_model.ipynb` and the **Medal Likelihood** tab.'
        )
LAUNCH=dict(css=CSS,head=HEAD,theme=gr.themes.Soft(primary_hue='blue',neutral_hue='slate'))
if __name__=='__main__':
    demo.launch(**LAUNCH)
