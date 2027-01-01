from pathlib import Path
import gradio as gr
import pandas as pd
import plotly.express as px

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
medallists = pd.read_csv(DATA / "medallists_clean.csv")
# Count each team medal once
won = medallists.drop_duplicates(["country_code", "discipline", "event", "medal_type"]).copy()

CONTINENTS = {
    "Europe": "FRA GBR ITA NED GER HUN ESP SWE NOR IRL ROU SRB CZE DEN BEL UKR CRO BUL SUI AUT GEO POL GRE LTU POR SLO ARM AZE ISR KOS MDA ALB SVK CYP TUR SMR",
    "Asia": "CHN JPN KOR UZB IRI TPE BRN THA HKG PHI INA KAZ KGZ TJK PRK IND JOR MAS MGL QAT SGP",
    "Africa": "KEN ALG RSA ETH EGY TUN BOT CIV MAR UGA CPV ZAM",
    "Americas": "USA CAN BRA CUB JAM ECU ARG GUA DOM LCA DMA CHI PER MEX COL PUR GRN PAN",
    "Oceania": "AUS NZL FIJ",
}
CONTINENT = {c: name for name, codes in CONTINENTS.items() for c in codes.split()}
# Olympic codes that differ from the ISO codes used by maps
ISO = dict(pair.split(":") for pair in (
    "GER:DEU NED:NLD SUI:CHE DEN:DNK CRO:HRV BUL:BGR GRE:GRC POR:PRT SLO:SVN KOS:XKX IRI:IRN "
    "TPE:TWN BRN:BHR PHI:PHL INA:IDN MGL:MNG MAS:MYS ALG:DZA RSA:ZAF BOT:BWA ZAM:ZMB "
    "GUA:GTM CHI:CHL PUR:PRI GRN:GRD FIJ:FJI").split())
won["continent"] = won["country_code"].map(CONTINENT).fillna("Other")
COUNTRIES = sorted(won["country_code"].unique())


def world_map():
    totals = won.groupby("country_code").size().reset_index(name="medals")
    totals["iso"] = totals["country_code"].replace(ISO)
    return px.choropleth(totals, locations="iso", color="medals", hover_name="country_code",
                         title="Medals by country")


def hierarchy():
    data = won.groupby(["continent", "country_code", "discipline"]).size().reset_index(name="medals")
    return px.sunburst(data, path=["continent", "country_code", "discipline"], values="medals",
                       title="Continent > Country > Sport (click to zoom)", height=600)


def compare(countries):
    data = won[won["country_code"].isin(countries)]
    data = data.groupby(["country_code", "medal_type"]).size().reset_index(name="medals")
    return px.bar(data, x="country_code", y="medals", color="medal_type", barmode="group",
                  color_discrete_map={"Gold Medal": "#d4af37", "Silver Medal": "#a8a9ad",
                                      "Bronze Medal": "#cd7f32"})


def build():
    gr.Plot(world_map())
    gr.Plot(hierarchy())
    default = [c for c in ["USA", "CHN", "FRA"] if c in COUNTRIES]
    picker = gr.Dropdown(COUNTRIES, value=default, multiselect=True, label="Compare countries")
    chart = gr.Plot(compare(default))
    picker.change(compare, picker, chart)


if __name__ == "__main__":
    with gr.Blocks() as demo:
        build()
    demo.launch()
