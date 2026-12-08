import argparse
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import streamlit as st


def prepare_csv(input_dir: Path, output_path: Path):
    for path in input_dir.iterdir():
        with open(path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            df = pd.DataFrame([data])
    
            df.to_csv(output_path, mode="a", header=not output_path.exists(), index=False)

def prepare_data(csv_path: Path):
    data = pd.read_csv(csv_path)
    data = (
        data.groupby(
            ["nodes", "cpus_per_node", "total_cpus"],
            as_index=False,
        ).agg(
            elapsed_seconds=("elapsed_seconds", "mean"),
            records_processed=("records_processed", "mean"),
        ).sort_values("total_cpus")
    )

    baseline = data.iloc[0]["elapsed_seconds"]

    data["speedup"] = baseline / data["elapsed_seconds"]
    data["efficiency"] = data["speedup"] / data["total_cpus"]

    return data

def plot_time(data):
    st.subheader(r"Время исполнения $T_p$ в секундах")
    
    fig = px.line(
        data_frame=data,
        x="total_cpus",
        y="elapsed_seconds",
        markers=True,
        hover_data=["nodes", "cpus_per_node"],
        labels={
            "total_cpus": "Количество cpu-ядер (p)",
            "elapsed_seconds": "Время исполнения",
        },
    )

    st.plotly_chart(fig, use_container_width=True)

def plot_speedup(data):
    st.subheader(r"Ускорение $S_p=\frac{T_1}{T_p}$")
    
    fig = px.line(
        data_frame=data,
        x="total_cpus",
        y="speedup",
        markers=True,
        labels={
            "total_cpus": "Количество cpu-ядер (p)",
            "speedup": "Ускорение",
        },
    )


    fig.add_trace(
        go.Scatter(
            x=data["total_cpus"],
            y=data["total_cpus"],
            mode="lines",
            name="Идеальная зависимость",
            line=dict(dash="dash"),
        )
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_efficiency(data):
    st.subheader(r"Эффективность $E_p = \frac{S_p}{p}$")
    
    fig = px.line(
        data_frame=data,
        x="total_cpus",
        y="efficiency",
        markers=True,
        labels={
            "total_cpus": "Количество cpu-ядер (p)",
            "efficiency": "Эффективность",
        },
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(fig, use_container_width=True)

def plot_amdal_low(data):
    st.subheader(r"Закон Амдала: $S_p=\frac{1}{\alpha + \frac{1-\alpha}{p}}$")
       
    serial_fraction = st.slider(
        r"$\alpha$",
        min_value=0.0,
        max_value=0.9,
        value=0.1,
        step=0.01,
    )
    
    def amdahl(p, s):
        return 1 / (s + (1 - s) / p)
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=data["total_cpus"],
            y=data["speedup"],
            mode="markers+lines",
            name="Ускорение",
        )
    )
    
    p_values = sorted(set(data["total_cpus"].tolist()))
    
    fig.add_trace(
        go.Scatter(
            x=p_values,
            y=amdahl(pd.Series(p_values), serial_fraction),
            mode="lines",
            name="Закон Амдала",
        )
    )
    
    fig.add_trace(
        go.Scatter(
            x=p_values,
            y=p_values,
            mode="lines",
            name="Идеальная зависимость",
            line=dict(dash="dash"),
        )
    )
    
    fig.update_layout(
        xaxis_title="p",
        yaxis_title="Ускорение",
    )
    
    st.plotly_chart(fig, use_container_width=True)

def show_results(data):
    st.subheader("Benchmark results")
    
    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True,
    )



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input-dir", default="output/metrics")
    parser.add_argument("--output-dir",  default="streamlit/metrics")
    parser.add_argument("--csv_path", type=str, default=None)

    
    args = parser.parse_args()

    if not args.csv_path:
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)

        if not input_dir.exists() or not input_dir.iterdir():
            raise Exception(f"Input directory {input_dir} is empty or doesn't exist")

        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / Path("results.csv")

        csv_path.unlink(missing_ok=True)

        prepare_csv(input_dir, csv_path)
    else:
        csv_path = Path(args.csv_path)
        if not csv_path.exists():
            raise Exception(f"CSV file {csv_path} doesn't exist")

    data = prepare_data(csv_path)


    st.set_page_config(page_title="Ray inference Dashboard")

    st.title("Ray inference Dashboard")


    
    plot_time(data)

    plot_speedup(data)

    plot_efficiency(data)

    plot_amdal_low(data)

    show_results(data)

    

if __name__ == "__main__":
    main()
