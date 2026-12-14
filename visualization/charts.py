import plotly.express as px


def metric_bar_chart(results, metric="Accuracy"):
    return px.bar(results, x="Model", y=metric, title=f"Model comparison: {metric}")
