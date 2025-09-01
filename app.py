import dash
from dash import dcc, html, Input, Output
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("Life Expectancy Data.csv")

# Handle missing values
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
for col in df.columns:
    if df[col].isnull().sum() > 0:
        df[col] = imputer.fit_transform(df[[col]])

# Label encoding
le = LabelEncoder()
df["Status"] = le.fit_transform(df["Status"])  # Developed/Developing

# App initialization
app = dash.Dash(__name__)
server = app.server

# Get list of countries
countries = sorted(df["Country"].unique())

# Layout
app.layout = html.Div([
    html.H1("🌍 Life Expectancy Dashboard", style={"textAlign": "center"}),

    html.Div([
        html.Label("Select a Country:"),
        dcc.Dropdown(
            id="country-dropdown",
            options=[{"label": c, "value": c} for c in countries],
            value="India"
        ),
    ], style={"width": "50%", "margin": "auto"}),

    html.Div(id="recommendation", style={"padding": "20px", "fontSize": "20px", "textAlign": "center"}),

    dcc.Graph(id="life-exp-trend"),
    dcc.Graph(id="factors-correlation"),
    dcc.Graph(id="alcohol-life"),
    dcc.Graph(id="schooling-life"),
    dcc.Graph(id="gdp-life"),
])

# Callbacks
@app.callback(
    [Output("life-exp-trend", "figure"),
     Output("factors-correlation", "figure"),
     Output("alcohol-life", "figure"),
     Output("schooling-life", "figure"),
     Output("gdp-life", "figure"),
     Output("recommendation", "children")],
    [Input("country-dropdown", "value")]
)
def update_dashboard(selected_country):
    df_country = df[df["Country"] == selected_country]

    # Line Chart: Life Expectancy over Years
    fig1 = px.line(df_country, x="Year", y="Life expectancy ",
                   title=f"Life Expectancy Trend in {selected_country}",
                   template='plotly_dark')

    # Correlation
    numeric_df = df_country.select_dtypes(include=np.number).drop(columns=["Year"])
    correlation = numeric_df.corr()["Life expectancy "].sort_values(ascending=False)
    correlation = correlation.drop("Life expectancy ")
    top_corr = correlation.head(5)

    fig2 = px.bar(x=top_corr.index, y=top_corr.values,
                  labels={"x": "Factors", "y": "Correlation with Life Expectancy"},
                  title=f"Top Positive Correlated Factors for {selected_country}",
                  template="plotly_dark")

    # Alcohol vs Life Expectancy
    fig3 = px.scatter(df_country, x="Alcohol", y="Life expectancy ", trendline="ols",
                      title=f"Alcohol Consumption vs Life Expectancy in {selected_country}",
                      template="plotly_dark")

    # Schooling vs Life Expectancy
    fig4 = px.scatter(df_country, x="Schooling", y="Life expectancy ", trendline="ols",
                      title=f"Schooling vs Life Expectancy in {selected_country}",
                      template="plotly_dark")

    # GDP vs Life Expectancy
    fig5 = px.scatter(df_country, x="GDP", y="Life expectancy ", trendline="ols",
                      title=f"GDP vs Life Expectancy in {selected_country}",
                      template="plotly_dark")

    # Recommendation based on top correlated factor
    top_factor = top_corr.index[0].strip()
    rec = f"📌 Recommendation: To improve life expectancy in {selected_country}, focus on enhancing *{top_factor}*."

    return fig1, fig2, fig3, fig4, fig5, rec

# Correct main entry point
if __name__ == '__main__':
    app.run(debug=True)
