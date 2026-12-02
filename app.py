
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# ---------- PAGE CONFIGURATION ----------
st.set_page_config(
    page_title="FlightIQ | Flight Analytics",
    page_icon="✈️",
    layout="wide"
)

# ---------- LIGHT THEME DESIGN ----------
st.markdown("""
<style>
.stApp {
    background-color: #F7F5F0;
    color: #292D32;
}

[data-testid="stHeader"] {
    background-color: #F7F5F0;
}

[data-testid="stSidebar"] {
    background-color: #EAE6DD;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #343A40;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E4DED2;
    padding: 22px;
    border-radius: 14px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

[data-testid="stMetricValue"] {
    color: #237C72;
    font-weight: 700;
}

h1, h2, h3 {
    color: #252A2E;
}

p, label {
    color: #555B60;
}

.stButton button,
.stFormSubmitButton button {
    background-color: #237C72;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 18px;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #195F57;
    color: white;
}

hr {
    border-color: #DED8CC;
}

[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ---------- LOAD DATA ----------
@st.cache_data
def load_data():
    return pd.read_csv("dashboard_data.csv")


@st.cache_resource
def load_model():
    return joblib.load("flight_delay_model.pkl")


df = load_data()
model = load_model()


# ---------- CHART THEME ----------
def apply_chart_theme(fig):
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            color="#292D32",
            family="Arial"
        ),
        title_font=dict(
            color="#252A2E",
            size=18
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#EEEAE2",
            zeroline=False
        ),
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig


# ---------- SIDEBAR ----------
st.sidebar.markdown("# ✈️ FlightIQ")
st.sidebar.caption("FLIGHT ANALYTICS & INTELLIGENCE")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Delay Analysis",
        "Airline Analysis",
        "Delay Prediction"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Machine Learning Powered Dashboard")
st.sidebar.caption("Flight Delay Prediction System")


# ---------- MAIN HEADER ----------
st.markdown(
    "<h1>✈️ Flight Delay Analytics</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "Explore flight performance, discover delay patterns "
    "and predict potential flight delays."
)

st.markdown("---")


# ==================================================
# OVERVIEW
# ==================================================
if page == "Overview":

    st.subheader("Dashboard Overview")

    total = len(df)
    delayed = int(df["DELAYED"].sum())
    percentage = delayed / total * 100
    avg_delay = df["DEPARTURE_DELAY"].mean()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Flights", f"{total:,}")
    c2.metric("Delayed Flights", f"{delayed:,}")
    c3.metric("Delay Rate", f"{percentage:.2f}%")
    c4.metric("Average Delay", f"{avg_delay:.2f} min")

    st.markdown("---")

    left, right = st.columns(2)

    status = df["DELAYED"].value_counts().reset_index()
    status.columns = ["Status", "Flights"]

    status["Status"] = status["Status"].map({
        0: "On-time",
        1: "Delayed"
    })

    with left:

        st.subheader("Flight Status Distribution")

        fig = px.pie(
            status,
            names="Status",
            values="Flights",
            hole=0.55,
            color="Status",
            color_discrete_map={
                "On-time": "#237C72",
                "Delayed": "#D97745"
            }
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        fig = apply_chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Monthly Flight Volume")

        monthly_volume = (
            df.groupby("MONTH")
            .size()
            .reset_index(name="Flights")
        )

        fig = px.bar(
            monthly_volume,
            x="MONTH",
            y="Flights",
            color_discrete_sequence=["#237C72"]
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Number of Flights"
        )

        fig = apply_chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)


# ==================================================
# DELAY ANALYSIS
# ==================================================
elif page == "Delay Analysis":

    st.subheader("Flight Delay Analysis")

    st.write(
        "Understand how flight delays vary across "
        "different times and distance groups."
    )

    monthly = (
        df.groupby("MONTH")["DELAYED"]
        .mean()
        .reset_index()
    )

    monthly["DELAYED"] *= 100

    hourly = (
        df.groupby("DEPARTURE_HOUR")["DELAYED"]
        .mean()
        .reset_index()
    )

    hourly["DELAYED"] *= 100

    distance = (
        df.groupby("DISTANCE_GROUP")["DELAYED"]
        .mean()
        .reset_index()
    )

    distance["DELAYED"] *= 100

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("#### Monthly Delay Percentage")

        fig = px.line(
            monthly,
            x="MONTH",
            y="DELAYED",
            markers=True
        )

        fig.update_traces(
            line_color="#237C72",
            marker_color="#237C72",
            line_width=3
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Delay Percentage (%)"
        )

        fig = apply_chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        st.markdown("#### Hourly Delay Percentage")

        fig = px.bar(
            hourly,
            x="DEPARTURE_HOUR",
            y="DELAYED",
            color_discrete_sequence=["#C18B55"]
        )

        fig.update_layout(
            xaxis_title="Departure Hour",
            yaxis_title="Delay Percentage (%)"
        )

        fig = apply_chart_theme(fig)

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Distance-wise Delay Percentage")

    fig = px.bar(
        distance,
        x="DISTANCE_GROUP",
        y="DELAYED",
        color_discrete_sequence=["#237C72"]
    )

    fig.update_layout(
        xaxis_title="Distance Group",
        yaxis_title="Delay Percentage (%)"
    )

    fig = apply_chart_theme(fig)

    st.plotly_chart(fig, use_container_width=True)


# ==================================================
# AIRLINE ANALYSIS
# ==================================================
elif page == "Airline Analysis":

    st.subheader("Airline Performance Analysis")

    st.write(
        "Compare airlines based on their flight delay percentages."
    )

    airline = (
        df.groupby("AIRLINE")["DELAYED"]
        .mean()
        .reset_index()
    )

    airline["DELAYED"] *= 100

    airline = airline.sort_values(
        "DELAYED",
        ascending=False
    )

    fig = px.bar(
        airline,
        x="AIRLINE",
        y="DELAYED",
        color_discrete_sequence=["#237C72"],
        labels={
            "DELAYED": "Delay Percentage (%)",
            "AIRLINE": "Airline"
        }
    )

    fig.update_layout(
        xaxis_title="Airline",
        yaxis_title="Delay Percentage (%)"
    )

    fig = apply_chart_theme(fig)

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Airline Delay Statistics")

    st.dataframe(
        airline,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# DELAY PREDICTION
# ==================================================
elif page == "Delay Prediction":

    st.subheader("✈️ Flight Delay Prediction")

    st.write(
        "Enter the flight details below to estimate "
        "the possibility of a departure delay."
    )

    st.markdown("---")

    airlines = sorted(
        df["AIRLINE"].dropna().unique()
    )

    airports = sorted(
        set(df["ORIGIN_AIRPORT"].dropna().unique()) |
        set(df["DESTINATION_AIRPORT"].dropna().unique())
    )

    with st.form("prediction_form"):

        st.markdown("#### Flight Information")

        c1, c2 = st.columns(2)

        with c1:

            month = st.selectbox(
                "Month",
                list(range(1, 13))
            )

            day = st.number_input(
                "Day",
                min_value=1,
                max_value=31,
                value=15
            )

            day_of_week = st.selectbox(
                "Day of Week (1 = Monday, 7 = Sunday)",
                list(range(1, 8))
            )

            airline_name = st.selectbox(
                "Airline",
                airlines
            )

            origin = st.selectbox(
                "Origin Airport",
                airports
            )

        with c2:

            destination = st.selectbox(
                "Destination Airport",
                airports
            )

            departure_hour = st.slider(
                "Departure Hour",
                0,
                23,
                12
            )

            scheduled_time = st.number_input(
                "Scheduled Flight Time (minutes)",
                min_value=1,
                value=120
            )

            distance = st.number_input(
                "Distance (miles)",
                min_value=1,
                value=500
            )

        submit = st.form_submit_button(
            "🔍 Predict Flight Delay",
            use_container_width=True
        )

    if submit:

        if origin == destination:

            st.warning(
                "Please select different origin and destination airports."
            )

        else:

            input_data = pd.DataFrame([{
                "MONTH": month,
                "DAY": day,
                "DAY_OF_WEEK": day_of_week,
                "AIRLINE": airline_name,
                "ORIGIN_AIRPORT": origin,
                "DESTINATION_AIRPORT": destination,
                "DEPARTURE_HOUR": departure_hour,
                "SCHEDULED_TIME": scheduled_time,
                "DISTANCE": distance
            }])

            try:

                prediction = model.predict(input_data)[0]

                st.markdown("---")
                st.subheader("Prediction Result")

                if prediction == 1:

                    st.error(
                        "⚠️ The model predicts that this flight may be DELAYED."
                    )

                else:

                    st.success(
                        "✅ The model predicts that this flight may be ON TIME."
                    )

                st.caption(
                    "This prediction is an estimate based on patterns "
                    "learned from historical flight data."
                )

            except Exception as e:

                st.error(
                    f"Prediction error: {e}"
                )
