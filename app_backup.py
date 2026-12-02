import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Flight Delay Analysis",
    page_icon="✈️",
    layout="wide"
)

# Load dataset and model
@st.cache_data
def load_data():
    return pd.read_csv("dashboard_data.csv")

@st.cache_resource
def load_model():
    return joblib.load("flight_delay_model.pkl")

df = load_data()
model = load_model()

# Sidebar
st.sidebar.title("✈️ Flight Delay Dashboard")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Delay Analysis", "Airline Analysis", "Delay Prediction"]
)

st.title("✈️ Flight Delay Analysis & Prediction")
st.caption("Explore flight delays, discover patterns and predict possible delays.")

# OVERVIEW
if page == "Overview":
    st.header("Dashboard Overview")

    total_flights = len(df)
    delayed_flights = int(df["DELAYED"].sum())
    delay_percentage = (delayed_flights / total_flights) * 100
    avg_delay = df["DEPARTURE_DELAY"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Flights", f"{total_flights:,}")
    col2.metric("Delayed Flights", f"{delayed_flights:,}")
    col3.metric("Delay Percentage", f"{delay_percentage:.2f}%")
    col4.metric("Average Delay", f"{avg_delay:.2f} min")

    st.subheader("Delayed vs On-time Flights")

    status = df["DELAYED"].value_counts().reset_index()
    status.columns = ["Status", "Flights"]
    status["Status"] = status["Status"].map({
        0: "On-time",
        1: "Delayed"
    })

    fig = px.pie(
        status,
        names="Status",
        values="Flights",
        title="Flight Status Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

# DELAY ANALYSIS
elif page == "Delay Analysis":
    st.header("Flight Delay Analysis")

    monthly = df.groupby("MONTH")["DELAYED"].mean().reset_index()
    monthly["DELAYED"] *= 100

    fig1 = px.line(
        monthly,
        x="MONTH",
        y="DELAYED",
        markers=True,
        title="Monthly Flight Delay Percentage"
    )
    st.plotly_chart(fig1, use_container_width=True)

    hourly = df.groupby("DEPARTURE_HOUR")["DELAYED"].mean().reset_index()
    hourly["DELAYED"] *= 100

    fig2 = px.bar(
        hourly,
        x="DEPARTURE_HOUR",
        y="DELAYED",
        title="Delay Percentage by Departure Hour"
    )
    st.plotly_chart(fig2, use_container_width=True)

    distance = df.groupby("DISTANCE_GROUP")["DELAYED"].mean().reset_index()
    distance["DELAYED"] *= 100

    fig3 = px.bar(
        distance,
        x="DISTANCE_GROUP",
        y="DELAYED",
        title="Delay Percentage by Distance Group"
    )
    st.plotly_chart(fig3, use_container_width=True)

# AIRLINE ANALYSIS
elif page == "Airline Analysis":
    st.header("Airline Performance Analysis")

    airline = df.groupby("AIRLINE")["DELAYED"].mean().reset_index()
    airline["DELAYED"] *= 100
    airline = airline.sort_values("DELAYED", ascending=False)

    fig = px.bar(
        airline,
        x="AIRLINE",
        y="DELAYED",
        color="DELAYED",
        title="Airline-wise Delay Percentage",
        labels={"DELAYED": "Delay Percentage (%)"}
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Airline Delay Statistics")
    st.dataframe(airline, use_container_width=True)

# DELAY PREDICTION
elif page == "Delay Prediction":
    st.header("Predict Flight Delay")

    st.write("Enter the flight details below to predict whether the flight may be delayed.")

    airlines = sorted(df["AIRLINE"].dropna().unique())
    airports = sorted(
        set(df["ORIGIN_AIRPORT"].dropna().unique()) |
        set(df["DESTINATION_AIRPORT"].dropna().unique())
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            month = st.selectbox("Month", list(range(1, 13)))
            day = st.number_input("Day", min_value=1, max_value=31, value=15)
            day_of_week = st.selectbox("Day of Week (1=Monday, 7=Sunday)", list(range(1, 8)))
            airline_name = st.selectbox("Airline", airlines)
            origin = st.selectbox("Origin Airport", airports)

        with col2:
            destination = st.selectbox("Destination Airport", airports)
            departure_hour = st.slider("Departure Hour", 0, 23, 12)
            scheduled_time = st.number_input("Scheduled Flight Time (minutes)", min_value=1, value=120)
            distance = st.number_input("Distance (miles)", min_value=1, value=500)

        submit = st.form_submit_button("Predict Delay")

    if submit:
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

            if prediction == 1:
                st.error("⚠️ The model predicts that this flight may be DELAYED.")
            else:
                st.success("✅ The model predicts that this flight may be ON TIME.")

        except Exception as e:
            st.error(f"Prediction error: {e}")