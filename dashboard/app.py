import streamlit as st
import pandas as pd
import json

st.set_page_config(page_title="CairoGo Dashboard", layout="wide")

with open("summary.json") as f:
    data = json.load(f)

st.title("CairoGo - Trip Failure Dashboard")
st.caption("Team ML Assignment | Holdout Analysis")

h = data["holdout"]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Requests", f'{h["n_requests"]:,}')
c2.metric("Selected Actions", h["n_actions"])
c3.metric("Policy Cost", f'{h["total_cost"]:,.0f} EGP')
c4.metric("Budget", f'{h["budget"]:,.0f} EGP')

st.divider()

st.subheader("Estimated Benefit")
st.warning("SIMULATED — estimated under published policy assumptions, not observed profit.")
st.metric("Estimated Benefit", f'{h["est_benefit_total"]:,.2f} EGP')

st.subheader("Model Comparison")

models = data["models"]
names = []
auc = []
recall = []

for name, values in models.items():
    if "auc" in values:
        names.append(name.upper())
        auc.append(values["auc"])
        recall.append(values["recall_at_15"])

modeldf = pd.DataFrame({
    "Model": names,
    "AUC": auc,
    "Recall @ 15%": recall
})

st.dataframe(modeldf, use_container_width=True, hide_index=True)

st.bar_chart(modeldf.set_index("Model")[["AUC", "Recall @ 15%"]])

st.divider()

st.subheader("Prioritized Requests")
st.caption("Top 20 requests ordered by predicted failure risk.")

req = pd.DataFrame(data["topRequests"])

st.dataframe(
    req,
    use_container_width=True,
    hide_index=True
)

st.subheader("Actions Distribution")

actions = pd.DataFrame(
    list(h["actions_by_type"].items()),
    columns=["Action", "Requests"]
)

st.bar_chart(actions.set_index("Action"))

st.divider()

st.subheader("Customer Groups")

for group in data["groups"]:
    with st.expander(f'Cluster {group["cluster"]} — {group["customers"]:,} customers'):
        st.write(group["profile"])
        st.write("Requests:", group["requests"])
        st.write("Average estimated loss:", group["meanLoss"])
        st.write("Action share:", f'{group["actionShare"]:.1%}')

        if group["cluster"] == 0:
            st.info("Recommendation: Keep frequent riders engaged and reduce repeated booking failures.")
        elif group["cluster"] == 1:
            st.warning("Recommendation: Prioritize customer contact and investigate common failure reasons.")
        elif group["cluster"] == 2:
            st.info("Recommendation: Monitor long-distance trips and maintain card and wallet payment experience.")
        else:
            st.success("Recommendation: Use normal monitoring and avoid unnecessary incentives for this low-risk group.")

st.caption("CairoGo ML Dashboard | Estimated values are based on the project policy.")
