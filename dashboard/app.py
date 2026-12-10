import json, os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CairoGo Dashboard", layout="wide")

here=os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(here,"summary.json")))

st.title("CairoGo - Trip Failure Dashboard")
st.caption("Holdout Analysis")

h = data["holdout"]

c1,c2,c3,c4 = st.columns(4)
c1.metric("Requests", f'{h["n_requests"]:,}')
c2.metric("Selected Actions",h["n_actions"])
c3.metric("Policy Cost", f'{h["total_cost"]:,.0f} EGP')
c4.metric("Budget", f'{h["budget"]:,.0f} EGP')


st.subheader("Estimated Benefit")
st.warning("SIMULATED - estimated under published policy assumptions, not observed profit.")
st.metric("Estimated Benefit", f'{h["est_benefit_total"]:,.2f} EGP')

st.subheader("Model Comparison")
names=[]
auc = []
recall=[]
for name, vals in data["models"].items():
    if "auc" in vals:
        names.append(name.upper())
        auc.append(vals["auc"])
        recall.append(vals["recall_at_15"])

mdf = pd.DataFrame({"Model":names, "AUC": auc, "Recall @ 15%":recall})
st.dataframe(mdf, hide_index=True)
st.bar_chart(mdf.set_index("Model")[["AUC","Recall @ 15%"]])


st.subheader("Prioritized Requests")
st.caption("Top 20 requests ordered by predicted failure risk.")
req_df=pd.DataFrame(data["topRequests"])
st.dataframe(req_df,hide_index=True)

st.subheader("Actions Distribution")
act_df = pd.DataFrame(list(h["actions_by_type"].items()), columns=["Action","Requests"])
st.bar_chart(act_df.set_index("Action"))

st.subheader("Customer Groups")
for g in data["groups"]:
    with st.expander(f'Cluster {g["cluster"]} - {g["customers"]:,} customers'):
        st.write(g["profile"])
        st.write("Requests:",g["requests"])
        st.write("Average estimated loss:", g["meanLoss"])
        st.write("Action share:", f'{g["actionShare"]:.1%}')

        if g["cluster"]==0:
            st.write("Recommendation: Keep frequent riders engaged and reduce repeated booking failures.")
        elif g["cluster"]==1:
            st.write("Recommendation: Prioritize customer contact and investigate common failure reasons.")
        elif g["cluster"]==2:
            st.write("Recommendation: Monitor long-distance trips and maintain card and wallet payment experience.")
        else:
            st.write("Recommendation: Use normal monitoring and avoid unnecessary incentives for this low-risk group.")
