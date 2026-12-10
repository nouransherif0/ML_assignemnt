import sys
import pandas as pd

pack=sys.argv[1]

trips = pd.read_csv(pack + "/trips.csv")
recent=pd.read_csv(pack+"/recent_labelled.csv")

data = pd.concat([trips,recent], ignore_index=True)
completed = data[data["request_failed"]==0]

history = completed.groupby("customer_id").size().reset_index(name="completed_trips")
history.to_csv("customer_history.csv",index=False)
print("wrote customer_history.csv")
