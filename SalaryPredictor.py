import pickle

from pandas import read_csv
from sklearn.linear_model import LinearRegression

df = read_csv('./data/survey_results_public.csv', dtype={'AICost': 'string', 'AICostPrompt': 'string'})

model = LinearRegression()

comp_workexp_df_limited = df[(df["ConvertedCompYearly"] < 500000) & (df["WorkExp"] < 60) & (df["ConvertedCompYearly"] > 30000)]

# df[['WorkExp']].shape    # (n, 1)
# This is the shape which the LinearRegression model expects for the input features.
res=model.fit(comp_workexp_df_limited[['WorkExp']], comp_workexp_df_limited['ConvertedCompYearly'])

with open('salary_model.pkl', 'wb') as f:
    pickle.dump(res, f)

