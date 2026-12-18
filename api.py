import pickle
from contextlib import asynccontextmanager
from html import escape
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

MODEL_PATH = Path(__file__).parent / 'salary_model.pkl'

# The model was trained on WorkExp values below 60.
MAX_WORK_EXP = 60

# Filled in at startup, so the model is loaded once and not on every request.
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        with open(MODEL_PATH, 'rb') as f:
            state['model'] = pickle.load(f)
    yield
    state.clear()


# The docs and OpenAPI routes are switched off so that "/" is the only endpoint.
app = FastAPI(
    title='Salary Predictor',
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Salary Predictor</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{
    font-family: system-ui, sans-serif;
    margin: 0;
    min-height: 100vh;
    display: grid;
    place-items: center;
    background: light-dark(#f4f5f7, #16181d);
    color: light-dark(#1c1e21, #e6e8eb);
  }}
  main {{
    width: min(90vw, 24rem);
    padding: 2rem;
    border-radius: 12px;
    background: light-dark(#ffffff, #21242b);
    box-shadow: 0 2px 12px rgb(0 0 0 / 0.12);
  }}
  h1 {{ font-size: 1.4rem; margin: 0 0 0.25rem; }}
  p.hint {{ margin: 0 0 1.5rem; opacity: 0.7; font-size: 0.9rem; }}
  p.hint a {{ color: inherit; }}
  label {{ display: block; font-size: 0.9rem; margin-bottom: 0.4rem; }}
  input, button {{
    font: inherit;
    width: 100%;
    box-sizing: border-box;
    padding: 0.6rem 0.75rem;
    border-radius: 8px;
  }}
  input {{
    border: 1px solid light-dark(#c5c9d0, #444a55);
    background: transparent;
    color: inherit;
  }}
  button {{
    margin-top: 0.9rem;
    border: none;
    background: #2f6fed;
    color: #ffffff;
    font-weight: 600;
    cursor: pointer;
  }}
  button:hover {{ background: #2459c4; }}
  .result, .error {{ margin-top: 1.5rem; padding: 1rem; border-radius: 8px; }}
  .result {{ background: light-dark(#eaf1ff, #1d2a45); }}
  .result strong {{ display: block; font-size: 1.8rem; margin-top: 0.2rem; }}
  .error {{ background: light-dark(#fdecec, #4a2323); }}
</style>
</head>
<body>
<main>
  <h1>Salary Predictor</h1>
  <p class="hint">Estimates a Software developer's yearly salary from years of work experience.
    The prediction is made with a linear regression model, trained on data from the
    <a href="https://survey.stackoverflow.co/">Stack Overflow Developer Survey</a>.</p>
  <form method="get" action="/">
    <label for="work_exp">Years of work experience</label>
    <input id="work_exp" name="work_exp" type="number" min="0" max="59.9" step="0.1"
           value="{value}" placeholder="e.g. 5" required autofocus>
    <button type="submit">Predict salary</button>
  </form>
  {outcome}
</main>
</body>
</html>
"""


def predict_salary(work_exp: float) -> float:
    # The model was fitted on a DataFrame with a 'WorkExp' column, so it expects the same shape here.
    features = pd.DataFrame({'WorkExp': [work_exp]})
    return float(state['model'].predict(features)[0])


def error(message: str) -> str:
    return f'<div class="error">{escape(message)}</div>'


@app.get('/', response_class=HTMLResponse)
def index(work_exp: str | None = None):
    """Show the form. When work_exp is given, show the predicted salary below it."""
    outcome = ''
    if work_exp is not None:
        try:
            years = float(work_exp)
        except ValueError:
            years = None

        if years is None or not 0 <= years < MAX_WORK_EXP:
            outcome = error(f'Enter a number of years from 0 up to (but not including) {MAX_WORK_EXP}.')
        elif 'model' not in state:
            outcome = error('Model not found. Run "python SalaryPredictor.py" to train it, then restart the app.')
        else:
            salary = predict_salary(years)
            outcome = (
                f'<div class="result">Predicted yearly salary for {years:g} years of experience'
                f'<strong>${salary:,.0f}</strong></div>'
            )

    return PAGE.format(value=escape(work_exp or '', quote=True), outcome=outcome)
