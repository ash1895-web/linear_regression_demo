# ---- Stage 1: download the survey data and train the model ----
FROM python:3.14-slim AS trainer

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The 2026 Stack Overflow Developer Survey responses (about 120 MB), as linked from https://survey.stackoverflow.co/
ADD https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive/2026/survey_results_public.csv data/survey_results_public.csv

COPY SalaryPredictor.py .
RUN python SalaryPredictor.py


# ---- Stage 2: the image that runs the app ----
# It takes only the trained model from stage 1, so the 120 MB CSV is not part of the final image.
FROM python:3.14-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py .
COPY --from=trainer /app/salary_model.pkl .

# Render tells the app which port to listen on through the PORT variable. 10000 is used when it is not set.
EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT:-10000}"]
