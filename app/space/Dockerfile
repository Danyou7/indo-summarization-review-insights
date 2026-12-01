# Hugging Face Space (Docker SDK): runs app/streamlit_app.py from the GitHub repo.
# Rebuild the Space ("Factory rebuild") after pushing changes to GitHub.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH USE_TF=0
WORKDIR /home/user

RUN git clone --depth 1 https://github.com/Danyou7/indo-summarization-review-insights.git repo
WORKDIR /home/user/repo
# CPU-only torch keeps the image small; the IndoBART tokenizer package pins old versions, so --no-deps.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r app/space/requirements.txt \
 && pip install --no-cache-dir --no-deps "indobenchmark-toolkit>=0.1.7"

EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
