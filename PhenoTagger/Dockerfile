FROM python:3.10

RUN apt-get update && apt-get install -y --no-install-recommends \
      openjdk-21-jre-headless \
 && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
ENV PATH="$JAVA_HOME/bin:$PATH"

# Python environment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NLTK_DATA=/app/nltk_data

WORKDIR /app

# Copy requirements first
COPY PhenoTagger/requirements.txt /app/PhenoTagger/requirements.txt

RUN set -eux; \
    grep -v -E '^(torch|torchvision|torchaudio)($|==|>=|<=|~=)' /app/PhenoTagger/requirements.txt > /tmp/req-notorch.txt; \
    pip install --upgrade pip; \
    pip install --no-cache-dir -r /tmp/req-notorch.txt; \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.3.1+cpu


COPY PhenoTagger/src     /app/PhenoTagger/src
COPY PhenoTagger/dict    /app/PhenoTagger/dict
COPY PhenoTagger/models  /app/PhenoTagger/models
COPY PhenoTagger/tests   /app/PhenoTagger/tests
COPY PhenoTagger/example /app/PhenoTagger/example

# Pre-download NLTK
RUN python -m nltk.downloader -d /app/nltk_data \
    punkt averaged_perceptron_tagger wordnet stopwords words maxent_ne_chunker omw-1.4

# entrance
CMD ["python", "PhenoTagger/src/tagui.py"]
